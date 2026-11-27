"""Frozen E->M endpoint solve on TRAIN scenes, with independent probes.

This is an offline copied-model experiment. No environment module is imported,
and holdout metrics never choose a step size or a stopping point.
"""
from __future__ import annotations

from functools import partial
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from toydrive import kernels as K
from toydrive.endpoint_mstep import frozen_kernel_scales, weighted_mmd2
from toydrive.replay_checkpoint import load_diagnostic_state
from toydrive.replay_kernels import build_target_from_states
from toydrive.transitions import validate_transitions
from tools.analyze_safety_chain import score_actions
from tools.constrained_mstep import solve as constrained_solve, mean_reachability, EXTRA_LOG_NAMES


LOG_NAMES = ("objective_before", "mmd2_before", "anchor_before", "gradient_norm",
             "accepted_step_size", "objective_after", "armijo_accepted", "line_search_attempts")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def write_steps(path, rows):
    with path.open("w", newline="") as stream:
        columns = list(rows[0]) if rows else ("step",) + LOG_NAMES + EXTRA_LOG_NAMES
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def select_states(replay, seed, boundary, per_family_fit, per_family_holdout):
    validate_transitions(replay)
    if not np.all(replay["data_role"] == "train"):
        raise ValueError("Evaluation rows entered training replay")
    if not np.all(np.char.startswith(replay["source_phase"], "train_")):
        raise ValueError("Nontraining source phase")
    scene_seed = replay["scene_seed"]
    family = replay["family"]
    if np.any(scene_seed < 0) or np.any(family < 0):
        raise ValueError("Scene grouping metadata unavailable")
    fit_ids, holdout_ids, fit_groups, holdout_groups = [], [], [], []
    stage = 25 if boundary == "25k" else 50
    for fam in range(4):
        groups = np.unique(scene_seed[family == fam])
        rng = np.random.default_rng(np.random.SeedSequence([seed, stage, fam, 0x53434E]))
        groups = rng.permutation(groups)
        required = per_family_fit + per_family_holdout
        if len(groups) < required:
            raise ValueError(f"Insufficient distinct TRAIN scenes in family {fam}")
        for index, scene in enumerate(groups[:required]):
            candidates = np.flatnonzero((family == fam) & (scene_seed == scene))
            # State selection ignores outcomes and does not inspect the target.
            row = int(candidates[len(candidates) // 2])
            if index < per_family_fit:
                fit_ids.append(row); fit_groups.append((fam, int(scene)))
            else:
                holdout_ids.append(row); holdout_groups.append((fam, int(scene)))
    if set(fit_groups) & set(holdout_groups):
        raise AssertionError("TRAIN holdout scenes overlap fitting scenes")
    return (np.asarray(fit_ids, int), np.asarray(holdout_ids, int),
            fit_groups, holdout_groups)


@partial(jax.jit, static_argnames=("cfg", "steps"))
def solve_chunk(actor, x, noise, target, probabilities, scale2, cfg, steps):
    """The production endpoint objective and Armijo direction, with trace data."""
    n_chunks = len(x) // 16
    if len(x) % 16:
        raise ValueError("Fitting state count must divide into exact 16-parent chunks")
    chunks = (x.reshape(n_chunks, 16, cfg.obs_dim),
              noise.reshape(n_chunks, 16, *noise.shape[1:]),
              target.reshape(n_chunks, 16, *target.shape[1:]),
              probabilities.reshape(n_chunks, 16, *probabilities.shape[1:]))

    def per_chunk(params, xc, zc, yc, pc):
        xx = jnp.broadcast_to(xc[:, None], zc.shape[:-1] + (cfg.obs_dim,))
        generated = K.c.flow(params, xx, zc, cfg)
        mmd = jnp.mean(weighted_mmd2(generated, yc, pc, scale2))
        anchor = jnp.mean(jnp.sum((generated - yc) ** 2, axis=-1))
        return mmd + cfg.cfm_reference_weight * anchor, (mmd, anchor)

    def objective(params):
        def add(carry, data):
            value, terms = per_chunk(params, *data)
            return (carry[0] + value, (carry[1][0] + terms[0],
                                      carry[1][1] + terms[1])), None
        (value, terms), _ = jax.lax.scan(add, (jnp.array(0., jnp.float32),
            (jnp.array(0., jnp.float32), jnp.array(0., jnp.float32))), chunks)
        return value / n_chunks, (terms[0] / n_chunks, terms[1] / n_chunks)

    def value_gradient(params):
        zero = jax.tree_util.tree_map(jnp.zeros_like, params)
        def add(carry, data):
            (value, terms), gradient = jax.value_and_grad(per_chunk, has_aux=True)(params, *data)
            total, mmd, anchor, accum = carry
            accum = jax.tree_util.tree_map(lambda a, b: a + b, accum, gradient)
            return (total + value, mmd + terms[0], anchor + terms[1], accum), None
        (value, mmd, anchor, gradient), _ = jax.lax.scan(add,
            (jnp.array(0., jnp.float32), jnp.array(0., jnp.float32),
             jnp.array(0., jnp.float32), zero), chunks)
        return ((value / n_chunks, (mmd / n_chunks, anchor / n_chunks)),
                jax.tree_util.tree_map(lambda g: g / n_chunks, gradient))

    def update(params, _):
        (value, terms), gradient = value_gradient(params)
        norm2 = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(gradient))
        def condition(carry):
            attempt, _, accepted, _ = carry
            return (attempt < 16) & ~accepted
        def trial(carry):
            attempt, rate, _, accepted_params = carry
            candidate = jax.tree_util.tree_map(lambda a, g: a - rate * g, params, gradient)
            candidate_value, _ = objective(candidate)
            accepted = jnp.isfinite(candidate_value) & (
                candidate_value <= value - 1e-4 * rate * norm2)
            accepted_params = jax.tree_util.tree_map(
                lambda old, new: jnp.where(accepted, new, old), accepted_params, candidate)
            return attempt + 1, rate * .5, accepted, accepted_params
        attempts, half_rate, accepted, new_params = jax.lax.while_loop(
            condition, trial, (jnp.array(0), jnp.asarray(cfg.actor_lr),
                              jnp.array(False), params))
        selected_rate = jnp.where(accepted, half_rate * 2., 0.)
        new_value, _ = objective(new_params)
        log = jnp.asarray((value, terms[0], terms[1], jnp.sqrt(norm2),
                           selected_rate, new_value, accepted.astype(jnp.float32),
                           attempts.astype(jnp.float32)))
        return new_params, log
    return jax.lax.scan(update, actor, None, length=steps)


def solve_chunk_expanding(actor, x, noise, target, probabilities, scale2,
                          initial_rate, cfg, steps):
    """MMD with the common constrained solver and fixed fit-state reference.

    Only the fitting objective and fitting actions control a step. The objective,
    target, scorer and candidate bank are identical to the registered baseline.
    """
    n_chunks = len(x) // 16
    if len(x) % 16:
        raise ValueError("Fitting bank must divide into 16-parent chunks")
    chunks = (x.reshape(n_chunks, 16, cfg.obs_dim),
              noise.reshape(n_chunks, 16, *noise.shape[1:]),
              target.reshape(n_chunks, 16, *target.shape[1:]),
              probabilities.reshape(n_chunks, 16, *probabilities.shape[1:]))

    def per_chunk(params, xc, zc, yc, pc):
        xx = jnp.broadcast_to(xc[:, None], zc.shape[:-1] + (cfg.obs_dim,))
        generated = K.c.flow(params, xx, zc, cfg)
        mmd = jnp.mean(weighted_mmd2(generated, yc, pc, scale2))
        anchor = jnp.mean(jnp.sum((generated - yc) ** 2, axis=-1))
        motion = jnp.max(jnp.sqrt(jnp.mean((generated - yc) ** 2, axis=(1, 2))))
        return mmd + cfg.cfm_reference_weight * anchor, (mmd, anchor, motion)

    def objective(params):
        def add(carry, data):
            value, terms = per_chunk(params, *data)
            return (carry[0] + value, carry[1] + terms[0], carry[2] + terms[1],
                    jnp.maximum(carry[3], terms[2])), None
        (value, mmd, anchor, motion), _ = jax.lax.scan(add,
            (jnp.array(0., jnp.float32), jnp.array(0., jnp.float32),
             jnp.array(0., jnp.float32), jnp.array(0., jnp.float32)), chunks)
        return value / n_chunks, (mmd / n_chunks, anchor / n_chunks, motion)

    def value_gradient(params):
        zero = jax.tree_util.tree_map(jnp.zeros_like, params)
        def add(carry, data):
            (value, terms), gradient = jax.value_and_grad(per_chunk, has_aux=True)(params, *data)
            total, mmd, anchor, motion, accum = carry
            accum = jax.tree_util.tree_map(lambda a, b: a + b, accum, gradient)
            return (total + value, mmd + terms[0], anchor + terms[1],
                    jnp.maximum(motion, terms[2]), accum), None
        (value, mmd, anchor, motion, gradient), _ = jax.lax.scan(add,
            (jnp.array(0., jnp.float32), jnp.array(0., jnp.float32),
             jnp.array(0., jnp.float32), jnp.array(0., jnp.float32), zero), chunks)
        return ((value / n_chunks, (mmd / n_chunks, anchor / n_chunks, motion)),
                jax.tree_util.tree_map(lambda g: g / n_chunks, gradient))

    def endpoints(params):
        def generate(data):
            xc, zc = data
            xx = jnp.broadcast_to(xc[:, None], zc.shape[:-1] + (cfg.obs_dim,))
            return K.c.flow(params, xx, zc, cfg)
        return jax.lax.map(jax.checkpoint(generate), chunks[:2]).reshape(target.shape)

    def common_objective(params):
        value, terms = objective(params)
        return value, jnp.stack((terms[0], terms[1], jnp.array(0.), jnp.array(0.)))

    def common_gradient(params):
        (value, terms), gradient = value_gradient(params)
        return (value, jnp.stack((terms[0], terms[1], jnp.array(0.), jnp.array(0.)))), gradient

    return constrained_solve(common_objective, common_gradient, endpoints,
                             actor, target, cfg.max_actor_rms, initial_rate, steps,
                             restart_rate=cfg.actor_lr)



def solve_chunk_score_aligned(actor, x, noise, target, probabilities, scale2,
                              target_q, target_c, q_scale, c_scale,
                              q_params, risk_params, prior, calibration,
                              initial_rate, lambda_q, lambda_c, cfg, steps):
    """Common constrained solver with per-parent target score terms.

    Frozen evaluators are differentiated through their *actions* only. No
    holdout bank participates in the objective or line search.
    """
    n_chunks = len(x) // 16
    if len(x) % 16:
        raise ValueError("Fitting bank must divide into 16-parent chunks")
    chunks = (x.reshape(n_chunks, 16, cfg.obs_dim),
              noise.reshape(n_chunks, 16, *noise.shape[1:]),
              target.reshape(n_chunks, 16, *target.shape[1:]),
              probabilities.reshape(n_chunks, 16, *probabilities.shape[1:]),
              target_q.reshape(n_chunks, 16), target_c.reshape(n_chunks, 16))

    def per_chunk(params, xc, zc, yc, pc, qc, cc):
        xx = jnp.broadcast_to(xc[:, None], zc.shape[:-1] + (cfg.obs_dim,))
        generated = K.c.flow(params, xx, zc, cfg)
        mmd = jnp.mean(weighted_mmd2(generated, yc, pc, scale2))
        anchor = jnp.mean(jnp.sum((generated - yc) ** 2, axis=-1))
        q = K.c.q_score(q_params, xx, generated).mean(axis=1)
        u, _, _ = K.a.risk_components(risk_params, prior, xx, generated,
                                      cfg, calibration)
        c = K.a.priority_from_curve(u, cfg).mean(axis=1)
        q_error = jnp.mean(((q - qc) / q_scale) ** 2)
        c_error = jnp.mean(((c - cc) / c_scale) ** 2)
        motion = jnp.max(jnp.sqrt(jnp.mean((generated - yc) ** 2, axis=(1, 2))))
        value = mmd + cfg.cfm_reference_weight * anchor + lambda_q * q_error + lambda_c * c_error
        return value, jnp.stack((mmd, anchor, q_error, c_error, motion))

    def objective(params):
        def add(carry, data):
            v, terms = per_chunk(params, *data)
            return (carry[0] + v, carry[1] + terms[:4],
                    jnp.maximum(carry[2], terms[4])), None
        (v, terms, motion), _ = jax.lax.scan(add,
            (jnp.array(0., jnp.float32), jnp.zeros(4), jnp.array(0., jnp.float32)), chunks)
        return v / n_chunks, (terms / n_chunks, motion)

    def value_gradient(params):
        zero = jax.tree_util.tree_map(jnp.zeros_like, params)
        def add(carry, data):
            (v, terms), grad = jax.value_and_grad(per_chunk, has_aux=True)(params, *data)
            total, sums, motion, accum = carry
            accum = jax.tree_util.tree_map(lambda a, b: a + b, accum, grad)
            return (total + v, sums + terms[:4], jnp.maximum(motion, terms[4]), accum), None
        (v, terms, motion, grad), _ = jax.lax.scan(add,
            (jnp.array(0., jnp.float32), jnp.zeros(4), jnp.array(0., jnp.float32), zero), chunks)
        return ((v / n_chunks, (terms / n_chunks, motion)),
                jax.tree_util.tree_map(lambda g: g / n_chunks, grad))

    def endpoints(params):
        def generate(data):
            xc, zc = data
            xx = jnp.broadcast_to(xc[:, None], zc.shape[:-1] + (cfg.obs_dim,))
            return K.c.flow(params, xx, zc, cfg)
        return jax.lax.map(jax.checkpoint(generate), chunks[:2]).reshape(target.shape)

    def common_objective(params):
        value, terms = objective(params)
        return value, terms[0]

    def common_gradient(params):
        (value, terms), gradient = value_gradient(params)
        return (value, terms[0]), gradient

    return constrained_solve(common_objective, common_gradient, endpoints,
                             actor, target, cfg.max_actor_rms, initial_rate, steps,
                             restart_rate=cfg.actor_lr)



def bank_metrics(actor, old_actor, state, target, cfg, scales, cached_old=None, parent_rows=None):
    x, noise = target.arrays["x"], target.arrays["noise"]
    generated = K.endpoints(actor, x, noise, cfg, chunk=8)
    old = cached_old or score_actions(state, cfg, x, target.arrays["target"])
    new = score_actions(state, cfg, x, generated)
    per_mmd = np.asarray(weighted_mmd2(generated, target.arrays["target"],
                                     target.arrays["p"], scales))
    mmd = float(per_mmd.mean())
    p = target.arrays["p"]
    delta = generated - target.arrays["target"]
    parent_rms = np.sqrt(np.mean(delta ** 2, axis=(1, 2)))
    bounds = mean_reachability(target.arrays["target"], p, cfg.max_actor_rms)
    excluded = np.asarray(bounds["violates_necessary_bound"], bool)
    changes = {}
    result = dict(mmd2=mmd, action_rms=float(np.sqrt(np.mean(delta ** 2))),
                  max_parent_action_rms=float(np.max(np.sqrt(np.mean(delta ** 2, axis=(1, 2))))),
                  brake_mass=float((generated[..., 1] < 0).mean()),
                  steering_sd=float(np.std(generated[..., 0])),
                  longitudinal_sd=float(np.std(generated[..., 1])))
    for name in ("q", "priority", "mean", "std", "terminal_u", "time_u"):
        values = old[name]
        target_delta = np.sum((p - 1. / p.shape[1]) * values, axis=1)
        actor_delta = np.mean(new[name] - values, axis=1)
        residual = actor_delta - target_delta
        result[f"target_delta_{name}"] = float(np.mean(target_delta))
        result[f"actor_delta_{name}"] = float(np.mean(actor_delta))
        if name in ("q", "priority"):
            changes[name] = (target_delta, actor_delta, residual)
            result[f"residual_mae_{name}"] = float(np.mean(np.abs(residual)))
            result[f"residual_rmse_{name}"] = float(np.sqrt(np.mean(residual ** 2)))
            result[f"mean_signed_residual_{name}"] = float(np.mean(residual))
            result[f"opposite_direction_count_{name}"] = int(np.sum(
                (np.abs(target_delta) > 1e-6) & (target_delta * actor_delta < 0)))
    strata = {}
    for label, mask in (("all", np.ones(len(p), bool)),
                        ("violates_mean_necessary_bound", excluded),
                        ("not_excluded_by_mean_necessary_bound", ~excluded)):
        count = int(mask.sum())
        group = dict(parents=count)
        if count:
            group.update(mmd2=float(per_mmd[mask].mean()),
                         action_rms=float(np.sqrt(np.mean(parent_rms[mask] ** 2))),
                         max_parent_action_rms=float(parent_rms[mask].max()))
            for name, (td, ad, residual) in changes.items():
                group.update({f"target_delta_{name}": float(td[mask].mean()),
                    f"actor_delta_{name}": float(ad[mask].mean()),
                    f"residual_mae_{name}": float(np.abs(residual[mask]).mean()),
                    f"residual_rmse_{name}": float(np.sqrt(np.mean(residual[mask] ** 2))),
                    f"mean_signed_residual_{name}": float(residual[mask].mean()),
                    f"opposite_direction_count_{name}": int(np.sum(
                        (np.abs(td[mask]) > 1e-6) & (td[mask] * ad[mask] < 0)))})
        strata[label] = group
    result["by_mean_necessary_bound"] = strata
    if parent_rows is not None:
        for i in range(len(p)):
            row = dict(parent_index=i, mmd2=float(per_mmd[i]), action_rms=float(parent_rms[i]),
                mean_necessary_rms=bounds["lower_bound_rms"][i],
                violates_mean_necessary_bound=bool(excluded[i]))
            for name, (td, ad, residual) in changes.items():
                row.update({f"target_delta_{name}": float(td[i]),
                            f"actor_delta_{name}": float(ad[i]), f"residual_{name}": float(residual[i])})
            parent_rows.append(row)
    return result, old


def classify(logs, config, actor_lr):
    tail = logs[-config["last_window"]:]
    first, last = float(tail[0, 0]), float(tail[-1, 5])
    relative_progress = (first - last) / max(abs(first), 1e-12)
    norm = float(np.median(tail[:, 3]))
    accepted = float(tail[:, 6].mean())
    rates = tail[tail[:, 6] > 0, 4]
    median_rate = float(np.median(rates)) if len(rates) else 0.
    if relative_progress < config["relative_plateau_tolerance"] and norm < config["gradient_tolerance"]:
        reason = "registered_gradient_and_objective_plateau"
    elif (accepted < .5 or median_rate < actor_lr * config["step_fraction_floor"]
          or (relative_progress < config["relative_plateau_tolerance"] and norm >= config["gradient_tolerance"])):
        reason = "step_limited_or_flat_with_nonzero_gradient"
    else:
        reason = "registered_256_step_budget_exhausted"
    return dict(reason=reason, last_window_relative_improvement=relative_progress,
                last_window_median_gradient_norm=norm,
                last_window_acceptance_rate=accepted,
                last_window_median_accepted_step_size=median_rate)


def run_boundary(config, seed, boundary, output):
    root = Path(__file__).resolve().parents[1]
    job = root / config["source"] / str(seed) / config["arm"]
    checkpoint = (next((job / "checkpoints").glob("*")) if boundary == "25k"
                  else job / "final_checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state, cfg, _, _, provenance = load_diagnostic_state(checkpoint)
    if cfg.seed != seed or cfg.particles != config["candidate_count"] or cfg.actor_steps != 8:
        raise ValueError("Checkpoint actor target contract changed")
    with np.load(checkpoint / "replay.npz", allow_pickle=False) as file:
        replay = {name: file[name] for name in file.files}
    fit_ids, held_ids, fit_groups, held_groups = select_states(replay, seed, boundary,
        config["fit_scenes_per_family"], config["holdout_scenes_per_family"])
    base_round = 910000 + (25 if boundary == "25k" else 50)
    banks = {
        "fit": build_target_from_states(state, replay["x"][fit_ids], cfg, "full_cfm", base_round),
        "same_state_independent_noise": build_target_from_states(state, replay["x"][fit_ids],
            cfg, "full_cfm", base_round + config["same_state_probe_round_offset"]),
        "heldout_scenes": build_target_from_states(state, replay["x"][held_ids],
            cfg, "full_cfm", base_round + config["holdout_round_offset"]),
    }
    fit = banks["fit"]
    if config.get("solver") in ("expanding_armijo_with_parent_rms", "score_aligned_expanding_armijo"):
        baseline = root / config["matched_baseline_run"] / str(seed) / boundary
        previous = json.loads((baseline / "frozen_boundary.json").read_text())
        for name, bank in banks.items():
            if bank.array_hash != previous["target_summaries"][name]["array_hash"]:
                raise ValueError("Corrected solver target differs from baseline")
        if provenance["critic_hash"] != previous["critic_hash"]:
            raise ValueError("Corrected solver scorer differs from baseline")
    fit.verify(state, cfg, mode="full", round_index=base_round)
    scales = frozen_kernel_scales(fit.arrays["target"])
    q_scale = max(float(np.sqrt(np.mean(np.var(fit.arrays["q"], axis=1)))),
                  config.get("score_scale_floor_q", 1e-3))
    c_scale = max(float(np.sqrt(np.mean(np.var(fit.arrays["risk_priority"], axis=1)))),
                  config.get("score_scale_floor_c", 1e-4))
    if not np.isfinite([q_scale, c_scale]).all():
        raise ValueError("Nonfinite TRAIN score scales")
    reachability = mean_reachability(fit.arrays["target"], fit.arrays["p"], cfg.max_actor_rms)
    write(output / "target_mean_reachability.json", reachability)
    np.savez_compressed(output / "fit_target.npz", **fit.arrays)
    write(output / "frozen_boundary.json", dict(checkpoint=str(checkpoint),
        checkpoint_seal_sha256=provenance["seal_sha256"],
        actor_hash=provenance["actor_hash"], critic_hash=provenance["critic_hash"],
        fit_scene_groups=fit_groups, heldout_scene_groups=held_groups,
        target_summaries={name: dict(actor_hash=bank.actor_hash, critic_hash=bank.critic_hash,
            array_hash=bank.array_hash, round_index=bank.round_index,
            parents=len(bank.arrays["x"]), particles=bank.arrays["p"].shape[1],
            mean_target_kl=float(np.mean(bank.arrays["empirical_kl"])))
            for name, bank in banks.items()},
        kernel_scale2=scales.tolist(), score_scale_q=q_scale, score_scale_c=c_scale,
        score_loss_weights=dict(q=config.get("lambda_q", 0.),
                                priority=config.get("lambda_c", 0.)),
        data_source="sealed TRAIN replay only; one state per scene; no evaluation rows"))
    x = jnp.asarray(fit.arrays["x"])
    noise = jnp.asarray(fit.arrays["noise"])
    target = jnp.asarray(fit.arrays["target"])
    p = jnp.asarray(fit.arrays["p"], jnp.float32)
    scale2 = jnp.asarray(scales)
    target_q = jnp.asarray(np.sum(fit.arrays["p"] * fit.arrays["q"], axis=1), jnp.float32)
    target_c = jnp.asarray(np.sum(fit.arrays["p"] * fit.arrays["risk_priority"], axis=1), jnp.float32)
    actor = state["actor"]
    frozen_critic_hash = K.critic_hash(state)
    old_scores = {name: score_actions(state, cfg, bank.arrays["x"], bank.arrays["target"])
                  for name, bank in banks.items()}
    milestones = config["milestones"]
    rows = []
    snapshots = []
    initial_fit, _ = bank_metrics(actor, state["actor"], state, fit, cfg, scales,
                                  old_scores["fit"])
    previous = 0
    rate = jnp.asarray(cfg.actor_lr)
    solver_status = None
    total_work = {}
    parent_trace = []
    for milestone in milestones:
        count = milestone - previous
        if config.get("solver") == "score_aligned_expanding_armijo":
            actor, rate, logs, solver_status = solve_chunk_score_aligned(actor, x, noise, target, p,
                scale2, target_q, target_c, jnp.asarray(q_scale), jnp.asarray(c_scale),
                state["q"], state["risk"], state["prior"], state["risk_calibration"],
                rate, config["lambda_q"], config["lambda_c"], cfg, count)
        elif config.get("solver") == "expanding_armijo_with_parent_rms":
            actor, rate, logs, solver_status = solve_chunk_expanding(actor, x, noise, target, p,
                                                       scale2, rate, cfg, count)
        else:
            actor, logs = solve_chunk(actor, x, noise, target, p, scale2, cfg, count)
        logs = np.asarray(logs)
        for i, values in enumerate(logs, previous + 1):
            columns = LOG_NAMES + (("forward_expansion_accepted", "max_fit_parent_rms")
                if len(values) > len(LOG_NAMES) else ())
            if len(values) == 16:
                columns = LOG_NAMES + EXTRA_LOG_NAMES
            rows.append(dict(step=i, **{name: float(value) for name, value in zip(columns, values)}))
        write_steps(output / "solver_steps.csv", rows)
        from toydrive.storage import save_state
        save_state(output / f"actor_step_{previous + len(logs):04d}.npz", dict(actor=actor),
                   dict(original_actor_hash=provenance["actor_hash"], target_hash=fit.array_hash,
                        critic_hash=frozen_critic_hash, diagnostic_copy_only=True))
        if solver_status is not None:
            for key, count_work in solver_status["computational_work"].items():
                total_work[key] = total_work.get(key, 0) + count_work
            if solver_status["reason"].startswith("nonfinite"):
                write(output / "result.json", dict(status="FAILED", seed=seed, boundary=boundary,
                    stop_diagnostic=solver_status, computational_work=total_work,
                    total_actor_copy_steps=len(rows), environment_steps=0, critic_updates=0,
                    actor_hash=K.c.digest(actor), target_hash=fit.array_hash,
                    critic_hash=frozen_critic_hash, last_completed_milestones=snapshots))
                raise FloatingPointError(solver_status["reason"])
        if K.critic_hash(dict(state, actor=actor)) != frozen_critic_hash:
            raise AssertionError("Copied M-step changed frozen scorer")
        metrics = {}
        for name, bank in banks.items():
            parents = []
            metrics[name], _ = bank_metrics(actor, state["actor"], state, bank, cfg,
                                            scales, old_scores[name], parent_rows=parents)
            groups = held_groups if name == "heldout_scenes" else fit_groups
            for row in parents:
                family, scene_seed = groups[row["parent_index"]]
                parent_trace.append(dict(step=previous + len(logs), bank=name,
                    family=family, scene_seed=scene_seed, **row))
        with (output / "parent_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(parent_trace[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(parent_trace)
        actual_step = previous + len(logs)
        snapshots.append(dict(step=actual_step, requested_milestone=milestone, actor_hash=K.c.digest(actor), metrics=metrics,
            fit_mmd_residual_ratio=metrics["fit"]["mmd2"] / max(initial_fit["mmd2"], 1e-12),
            cumulative_accepted_steps=sum(row["armijo_accepted"] for row in rows),
            latest_gradient_norm=(float(logs[-1, 3]) if len(logs) else None),
            latest_step_size=(float(logs[-1, 4]) if len(logs) else 0.),
            latest_parameter_changed=(bool(logs[-1, 12]) if len(logs) and logs.shape[1] == 16 else None),
            elapsed_seconds=time.monotonic() - started))
        write(output / "progress.json", dict(seed=seed, boundary=boundary,
            environment_steps=0, critic_updates=0, actor_copy_steps=actual_step,
            solver_control=solver_status, computational_work=total_work,
            snapshots=snapshots, solver=config.get("solver", "production_fixed_armijo")))
        print(seed, boundary, actual_step, "fit_mmd", metrics["fit"]["mmd2"],
              "probe_mmd", metrics["same_state_independent_noise"]["mmd2"],
              "heldout_mmd", metrics["heldout_scenes"]["mmd2"], flush=True)
        previous = actual_step
        if solver_status is not None and solver_status["reason"] != "budget_exhausted":
            break
    write_steps(output / "solver_steps.csv", rows)
    status = (solver_status if solver_status is not None else classify(
        np.asarray([[row[name] for name in LOG_NAMES] for row in rows]), config, cfg.actor_lr))
    if solver_status is not None:
        status = dict(status, attempted_steps=len(rows),
                      effective_updates=int(sum(row["armijo_accepted"] for row in rows)),
                      parameter_unchanged_accepted_steps=sum(
                          row["armijo_accepted"] > 0 and row["parameter_changed"] == 0 for row in rows))
    write(output / "result.json", dict(status="COMPLETE", seed=seed, boundary=boundary,
        checkpoint=str(checkpoint), actor_before_hash=provenance["actor_hash"],
        critic_hash=frozen_critic_hash, target_hash=fit.array_hash,
        initial_fit=initial_fit, milestones=snapshots, stop_diagnostic=status,
        target_mean_reachability=reachability,
        solver_implementation="common_constrained_offline_v2" if solver_status is not None else "legacy_fixed",
        total_actor_copy_steps=len(rows), computational_work=total_work,
        environment_steps=0, critic_updates=0,
        elapsed_seconds=time.monotonic() - started,
        solver=config.get("solver", "production_fixed_armijo"),
        heldout_used_for_step_selection=False, target_refreshed=False))


def run_seed(config, seed, output):
    for boundary in config["boundaries"]:
        run_boundary(config, seed, boundary, output / str(seed) / boundary)
