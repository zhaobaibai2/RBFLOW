"""Offline copied-model contrast for the identified endpoint safety gap.

Uses only saved TRAIN target states and frozen midpoint checkpoints. It never
constructs an environment or writes a checkpoint. The risk constraint is a
predicted-score constraint, with no claim about route-level safety.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from toydrive import kernels as K
from toydrive.endpoint_mstep import frozen_kernel_scales, propose, weighted_mmd2
from toydrive.replay_checkpoint import load_diagnostic_state
from toydrive.replay_kernels import build_target_from_states
from tools.analyze_safety_chain import score_actions


def diagnose(state, target, cfg):
    x, z = target.arrays["x"], target.arrays["noise"]
    a = K.endpoints(state["actor"], x, z, cfg, chunk=8)
    scores = score_actions(state, cfg, x, a)
    return dict(priority=float(scores["priority"].mean()), q=float(scores["q"].mean()),
                mean_h=float(scores["mean"].mean()),
                brake=float((a[..., 1] < 0).mean()), actions=a)


def constrained_propose(state, target, cfg):
    x = jnp.asarray(target.arrays["x"])
    z = jnp.asarray(target.arrays["noise"])
    y = jnp.asarray(target.arrays["target"])
    p = jnp.asarray(target.arrays["p"], jnp.float32)
    xx = jnp.broadcast_to(x[:, None], y.shape[:-1] + (cfg.obs_dim,))
    scale2 = jnp.asarray(frozen_kernel_scales(np.asarray(y)))
    old_priority = K.a.priority_from_curve(K.a.risk_components(
        state["risk"], state["prior"], xx, y, cfg,
        state["risk_calibration"])[0], cfg)
    budget = jnp.mean(jnp.sum(p * old_priority, axis=1))
    old_actor = state["actor"]

    def measures(actor):
        generated = K.c.flow(actor, xx, z, cfg)
        mmd = jnp.mean(weighted_mmd2(generated, y, p, scale2))
        priority = K.a.priority_from_curve(K.a.risk_components(
            state["risk"], state["prior"], xx, generated, cfg,
            state["risk_calibration"])[0], cfg)
        risk = jnp.mean(priority)
        rms = jnp.sqrt(jnp.mean((generated - y) ** 2))
        return mmd, risk, rms

    initial_mmd, initial_risk, _ = measures(old_actor)
    # Fixed from the initial scale, not changed after seeing proposal outcomes.
    excess = max(float(initial_risk - budget), 1e-6)
    penalty = max(float(initial_mmd), 1e-6) / (excess ** 2)

    @jax.jit
    def value_grad(actor):
        def loss(params):
            mmd, risk, rms = measures(params)
            excess_now = jnp.maximum(risk - budget, 0.)
            return mmd + penalty * excess_now ** 2, (mmd, risk, rms)
        return jax.value_and_grad(loss, has_aux=True)(actor)

    @jax.jit
    def evaluate(actor):
        return measures(actor)

    actor = old_actor
    accepted = 0
    for _ in range(cfg.actor_steps):
        (value, _), gradient = value_grad(actor)
        value = float(value)
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite constrained projection")
        step = cfg.actor_lr
        chosen = None
        for _ in range(16):
            trial = jax.tree_util.tree_map(lambda a, g: a - step * g, actor, gradient)
            mmd, risk, rms = evaluate(trial)
            candidate_value = float(mmd + penalty * jnp.maximum(risk - budget, 0.) ** 2)
            if float(rms) <= cfg.max_actor_rms and candidate_value < value - 1e-12:
                chosen = trial
                break
            step *= .5
        if chosen is None:
            break
        actor = chosen
        accepted += 1
    mmd, risk, rms = evaluate(actor)
    return dict(state, actor=actor), dict(penalty=penalty, budget=float(budget),
        initial_mmd=float(initial_mmd), initial_risk=float(initial_risk),
        final_mmd=float(mmd), final_risk=float(risk), final_rms=float(rms),
        accepted_steps=accepted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/next_stage_pilot_20260930_v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    for seed in ("8107", "8209", "8311"):
        job = args.root / seed / "P1"
        checkpoint = next((job / "checkpoints").glob("*"))
        state, cfg, _, _, provenance = load_diagnostic_state(checkpoint)
        latest = max(job.glob("updates/*/actor_blocks/*/target.npz"),
                     key=lambda p: int(p.parent.name))
        with np.load(latest, allow_pickle=False) as z:
            states = z["x"].copy()
        train = build_target_from_states(state, states[:16], cfg, "full_cfm", 700001)
        holdout = build_target_from_states(state, states[16:32], cfg, "full_cfm", 700002)
        old_train = diagnose(state, train, cfg)
        old_holdout = diagnose(state, holdout, cfg)
        baseline, _, base_receipt = propose(state, train, cfg)
        constrained, control = constrained_propose(state, train, cfg)
        for label, candidate in (("baseline_endpoint", baseline),
                                  ("risk_constrained_endpoint", constrained)):
            train_diag = diagnose(candidate, train, cfg)
            holdout_diag = diagnose(candidate, holdout, cfg)
            rows.append(dict(seed=seed, proposal=label,
                actor_changed=K.c.digest(candidate["actor"]) != provenance["actor_hash"],
                train_risk_delta=train_diag["priority"] - old_train["priority"],
                holdout_risk_delta=holdout_diag["priority"] - old_holdout["priority"],
                train_q_delta=train_diag["q"] - old_train["q"],
                holdout_q_delta=holdout_diag["q"] - old_holdout["q"],
                train_action_rms=float(np.sqrt(np.mean((train_diag["actions"] -
                                                      old_train["actions"]) ** 2))),
                holdout_action_rms=float(np.sqrt(np.mean((holdout_diag["actions"] -
                                                        old_holdout["actions"]) ** 2))),
                target_delta_risk=float(np.mean(np.sum((train.arrays["p"] - 1 / cfg.particles)
                                                * train.arrays["risk_priority"], axis=1))),
                control=control if label == "risk_constrained_endpoint" else
                        {"accepted_steps": base_receipt["accepted_gradient_steps"]}))
        print(seed, "complete", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(scope="offline TRAIN states, frozen midpoint scorer; no environment",
                                        rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
