"""Read-only safety-chain audit of the sealed next-stage pilot.

No environment is constructed and no evaluation observation enters replay.
The last-block comparison rescored both old and new actions with the *final*
critic. It is an offline paired comparison, not a historical E-step replay.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = ("8107", "8209", "8311")
ARMS = ("P0", "P1", "P2")


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean_change(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.sum((weights - 1.0 / weights.shape[1]) * values, axis=1)


def score_actions(state, cfg, x, actions):
    import jax.numpy as jnp
    from toydrive import kernels as K

    columns = {name: [] for name in ("q", "priority", "mean", "std", "terminal_u", "time_u")}
    for start in range(0, len(x), 8):
        xa = jnp.asarray(x[start:start + 8])
        aa = jnp.asarray(actions[start:start + 8])
        xx = jnp.broadcast_to(xa[:, None], aa.shape[:-1] + (cfg.obs_dim,))
        q = np.asarray(K.c.q_score(state["q"], xx, aa))
        u, mean, std = K.a.risk_components(state["risk"], state["prior"], xx, aa,
                                           cfg, state["risk_calibration"])
        u = np.asarray(u)
        priority = np.asarray(K.a.priority_from_curve(u, cfg))
        values = (q, priority, np.asarray(mean)[..., -1], np.asarray(std)[..., -1],
                  u[..., -1], priority - u[..., -1])
        for name, value in zip(columns, values):
            columns[name].append(value)
    return {name: np.concatenate(parts) for name, parts in columns.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/next_stage_pilot_20260930_v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)

    from toydrive import kernels as K
    from toydrive.replay_checkpoint import load_diagnostic_state

    episodes, blocks, actors, half_changes, effective = [], [], [], [], []
    for seed in SEEDS:
        for arm in ARMS:
            job = root / seed / arm
            state, cfg, _, _, provenance = load_diagnostic_state(job / "final_checkpoint")
            actor_hash = provenance["actor_hash"]
            final_risk_check = None
            for ep in sorted((job / "final_evaluation").glob("episode_*/trajectory.npz")):
                meta = json.loads((ep.parent / "metadata.json").read_text())
                if meta["actor_hash"] != actor_hash:
                    raise ValueError(f"Mismatched final actor: {ep}")
                with np.load(ep, allow_pickle=False) as z:
                    events = z["events"].astype(bool)
                    pred = z["risk_predictions"]
                    actual = z["risk_actual"].astype(bool)
                    known = z["risk_known"].astype(bool)
                    if not (len(events) == len(pred) == len(actual) == len(known)):
                        raise ValueError(f"Bad trajectory lengths: {ep}")
                    expected_actual = np.asarray([events[t:t + cfg.horizon].any()
                                                  for t in range(len(events))])
                    expected_known = np.asarray([
                        expected_actual[t] or len(events) - t >= cfg.horizon or meta["terminated"]
                        for t in range(len(events))])
                    if not (np.array_equal(actual, expected_actual)
                            and np.array_equal(known, expected_known)):
                        raise ValueError(f"Bad first-event labels: {ep}")
                    if final_risk_check is None:
                        import jax.numpy as jnp
                        upper, mean, std = K.a.risk_score(state["risk"], state["prior"],
                            jnp.asarray(z["observations"][:4]), jnp.asarray(z["actions"][:4]),
                            cfg, state["risk_calibration"])
                        expected = np.stack([np.asarray(mean), np.asarray(upper),
                                             np.asarray(std)], axis=-1)
                        final_risk_check = float(np.max(np.abs(expected - pred[:4])))
                        if final_risk_check > 1e-5:
                            raise ValueError(f"Saved Risk differs from final checkpoint: {ep}")
                    event_time = int(np.flatnonzero(events)[0]) if events.any() else None
                    predictions = {f"risk_lead_{lead}": (
                        float(pred[event_time - lead, 0]) if event_time is not None
                        and event_time >= lead else "") for lead in (1, 10, 20, 30, 39, 40, 60, 80)}
                    episodes.append(dict(seed=seed, arm=arm, family=meta["scene"]["family"],
                        scene_seed=meta["scene"]["seed"], steps=len(events),
                        incident=int(events.any()), first_event_step=event_time if event_time is not None else "",
                        known_windows=int(known.sum()), positive_windows=int(actual[known].sum()),
                        mean_predicted_2s_risk=float(pred[known, 0].mean()) if known.any() else "",
                        brier=float(np.mean((pred[known, 0] - actual[known]) ** 2)) if known.any() else "",
                        saved_prediction_max_abs_error=final_risk_check,
                        **predictions))

            target_paths = sorted(job.glob("updates/*/actor_blocks/*/target.npz"),
                                  key=lambda p: int(p.parent.name))
            if len(target_paths) != 32:
                raise ValueError(f"Expected 32 target banks: {job}, got {len(target_paths)}")
            first_receipt = json.loads((target_paths[0].parent / "receipt.json").read_text())
            first_target = json.loads((target_paths[0].parent / "target.json").read_text())
            applied_rms = first_receipt["transaction"].get("total_max_parent_rms")
            applied_anchor = first_receipt["optimizer"]["anchor_weight"]
            if first_receipt["optimizer"]["mstep_kind"] != "endpoint_mmd":
                raise ValueError(f"Unexpected M-step: {job}")
            if applied_anchor != cfg.cfm_reference_weight:
                raise ValueError(f"Anchor config/receipt mismatch: {job}")
            if cfg.target_solver == "fixed" and first_target["diagnostics"]["temperature"] != cfg.temperature:
                raise ValueError(f"Temperature config/receipt mismatch: {job}")
            effective.append(dict(seed=seed, arm=arm, target_solver=cfg.target_solver,
                target_kl_configured=cfg.target_kl,
                target_kl_active=cfg.target_solver == "kl",
                target_temperature=cfg.temperature, risk_price=cfg.risk_price,
                endpoint_anchor_applied=applied_anchor,
                max_actor_rms_configured=cfg.max_actor_rms,
                max_actor_rms_enforced_by_endpoint=applied_rms is not None,
                max_parent_rms_receipt=applied_rms if applied_rms is not None else "missing",
                armijo_checks="endpoint_objective_only", flow_solver=cfg.flow_solver_method,
                flow_steps=cfg.flow_solver_steps, horizon=cfg.horizon))
            for path in target_paths:
                info = json.loads((path.parent / "target.json").read_text())
                receipt = json.loads((path.parent / "receipt.json").read_text())
                with np.load(path, allow_pickle=False) as z:
                    p = z["p"]
                    if not np.allclose(p.sum(1), 1, atol=1e-8):
                        raise ValueError(f"Invalid p*: {path}")
                    values = {"q": z["q"], "priority": z["risk_priority"],
                              "mean_h": z["mean"], "std_h": z["std"],
                              "terminal_u": z["u"],
                              "time_u": z["risk_priority"] - z["u"]}
                    row = dict(seed=seed, arm=arm, block=int(path.parent.name),
                               parent_count=len(p), candidate_count=p.shape[1],
                               actor_hash=info["actor_hash"], critic_hash=info["critic_hash"],
                               actor_changed=receipt["optimizer"]["actor_changed"],
                               anchor_weight=receipt["optimizer"]["anchor_weight"],
                               target_solver=cfg.target_solver,
                               temperature=float(z["temperature"]),
                               tv=float(np.mean(.5 * np.abs(p - 1 / p.shape[1]).sum(1))),
                               projection_rms=receipt["projection"]["parent_rms"]["mean"],
                               projection_max_parent_rms=receipt["projection"]["parent_rms"]["max"],
                               brake_before=receipt["projection"]["brake_probability_before"],
                               brake_after=receipt["projection"]["brake_probability_after"])
                    for name, value in values.items():
                        delta = mean_change(p, value)
                        row[f"delta_{name}"] = float(delta.mean())
                        row[f"fraction_{name}_increase_gt_1e_6"] = float((delta > 1e-6).mean())
                    blocks.append(row)

            last = target_paths[-1]
            last_info = json.loads((last.parent / "target.json").read_text())
            last_receipt = json.loads((last.parent / "receipt.json").read_text())
            if last_receipt["optimizer"]["actor_after"] != actor_hash:
                raise ValueError(f"Last actor is not final actor: {job}")
            with np.load(last, allow_pickle=False) as z:
                x, noise, old_actions, p = (z[name].copy() for name in
                                             ("x", "noise", "old_actions", "p"))
            new_actions = K.endpoints(state["actor"], x, noise, cfg, chunk=8)
            old_scores = score_actions(state, cfg, x, old_actions)
            new_scores = score_actions(state, cfg, x, new_actions)
            row = dict(seed=seed, arm=arm, block=int(last.parent.name), parents=len(x),
                       scorer_scope="final_frozen_scorer_on_last_block_train_states",
                       scorer_changed_since_target=last_info["critic_hash"] != provenance["critic_hash"],
                       actor_before_hash=last_info["actor_hash"], actor_after_hash=actor_hash,
                       final_critic_hash=provenance["critic_hash"],
                       action_rms=float(np.sqrt(np.mean((new_actions - old_actions) ** 2))),
                       max_parent_rms=float(np.max(np.sqrt(np.mean((new_actions - old_actions) ** 2,
                                                                   axis=(1, 2))))),
                       old_steer_sd=float(np.std(old_actions[..., 0])),
                       new_steer_sd=float(np.std(new_actions[..., 0])),
                       old_longitudinal_sd=float(np.std(old_actions[..., 1])),
                       new_longitudinal_sd=float(np.std(new_actions[..., 1])),
                       old_brake_mass=float((old_actions[..., 1] < 0).mean()),
                       new_brake_mass=float((new_actions[..., 1] < 0).mean()))
            for name in old_scores:
                old, new = old_scores[name], new_scores[name]
                row[f"target_delta_{name}"] = float(mean_change(p, old).mean())
                row[f"actor_delta_{name}"] = float((new.mean(1) - old.mean(1)).mean())
                row[f"old_{name}"] = float(old.mean())
                row[f"new_{name}"] = float(new.mean())
            actors.append(row)
            midpoint = next((job / "checkpoints").glob("*"))
            mid_state, mid_cfg, _, _, mid_provenance = load_diagnostic_state(midpoint)
            if mid_cfg != cfg:
                raise ValueError(f"Midpoint/final config differs: {job}")
            mid_actions = K.endpoints(mid_state["actor"], x, noise, cfg, chunk=8)
            mid_scores = score_actions(state, cfg, x, mid_actions)
            half = dict(seed=seed, arm=arm, midpoint_actor_hash=mid_provenance["actor_hash"],
                        final_actor_hash=actor_hash, frozen_scorer_hash=provenance["critic_hash"],
                        action_rms=float(np.sqrt(np.mean((new_actions - mid_actions) ** 2))),
                        midpoint_brake_mass=float((mid_actions[..., 1] < 0).mean()),
                        final_brake_mass=float((new_actions[..., 1] < 0).mean()))
            for name in mid_scores:
                half[f"delta_{name}"] = float((new_scores[name] - mid_scores[name]).mean())
            half_changes.append(half)
            print(seed, arm, "done", flush=True)

    save_csv(out / "trajectory_episodes.csv", episodes)
    save_csv(out / "target_blocks.csv", blocks)
    save_csv(out / "actor_last_block.csv", actors)
    save_csv(out / "actor_midpoint_to_final.csv", half_changes)
    save_csv(out / "effective_settings.csv", effective)
    summary = dict(baseline_commit="c52f1287cd9ddfea47a81d43b9d4f52748741bdb",
                   input_root=str(root), episodes=len(episodes), target_blocks=len(blocks),
                   actor_last_blocks=len(actors), actor_midpoint_to_final=len(half_changes),
                   environment_steps=0,
                   evaluation_data_used_for_training=False,
                   target_score_scope="historical saved target evaluator",
                   actor_score_scope="final frozen evaluator; historical target evaluator may differ")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
