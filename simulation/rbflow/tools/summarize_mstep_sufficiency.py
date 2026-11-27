"""Verify matched frozen E->M solver results and save compact comparisons."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if load(args.baseline / "summary.json")["status"] != "COMPLETE":
        raise ValueError("Baseline incomplete")
    if load(args.correction / "summary.json")["status"] != "COMPLETE":
        raise ValueError("Correction incomplete")
    rows = []
    health = []
    pair_checks = []
    for seed in (8107, 8209, 8311):
        for boundary in ("25k", "50k"):
            fixed = args.baseline / str(seed) / boundary
            expanded = args.correction / str(seed) / boundary
            a, b = load(fixed / "result.json"), load(expanded / "result.json")
            ma, mb = load(fixed / "frozen_boundary.json"), load(expanded / "frozen_boundary.json")
            if any(a[k] != b[k] for k in ("checkpoint", "actor_before_hash", "critic_hash", "target_hash")):
                raise ValueError("Actor/scorer/target mismatch in solver pair")
            if (ma["fit_scene_groups"] != mb["fit_scene_groups"]
                    or ma["heldout_scene_groups"] != mb["heldout_scene_groups"]
                    or set(map(tuple, ma["fit_scene_groups"])) & set(map(tuple, ma["heldout_scene_groups"]))):
                raise ValueError("Scene groups differ or overlap")
            for bank in ("fit", "same_state_independent_noise", "heldout_scenes"):
                if ma["target_summaries"][bank]["array_hash"] != mb["target_summaries"][bank]["array_hash"]:
                    raise ValueError("Independent target bank differs between solvers")
            if any(v["environment_steps"] or v["critic_updates"] or v["total_actor_copy_steps"] != 256
                   for v in (a, b)):
                raise ValueError("Unregistered environment or critic update")
            digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest()
            pair_checks.append(dict(seed=seed, boundary=boundary, target_hash=a["target_hash"],
                actor_hash=a["actor_before_hash"], critic_hash=a["critic_hash"],
                fit_scene_groups=len(ma["fit_scene_groups"]),
                heldout_scene_groups=len(ma["heldout_scene_groups"]),
                fit_scene_groups_sha256=digest(ma["fit_scene_groups"]),
                heldout_scene_groups_sha256=digest(ma["heldout_scene_groups"]),
                candidate_bank_hashes={name: ma["target_summaries"][name]["array_hash"]
                    for name in ("fit", "same_state_independent_noise", "heldout_scenes")}))
            for solver, run in (("fixed_armijo", a), ("expanding_armijo", b)):
                with (fixed if solver == "fixed_armijo" else expanded).joinpath(
                        "solver_steps.csv").open(newline="") as stream:
                    logs = list(csv.DictReader(stream))
                if len(logs) != 256:
                    raise ValueError("Missing solver step trace")
                tail = logs[-32:]
                health.append(dict(seed=seed, boundary=boundary, solver=solver,
                    accepted_steps=sum(float(x["armijo_accepted"]) for x in logs),
                    median_final_step_size=sorted(float(x["accepted_step_size"]) for x in tail)[16],
                    median_final_gradient_norm=sorted(float(x["gradient_norm"]) for x in tail)[16],
                    total_backtracks=sum(max(0., float(x["line_search_attempts"]) -
                        (1. if solver == "fixed_armijo" else 0.)) for x in logs),
                    forward_expansions=sum(float(x.get("forward_expansion_accepted", 0)) for x in logs),
                    stop_reason=run["stop_diagnostic"]["reason"]))
                for milestone in run["milestones"]:
                    step = milestone["step"]
                    fit = milestone["metrics"]["fit"]
                    probe = milestone["metrics"]["same_state_independent_noise"]
                    held = milestone["metrics"]["heldout_scenes"]
                    accepted = sum(float(x["armijo_accepted"]) for x in logs[:step])
                    rows.append(dict(seed=seed, boundary=boundary, solver=solver, step=step,
                        actor_hash=milestone["actor_hash"],
                        fit_mmd=fit["mmd2"], probe_mmd=probe["mmd2"], heldout_mmd=held["mmd2"],
                        fit_target_delta_q=fit["target_delta_q"], fit_actor_delta_q=fit["actor_delta_q"],
                        fit_target_delta_priority=fit["target_delta_priority"],
                        fit_actor_delta_priority=fit["actor_delta_priority"],
                        heldout_target_delta_q=held["target_delta_q"],
                        heldout_actor_delta_q=held["actor_delta_q"],
                        heldout_target_delta_priority=held["target_delta_priority"],
                        heldout_actor_delta_priority=held["actor_delta_priority"],
                        fit_action_rms=fit["action_rms"],
                        fit_max_parent_rms=fit["max_parent_action_rms"],
                        heldout_max_parent_rms=held["max_parent_action_rms"],
                        cumulative_accepted_steps=accepted,
                        latest_gradient_norm=milestone["latest_gradient_norm"],
                        latest_step_size=milestone["latest_step_size"],
                        stop_reason=run["stop_diagnostic"]["reason"] if step == 256 else ""))
    args.out.mkdir(parents=True)
    with (args.out / "milestones.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    with (args.out / "solver_health.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(health[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(health)
    (args.out / "matched_boundaries.json").write_text(json.dumps(dict(
        schema="fixed-target-mstep-matched-summary-v1", matched_pairs=pair_checks,
        boundaries=6, rows=len(rows), actor_copy_steps_per_solver=1536,
        total_environment_steps=0, no_holdout_step_selection=True), indent=2) + "\n")


if __name__ == "__main__":
    main()
