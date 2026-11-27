"""Compare the registered score-aligned solve with both frozen-target controls."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    for name in ("fixed", "expanded", "aligned", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    runs = {k: getattr(a, k) for k in ("fixed", "expanded", "aligned")}
    for path in runs.values():
        if read(path / "summary.json")["status"] != "COMPLETE":
            raise ValueError(f"Incomplete run: {path}")
    rows, checks = [], []
    for seed in (8107, 8209, 8311):
        for boundary in ("25k", "50k"):
            results = {name: read(path / str(seed) / boundary / "result.json")
                       for name, path in runs.items()}
            frozen = {name: read(path / str(seed) / boundary / "frozen_boundary.json")
                      for name, path in runs.items()}
            anchor = results["fixed"]
            for name in ("expanded", "aligned"):
                other = results[name]
                for key in ("checkpoint", "actor_before_hash", "critic_hash", "target_hash"):
                    if other[key] != anchor[key]:
                        raise ValueError(f"Unmatched {key}: {seed}/{boundary}/{name}")
                for key in ("fit_scene_groups", "heldout_scene_groups"):
                    if frozen[name][key] != frozen["fixed"][key]:
                        raise ValueError(f"Unmatched scenes: {seed}/{boundary}/{name}")
                for bank in ("fit", "same_state_independent_noise", "heldout_scenes"):
                    if (frozen[name]["target_summaries"][bank]["array_hash"] !=
                            frozen["fixed"]["target_summaries"][bank]["array_hash"]):
                        raise ValueError(f"Unmatched candidate bank: {seed}/{boundary}/{name}/{bank}")
            for name, result in results.items():
                if (result["environment_steps"] != 0 or result["critic_updates"] != 0
                        or not 0 <= result["total_actor_copy_steps"] <= 256
                        or result["heldout_used_for_step_selection"]
                        or result["target_refreshed"]):
                    raise ValueError(f"Unregistered interaction or target refresh: {seed}/{boundary}/{name}")
                for snapshot in result["milestones"]:
                    row = dict(seed=seed, boundary=boundary, solver=name, step=snapshot["step"],
                               actor_hash=snapshot["actor_hash"])
                    for bank in ("fit", "same_state_independent_noise", "heldout_scenes"):
                        metrics = snapshot["metrics"][bank]
                        for key in ("mmd2", "action_rms", "max_parent_action_rms",
                                    "target_delta_q", "actor_delta_q", "target_delta_priority",
                                    "actor_delta_priority"):
                            row[f"{bank}_{key}"] = metrics[key]
                        for score in ("q", "priority"):
                            for key in ("residual_mae", "residual_rmse", "mean_signed_residual",
                                        "opposite_direction_count"):
                                label = f"{key}_{score}"
                                row[f"{bank}_{label}"] = metrics.get(label, "")
                                row[f"{bank}_{label}_available"] = label in metrics
                    row["cumulative_accepted_steps"] = snapshot["cumulative_accepted_steps"]
                    row["latest_step_size"] = snapshot["latest_step_size"]
                    row["stop_reason"] = result["stop_diagnostic"]["reason"] if snapshot is result["milestones"][-1] else ""
                    rows.append(row)
            aligned = results["aligned"]
            with (runs["aligned"] / str(seed) / boundary / "solver_steps.csv").open(newline="") as stream:
                steps = list(csv.DictReader(stream))
            if len(steps) != aligned["total_actor_copy_steps"]:
                raise ValueError("Incomplete score-aligned solver trace")
            checks.append(dict(seed=seed, boundary=boundary,
                actor_hash=anchor["actor_before_hash"], critic_hash=anchor["critic_hash"],
                target_hash=anchor["target_hash"],
                fit_scale_q=frozen["aligned"]["score_scale_q"],
                fit_scale_priority=frozen["aligned"]["score_scale_c"],
                accepted_steps=sum(float(x["armijo_accepted"]) for x in steps),
                accepted_without_parameter_change=sum(
                    float(x["armijo_accepted"]) > 0 and float(x["parameter_changed"]) == 0
                    for x in steps),
                final_step_size=float(steps[-1]["accepted_step_size"]) if steps else 0.,
                actual_attempted_steps=len(steps),
                solver_implementation=aligned.get("solver_implementation", "historical_v1"),
                stop_reason=aligned["stop_diagnostic"]["reason"]))
    a.out.mkdir(parents=True)
    with (a.out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    with (a.out / "checks.json").open("w") as stream:
        json.dump(dict(matched_boundaries=checks, solver_names=list(runs),
                       total_environment_steps=0, holdout_used_for_step_selection=False),
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
