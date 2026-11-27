"""Deterministic DEV-only selector for Step-1 global beta_star (default 200k cutoff).

Reads Step-1 runs (beta in {30, 45, 60, 75}, seed=9109, zero TEST access),
ranks strictly by:
  1. Highest target-step (200k) full-80-scene DEV SSR (%)
  2. Lowest target-step (200k) full-80-scene DEV UR (%)
  3. Highest mean full-80-scene DEV SSR across {100k, 150k, 200k} (convergence speed & stability)
  4. Highest target-step (200k) DEV Mean Return
Writes configs/locked_global_beta.yaml and eval_results/step1_beta_calibration_summary.json.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--betas", nargs="+", type=float, default=[30.0, 45.0, 60.0, 75.0])
    p.add_argument("--seed", type=int, default=9109)
    p.add_argument("--target-step", type=int, default=200000)
    args = p.parse_args()

    sweep_dir = Path(args.sweep_dir).resolve()
    t_step = int(args.target_step)
    candidates = []

    for b in args.betas:
        b_tag = f"{b:g}"
        job_dir = sweep_dir / f"rbflow_b{b_tag}_s{args.seed}"
        curve_path = job_dir / "learning_curve.csv"
        if not curve_path.exists():
            raise FileNotFoundError(f"Missing learning_curve.csv in {job_dir}")
        assert not (job_dir / "test_episodes.json").exists(), "Step-1 must NEVER touch TEST!"
        if (job_dir / "DONE.json").exists():
            done = json.loads((job_dir / "DONE.json").read_text())
            assert "TEST_ID" not in done and "TEST_OOD" not in done, "Step-1 must NEVER touch TEST!"

        with curve_path.open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= t_step]
        by_step = {int(r["step"]): r for r in rows}
        if t_step not in by_step:
            raise FileNotFoundError(f"Target step {t_step} not yet reached in {job_dir} (got {sorted(by_step)})")

        rt = by_step[t_step]
        full_marks = [s for s in (100000, 150000, t_step) if s in by_step]
        mean_full_ssr = float(sum(float(by_step[s]["dev_ssr"]) for s in full_marks) / len(full_marks))
        ssr_t = float(rt["dev_ssr"])
        ur_t = float(rt["dev_ur"])
        ret_t = float(rt["dev_return"])

        candidates.append({
            "beta": float(b),
            "target_step": t_step,
            "dev_target_ssr": ssr_t,
            "dev_target_ur": ur_t,
            "dev_target_col": int(rt["dev_col"]),
            "dev_target_off": int(rt["dev_off"]),
            "dev_100k_150k_200k_mean_ssr": round(mean_full_ssr, 4),
            "dev_target_return": ret_t,
            "curve": rows,
            "rank_key": (ssr_t, -ur_t, mean_full_ssr, ret_t),
        })

    ranked = sorted(candidates, key=lambda c: c["rank_key"], reverse=True)
    winner = ranked[0]
    beta_star = winner["beta"]

    yaml_path = REPO_ROOT / "configs/locked_global_beta.yaml"
    yaml_lines = [
        "# Strictly locked on 80-scene DEV cohort in Step 1 (zero TEST access)",
        f"beta_star: {beta_star:g}",
        f"calibration_seed: {args.seed}",
        f"calibration_steps: {t_step}",
        f"selected_dev_ssr: {winner['dev_target_ssr']}",
        f"selected_dev_ur: {winner['dev_target_ur']}",
        f"selected_dev_100k_150k_200k_mean_ssr: {winner['dev_100k_150k_200k_mean_ssr']}",
        f"selected_dev_return: {winner['dev_target_return']}",
    ]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    summary_out = {
        "beta_star": beta_star,
        "target_step": t_step,
        "selection_rule": "(dev_200k_ssr desc, dev_200k_ur asc, mean_100k_150k_200k_ssr desc, dev_200k_return desc)",
        "candidates": [{k: v for k, v in c.items() if k != "rank_key"} for c in ranked],
    }
    sum_path = REPO_ROOT / "eval_results/step1_beta_calibration_summary.json"
    sum_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print(
        f"LOCKED beta_star = {beta_star:g} @ {t_step} | "
        f"DEV SSR={winner['dev_target_ssr']}% UR={winner['dev_target_ur']}% "
        f"Mean(100k-200k)={winner['dev_100k_150k_200k_mean_ssr']}% Ret={winner['dev_target_return']}"
    )


if __name__ == "__main__":
    main()
