"""Step-0 Manifest & Code Purification Audit + Run Publisher Helper."""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
RBFLOW_ROOT = REPO_ROOT / "code/RBflow"
sys.path[:0] = [str(RBFLOW_ROOT), str(RBFLOW_ROOT / "scenarios")]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def lines_sha256(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def cmd_audit(_args):
    from toydrive.config import Algorithm
    from task_scenarios_v1.manifest import load_manifest, rows_for_role

    proto = json.loads((REPO_ROOT / "configs/protocol_unified_312d.json").read_text())
    mc = proto["manifest_contract"]
    m_path = REPO_ROOT / mc["relative_path"]
    actual_file_sha = file_sha256(m_path)
    assert actual_file_sha == mc["manifest_file_sha256"], "Manifest file SHA mismatch!"

    m = load_manifest(m_path)
    fams = tuple(proto["families"])
    role_counts = {}
    role_shas = {}
    for role in ("TRAIN", "DEV", "TEST_ID", "TEST_OOD"):
        rows = [r for r in rows_for_role(m, role) if r["family"] in fams]
        role_counts[role] = len(rows)
        role_shas[role] = lines_sha256([r["scenario_id"] for r in rows])

    assert role_counts == {"TRAIN": 800, "DEV": 80, "TEST_ID": 160, "TEST_OOD": 30}
    assert role_shas["DEV"] == mc["dev_scenario_list_sha256"]
    assert role_shas["TEST_ID"] == mc["test_id_scenario_list_sha256"]
    assert role_shas["TEST_OOD"] == mc["test_ood_scenario_list_sha256"]

    # Verify legacy D ('terminal_plus_time') is strictly rejected by Algorithm
    rejected_legacy_d = False
    try:
        Algorithm(obs_dim=312, risk_readout="terminal_plus_time")
    except ValueError:
        rejected_legacy_d = True
    assert rejected_legacy_d, "Algorithm failed to reject legacy terminal_plus_time!"

    cfg_ok = Algorithm(obs_dim=312, risk_readout="terminal", risk_price=60.0)
    assert not hasattr(cfg_ok, "seed_risk_scale") and not hasattr(cfg_ok, "risk_multiplier")

    out = {
        "status": "PASS",
        "manifest_file_sha256": actual_file_sha,
        "role_counts": role_counts,
        "role_scenario_list_sha256": role_shas,
        "legacy_terminal_plus_time_rejected": rejected_legacy_d,
        "seed_risk_scale_absent": True,
    }
    target = REPO_ROOT / "eval_results/step0_manifest_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


def cmd_publish(args):
    runs_dir = Path(args.runs_dir).resolve()
    dest_root = REPO_ROOT / "eval_results" / args.dest_subdir
    dest_root.mkdir(parents=True, exist_ok=True)
    published = []
    for job_dir in sorted(runs_dir.iterdir()):
        if not job_dir.is_dir():
            continue
        out_job = dest_root / job_dir.name
        out_job.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "learning_curve.csv", "DONE.json", "test_episodes.json"):
            src = job_dir / fname
            if src.exists():
                shutil.copy2(src, out_job / fname)
        # Record SHA-256 of permanent checkpoints without committing huge binary .npz files
        ck_root = job_dir / "checkpoints"
        if ck_root.is_dir():
            ck_hashes = {}
            for ck in sorted(ck_root.iterdir()):
                if ck.is_dir() and (ck / "state.npz").exists():
                    entry = {"state_sha256": file_sha256(ck / "state.npz")}
                    if (ck / "conflict_slice.npz").exists():
                        entry["conflict_slice_sha256"] = file_sha256(ck / "conflict_slice.npz")
                    if (ck / "dev_eval.json").exists():
                        shutil.copy2(ck / "dev_eval.json", out_job / f"dev_{ck.name}.json")
                    ck_hashes[ck.name] = entry
            (out_job / "checkpoint_hashes.json").write_text(
                json.dumps(ck_hashes, indent=2) + "\n", encoding="utf-8"
            )
        published.append(job_dir.name)
    print("Published jobs:", published)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    pub = sub.add_parser("publish")
    pub.add_argument("--runs-dir", required=True)
    pub.add_argument("--dest-subdir", required=True)
    args = p.parse_args()
    if args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "publish":
        cmd_publish(args)


if __name__ == "__main__":
    main()
