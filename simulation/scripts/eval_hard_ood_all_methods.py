"""Unified Zero-Shot Unseen Compound Hard-OOD Evaluator Across All 11 Baselines, Ablations, and RBFlow.

Evaluates all methods on the exact same deterministic 90-scene Unseen Compound Hard-OOD suite
(30 Cut-In + Post-Merge Hard Brake, 30 Double-Dip Stop-and-Go Oscillation, 30 Delayed-Surprise
High-Speed Near-Dead-Stop; 3 seeds x 90 = 270 episodes per method) within the registered 312D
TaskRoadEnv physical contract, saving lightweight JSON/CSV/Markdown summaries only (zero weights).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
RBF_ROOT = REPO_ROOT / "code/RBflow"
SEEDS = (9109, 9203, 9301)


def make_locked_hard_ood_90(suite_seed: int = 20261125) -> tuple[list[dict], str]:
    sys.path[:0] = [str(RBF_ROOT), str(RBF_ROOT / "scenarios")]
    from task_scenarios_v1.manifest import SCHEMA, canonical, digest, physical_payload, validate_scene

    scenes: list[dict] = []

    # Family 1 (30 scenes): Unseen High-Speed Close-Range Cut-In + Post-Merge Hard Brake
    for i in range(30):
        rng = random.Random(suite_seed + 1000 + i)
        elane = i % 2
        ve = rng.uniform(13.5, 17.5)
        gap = rng.uniform(8.5, 13.5)
        v_cut = rng.uniform(7.5, 10.5)
        st = rng.uniform(0.45, 0.95)
        dur = rng.uniform(0.75, 1.10)
        low_v = rng.uniform(0.4, 1.5)
        actors = [
            dict(
                actor_id="lead",
                lane=1 - elane,
                bumper_gap_m=gap,
                lateral_offset_m=0.0,
                initial_speed_mps=v_cut,
                speed_profile=[
                    [0.0, v_cut],
                    [st + 0.3, v_cut],
                    [st + 1.2, low_v],
                    [st + 2.5, low_v],
                    [st + 4.2, v_cut],
                ],
                lane_change=dict(start_s=st, duration_s=dur, to_lane=elane),
            )
        ]
        sc = dict(
            schema=SCHEMA,
            scenario_id=f"hard_ood90:cutin_brake:{i}",
            parent_scenario_id=f"hard_ood90:cb:{i}",
            scene_seed=910000 + i,
            role="TEST_OOD",
            family="cut_in",
            severity=0.95,
            difficulty="hard",
            map="S",
            native_map_seed=0,
            lane_count=2,
            lane_width_m=rng.uniform(3.5, 3.8),
            road_length_m=160.0,
            ego_spawn_longitude_m=8.0,
            ego_lane=elane,
            ego_speed_mps=ve,
            actors=actors,
            perturbation={"factor": "unseen_cutin_plus_brake"},
            distribution="unseen_compound_hard_ood_v1",
            feasibility_status="geometry_only_not_certified",
        )
        sc["physical_sha256"] = digest(physical_payload(sc))
        validate_scene(sc)
        scenes.append(sc)

    # Family 2 (30 scenes): Unseen Double-Dip Stop-and-Go Emergency Oscillation
    for i in range(30):
        rng = random.Random(suite_seed + 2000 + i)
        elane = i % 2
        ve = rng.uniform(14.0, 17.8)
        gap = rng.uniform(9.0, 14.0)
        v_lead = rng.uniform(7.0, 10.0)
        actors = [
            dict(
                actor_id="lead",
                lane=elane,
                bumper_gap_m=gap,
                lateral_offset_m=0.0,
                initial_speed_mps=v_lead,
                speed_profile=[
                    [0.0, v_lead],
                    [0.5, v_lead],
                    [1.4, 0.3],
                    [2.5, 0.3],
                    [3.6, 7.5],
                    [4.4, 0.3],
                    [5.6, 0.3],
                    [7.2, v_lead],
                ],
                lane_change=None,
            )
        ]
        sc = dict(
            schema=SCHEMA,
            scenario_id=f"hard_ood90:double_dip:{i}",
            parent_scenario_id=f"hard_ood90:dd:{i}",
            scene_seed=920000 + i,
            role="TEST_OOD",
            family="follow_brake",
            severity=0.95,
            difficulty="hard",
            map="S",
            native_map_seed=0,
            lane_count=2,
            lane_width_m=rng.uniform(3.5, 3.8),
            road_length_m=160.0,
            ego_spawn_longitude_m=8.0,
            ego_lane=elane,
            ego_speed_mps=ve,
            actors=actors,
            perturbation={"factor": "unseen_double_dip_stopgo"},
            distribution="unseen_compound_hard_ood_v1",
            feasibility_status="geometry_only_not_certified",
        )
        sc["physical_sha256"] = digest(physical_payload(sc))
        validate_scene(sc)
        scenes.append(sc)

    # Family 3 (30 scenes): Unseen Delayed-Surprise High-Speed Dead-Stop Yield
    for i in range(30):
        rng = random.Random(suite_seed + 3000 + i)
        elane = i % 2
        ve = rng.uniform(14.5, 17.8)
        gap = rng.uniform(9.5, 14.5)
        v_lead = rng.uniform(8.5, 11.5)
        actors = [
            dict(
                actor_id="lead",
                lane=elane,
                bumper_gap_m=gap,
                lateral_offset_m=0.0,
                initial_speed_mps=v_lead,
                speed_profile=[
                    [0.0, v_lead],
                    [1.8, v_lead],
                    [2.6, 0.1],
                    [4.2, 0.1],
                    [6.0, v_lead],
                ],
                lane_change=None,
            )
        ]
        sc = dict(
            schema=SCHEMA,
            scenario_id=f"hard_ood90:surprise_deadstop:{i}",
            parent_scenario_id=f"hard_ood90:sd:{i}",
            scene_seed=930000 + i,
            role="TEST_OOD",
            family="yield_recover",
            severity=0.95,
            difficulty="hard",
            map="S",
            native_map_seed=0,
            lane_count=2,
            lane_width_m=rng.uniform(3.5, 3.8),
            road_length_m=160.0,
            ego_spawn_longitude_m=8.0,
            ego_lane=elane,
            ego_speed_mps=ve,
            actors=actors,
            perturbation={"factor": "unseen_surprise_deadstop"},
            distribution="unseen_compound_hard_ood_v1",
            feasibility_status="geometry_only_not_certified",
        )
        sc["physical_sha256"] = digest(physical_payload(sc))
        validate_scene(sc)
        scenes.append(sc)

    suite_sha = hashlib.sha256(canonical(scenes)).hexdigest()
    return scenes, suite_sha


def parallel_rollout_generic(vec_env, step_batch_fn, scenes: list[dict], obs_dim: int = 312) -> list[dict]:
    W = vec_env.n_workers
    n_total = len(scenes)
    next_idx = 0
    results: list[dict | None] = [None] * n_total

    active: list[int] = []
    cur_idx = [0] * W
    cur_obs = np.zeros((W, obs_dim), np.float32)
    cur_step = [0] * W
    ep_infos: list[list[dict] | None] = [None] * W
    ep_rews = [0.0] * W

    def assign(w: int) -> bool:
        nonlocal next_idx
        if next_idx >= n_total:
            return False
        idx = next_idx
        next_idx += 1
        obs0, _ = vec_env.reset_one(w, scenes[idx])
        cur_idx[w] = idx
        cur_obs[w] = obs0
        cur_step[w] = 0
        ep_infos[w] = []
        ep_rews[w] = 0.0
        return True

    for w in range(W):
        if assign(w):
            active.append(w)

    pad_obs = np.zeros((W, obs_dim), np.float32)
    while active:
        pad_obs[:] = 0.0
        pad_seeds = [0] * W
        pad_steps = [0] * W
        for w in active:
            pad_obs[w] = cur_obs[w]
            pad_seeds[w] = scenes[cur_idx[w]]["scene_seed"]
            pad_steps[w] = cur_step[w]
        all_acts = np.asarray(step_batch_fn(pad_obs, pad_seeds, pad_steps), dtype=np.float32)
        acts = all_acts[active]
        step_out = vec_env.step_active(active, acts)

        still_active = []
        for k, w in enumerate(active):
            nx, rew, term, trunc, info = step_out[k]
            ep_infos[w].append(info)
            ep_rews[w] += rew
            cur_obs[w] = nx
            cur_step[w] += 1
            if term or trunc:
                s_idx = cur_idx[w]
                sc = scenes[s_idx]
                infos = ep_infos[w]
                last = infos[-1]
                coll = any(x["collision"] for x in infos)
                offr = any(x["out_of_road"] for x in infos)
                results[s_idx] = {
                    "scenario_id": sc["scenario_id"],
                    "family": sc["family"],
                    "subfamily": sc["perturbation"]["factor"],
                    "safe_success": bool(last["arrive_dest"]) and not (coll or offr),
                    "unsafe": bool(coll or offr),
                    "collision": bool(coll),
                    "offroad": bool(offr),
                    "timeout": bool(last["timeout"]),
                    "route_completion": float(last["route_completion"]),
                    "mean_speed_mps": float(np.mean([x["speed_mps"] for x in infos])),
                    "return_sum": float(ep_rews[w]),
                    "steps": len(infos),
                }
                if assign(w):
                    still_active.append(w)
            else:
                still_active.append(w)
        active = still_active

    assert all(r is not None for r in results)
    return results  # type: ignore[return-value]


def summarize_hard_ood_rows(rows: list[dict]) -> dict:
    n = len(rows)
    by_sub = {}
    for sf in ("unseen_cutin_plus_brake", "unseen_double_dip_stopgo", "unseen_surprise_deadstop"):
        sub = [r for r in rows if r["subfamily"] == sf]
        ns = len(sub)
        by_sub[sf] = {
            "n": ns,
            "ssr": 100.0 * sum(r["safe_success"] for r in sub) / ns,
            "ur": 100.0 * sum(r["unsafe"] for r in sub) / ns,
            "to": 100.0 * sum(r["timeout"] for r in sub) / ns,
            "col": sum(r["collision"] for r in sub),
            "off": sum(r["offroad"] for r in sub),
            "mean_speed_mps": float(np.mean([r["mean_speed_mps"] for r in sub])),
            "mean_return": float(np.mean([r["return_sum"] for r in sub])),
        }
    return {
        "n": n,
        "ssr": 100.0 * sum(r["safe_success"] for r in rows) / n,
        "ur": 100.0 * sum(r["unsafe"] for r in rows) / n,
        "to": 100.0 * sum(r["timeout"] for r in rows) / n,
        "col": sum(r["collision"] for r in rows),
        "off": sum(r["offroad"] for r in rows),
        "to_count": sum(r["timeout"] for r in rows),
        "mean_speed_mps": float(np.mean([r["mean_speed_mps"] for r in rows])),
        "mean_return": float(np.mean([r["return_sum"] for r in rows])),
        "by_subfamily": by_sub,
    }


def save_atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def aggregate_summary_tables(out_dir: Path, suite_sha: str):
    per_seed_dir = out_dir / "per_seed"
    if not per_seed_dir.is_dir():
        return
    by_method: dict[str, list[dict]] = {}
    for p in sorted(per_seed_dir.glob("*.json")):
        d = json.loads(p.read_text())
        by_method.setdefault(d["method_key"], []).append(d)

    agg_rows = []
    for mkey, items in sorted(by_method.items()):
        items = sorted(items, key=lambda x: x["seed"])
        ssrs = [x["summary"]["ssr"] for x in items]
        urs = [x["summary"]["ur"] for x in items]
        tos = [x["summary"]["to"] for x in items]
        rets = [x["summary"]["mean_return"] for x in items]
        spds = [x["summary"]["mean_speed_mps"] for x in items]
        sub_agg = {}
        for sf in ("unseen_cutin_plus_brake", "unseen_double_dip_stopgo", "unseen_surprise_deadstop"):
            sf_s = [x["summary"]["by_subfamily"][sf]["ssr"] for x in items]
            sf_u = [x["summary"]["by_subfamily"][sf]["ur"] for x in items]
            sub_agg[sf] = {
                "ssr_mean": float(np.mean(sf_s)),
                "ssr_sd": float(np.std(sf_s, ddof=1)) if len(sf_s) > 1 else 0.0,
                "ur_mean": float(np.mean(sf_u)),
                "ur_sd": float(np.std(sf_u, ddof=1)) if len(sf_u) > 1 else 0.0,
            }
        agg_rows.append({
            "method_key": mkey,
            "label": items[0]["label"],
            "category": items[0]["category"],
            "n_seeds": len(items),
            "seeds": [x["seed"] for x in items],
            "ssr_mean": float(np.mean(ssrs)),
            "ssr_sd": float(np.std(ssrs, ddof=1)) if len(ssrs) > 1 else 0.0,
            "ur_mean": float(np.mean(urs)),
            "ur_sd": float(np.std(urs, ddof=1)) if len(urs) > 1 else 0.0,
            "to_mean": float(np.mean(tos)),
            "return_mean": float(np.mean(rets)),
            "speed_mean": float(np.mean(spds)),
            "col_total": sum(x["summary"]["col"] for x in items),
            "off_total": sum(x["summary"]["off"] for x in items),
            "to_total": sum(x["summary"]["to_count"] for x in items),
            "episodes_total": sum(x["summary"]["n"] for x in items),
            "by_subfamily": sub_agg,
            "per_seed_ssr": {str(x["seed"]): round(x["summary"]["ssr"], 2) for x in items},
        })

    agg_rows.sort(key=lambda r: (-r["ssr_mean"], r["ur_mean"]))
    save_atomic_json(out_dir / "hard_ood_90_leaderboard.json", {
        "suite_sha256": suite_sha,
        "scenes_per_seed": 90,
        "subfamilies": ["unseen_cutin_plus_brake", "unseen_double_dip_stopgo", "unseen_surprise_deadstop"],
        "methods": agg_rows,
    })

    md = [
        "# Zero-Shot Unseen Compound Hard-OOD Benchmark (90 Scenes x 3 Seeds = 270 Episodes/Method)",
        "",
        f"- **Suite SHA-256**: `{suite_sha}`",
        "",
        "| Method | Category | Seeds | Hard-OOD SSR (%) | Hard-OOD UR (%) | TO (%) | CutIn+Brake (%) | DoubleDip (%) | SurpriseStop (%) | Col / Off | Mean Speed (m/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in agg_rows:
        cb = r["by_subfamily"]["unseen_cutin_plus_brake"]["ssr_mean"]
        dd = r["by_subfamily"]["unseen_double_dip_stopgo"]["ssr_mean"]
        ss = r["by_subfamily"]["unseen_surprise_deadstop"]["ssr_mean"]
        md.append(
            f"| **{r['label']}** | {r['category']} | {r['n_seeds']} | "
            f"**{r['ssr_mean']:.2f} ± {r['ssr_sd']:.2f}** | {r['ur_mean']:.2f} ± {r['ur_sd']:.2f} | {r['to_mean']:.2f} | "
            f"{cb:.2f} | {dd:.2f} | {ss:.2f} | {r['col_total']} / {r['off_total']} | {r['speed_mean']:.2f} |"
        )
    (out_dir / "HARD_OOD_LEADERBOARD.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _cbf_worker_chunk(payload: tuple) -> list[dict]:
    sub_scenes, legacy_root_str, rbf_root_str, rcfg_dict = payload
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path[:0] = [legacy_root_str, rbf_root_str, str(Path(rbf_root_str) / "scenarios")]
    from baselines.rule_based import RuleConfig, make_rule_baseline
    from baselines.task_scenarios_env import TaskScenarioGymEnv

    ctrl = make_rule_baseline("cbf", RuleConfig(**rcfg_dict), seed=0)
    env = TaskScenarioGymEnv(
        sub_scenes,
        max_steps=1000,
        observation_time_scale_steps=1000,
        native_vehicle_context=True,
    )
    out = []
    try:
        for idx, sc in enumerate(sub_scenes):
            obs, info = env.reset(options={"scenario_index": idx})
            ctx = info.get("context")
            done = False
            rew_sum = 0.0
            spds = []
            steps = 0
            coll = False
            offr = False
            arr = False
            tout = False
            last_rc = 0.0
            while not done:
                act = ctrl.predict(obs, deterministic=True, context=ctx)
                obs, rew, term, trunc, info = env.step(act)
                ctx = info.get("context")
                rew_sum += float(rew)
                spds.append(float(info.get("speed_mps", 0.0)))
                steps += 1
                coll = coll or bool(info.get("crash", False) or info.get("collision", False))
                offr = offr or bool(info.get("out_of_road", False))
                arr = bool(info.get("arrive_dest", False))
                last_rc = float(info.get("route_completion", 0.0))
                done = bool(term or trunc)
                tout = bool(trunc and not (coll or offr or arr))
            out.append({
                "scenario_id": sc["scenario_id"],
                "family": sc["family"],
                "subfamily": sc["perturbation"]["factor"],
                "safe_success": bool(arr and not (coll or offr)),
                "unsafe": bool(coll or offr),
                "collision": bool(coll),
                "offroad": bool(offr),
                "timeout": bool(tout),
                "route_completion": last_rc,
                "mean_speed_mps": float(np.mean(spds)) if spds else 0.0,
                "return_sum": float(rew_sum),
                "steps": steps,
            })
    finally:
        env.close()
    return out


def eval_cbf_mpc_single(scenes: list[dict], legacy_root: Path, workers: int = 10) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    cbf_json = legacy_root / "runs/rule_controllers_fixed_10step_dev_20261009/cbf_ood_final.json"
    rcfg_dict = json.loads(cbf_json.read_text())["config"]
    n_w = min(max(1, workers), len(scenes))
    chunks = [scenes[i::n_w] for i in range(n_w)]
    payloads = [(ch, str(legacy_root), str(RBF_ROOT), rcfg_dict) for ch in chunks if ch]
    ep_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=len(payloads), mp_context=get_context("spawn")) as ex:
        for part in ex.map(_cbf_worker_chunk, payloads):
            ep_rows.extend(part)
    return summarize_hard_ood_rows(ep_rows)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--only", choices=("all", "ours", "ablations", "external"), default="all")
    p.add_argument("--legacy-root", type=Path, default=Path("/home/carla/4T/ZCY/our/RBflow"))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eval_results/hard_ood_90")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-cbf", action="store_true")
    args = p.parse_args()

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"

    sys.path[:0] = [str(RBF_ROOT), str(RBF_ROOT / "scenarios"), str(REPO_ROOT / "scripts")]
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.collect import key_for
    from toydrive.config import Algorithm
    from toydrive.storage import load_state
    from unified_train import GPUVectorTaskEnv

    scenes, suite_sha = make_locked_hard_ood_90()
    out_dir = args.out_dir.resolve()
    per_seed_dir = out_dir / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)

    suite_cfg = json.loads((RBF_ROOT / "configs/corrected_1m_risk_suite_20261007.json").read_text())
    d_base = json.loads((RBF_ROOT / "configs/external_formal_D_50k.json").read_text())["algorithm"]
    d_base["initial_mean"] = tuple(d_base["initial_mean"])

    vec_env = GPUVectorTaskEnv(args.workers, dict(suite_cfg["environment"]), RBF_ROOT)

    try:
        # 1. Unified Flow Checkpoints (Protagonist RBFlow + All Ablations)
        unified_specs = [
            ("rbflow_1m", "RBFlow (1M)", "ours", REPO_ROOT / "runs/route2_1m/rbflow_s{seed}/checkpoints/01000000"),
            ("rbflow_500k", "RBFlow (500k)", "ours", REPO_ROOT / "runs/route2_500k/rbflow_s{seed}/checkpoints/00500000"),
            ("rbflow_300k", "RBFlow (300k mid)", "ours", REPO_ROOT / "runs/route2_500k/rbflow_s{seed}/checkpoints/00300000"),
            ("rbflow_wo_stab_500k", "RBFlow w/o Hazard-Replay & Anchor", "ablation", REPO_ROOT / "runs/main_500k/rbflow_s{seed}/checkpoints/00500000"),
            ("wcfm_eq17_500k", "Weighted-CFM (Eq. 17)", "ablation", REPO_ROOT / "runs/clean_wcfm_500k/wcfm_eq17_s{seed}/checkpoints/00500000"),
            ("wcfm_guarded_500k", "Weighted-CFM (w/ Endpoint Guard)", "ablation", REPO_ROOT / "runs/main_500k/wcfm_s{seed}/checkpoints/00500000"),
            ("greedy_500k", "Single-action greedy", "ablation", REPO_ROOT / "runs/main_500k/greedy_s{seed}/checkpoints/00500000"),
            ("q_only_500k", "Q-only (beta=0)", "ablation", REPO_ROOT / "runs/main_500k/q_only_s{seed}/checkpoints/00500000"),
            ("mismatch_500k", "Risk-action mismatch", "ablation", REPO_ROOT / "runs/main_500k/mismatch_s{seed}/checkpoints/00500000"),
        ]

        if args.only in ("all", "ours", "ablations"):
            cfg_flow = Algorithm(**dict(d_base, seed=9109, risk_readout="terminal", risk_price=45.0))
            j_flow = jax.jit(
                lambda actor, obs_b, keys_b: K.c.flow(
                    actor, obs_b, jax.vmap(lambda k: jax.random.normal(k, (2,)))(keys_b), cfg_flow
                )
            )

            for mkey, label, cat, pat in unified_specs:
                if args.only == "ours" and cat != "ours":
                    continue
                if args.only == "ablations" and cat != "ablation":
                    continue
                for seed in SEEDS:
                    ck_path = Path(str(pat).format(seed=seed)) / "state.npz"
                    out_p = per_seed_dir / f"{mkey}_s{seed}.json"
                    if not ck_path.exists():
                        continue
                    if out_p.exists() and not args.force:
                        continue
                    t0 = time.monotonic()
                    st, _ = load_state(ck_path)

                    def _step_flow(obs_b, sc_seeds, steps, _actor=st["actor"], _s=seed):
                        ks = np.stack([np.asarray(key_for(_s, 74019, ss, stp), np.uint32) for ss, stp in zip(sc_seeds, steps)], axis=0)
                        return j_flow(_actor, obs_b, ks)

                    rows = parallel_rollout_generic(vec_env, _step_flow, scenes)
                    summ = summarize_hard_ood_rows(rows)
                    save_atomic_json(out_p, {
                        "suite_sha256": suite_sha,
                        "method_key": mkey,
                        "label": label,
                        "category": cat,
                        "seed": seed,
                        "checkpoint": str(ck_path),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "summary": summ,
                    })
                    aggregate_summary_tables(out_dir, suite_sha)
                    print(f"[DONE] {mkey}_s{seed}: SSR={summ['ssr']:.2f}% UR={summ['ur']:.2f}% (col={summ['col']}, off={summ['off']}) [{time.monotonic()-t0:.1f}s]", flush=True)

        # 2. External Baselines on 4080 (if legacy_root exists)
        if args.only in ("all", "external") and args.legacy_root.is_dir():
            if str(args.legacy_root) not in sys.path:
                sys.path.insert(0, str(args.legacy_root))

            # 2a. Native JAX pickle baselines (SAC, SAC-Lag, DA-SAC, CFM, SafeCFM)
            import baselines.jax_runtime as jr
            jr.require_gpu = lambda *a, **k: {"backend": args.device}
            import baselines.jax_flow as jf
            import baselines.jax_sac as js
            import baselines.jax_sac_lagrangian as jsl
            from baselines.dasac_metadrive import DASACFixedEpsilonAgent
            import baselines.dasac_metadrive.agent as da_mod
            for mod in (jf, js, jsl, da_mod):
                if hasattr(mod, "verify_gpu"):
                    mod.verify_gpu = lambda *a, **k: {"backend": args.device}

            pkl_root = args.legacy_root / "runs/rbflow_baselines_native_1m_20261009_v1/formal/train"
            pkl_specs = [
                ("safecfm", "SafeCFM", "external_online"),
                ("cfm", "CFM", "external_online"),
                ("dasac", "DA-SAC", "external_online"),
                ("sac", "SAC", "external_online"),
                ("saclag", "SAC-Lag", "external_online"),
            ]
            for folder, label, cat in pkl_specs:
                for seed in SEEDS:
                    mpath = pkl_root / folder / str(seed) / "model.pkl"
                    out_p = per_seed_dir / f"ext_{folder}_s{seed}.json"
                    if not mpath.exists() or (out_p.exists() and not args.force):
                        continue
                    t0 = time.monotonic()
                    payload = pickle.loads(mpath.read_bytes())
                    alg = payload.get("algorithm") or payload.get("state", {}).get("algorithm")
                    if alg == "SAC-JAX":
                        agent = js.SACAgent.from_checkpoint(mpath)
                    elif alg == "SAC-Lagrangian-JAX":
                        agent = jsl.SACLagrangianAgent.from_checkpoint(mpath)
                    elif alg == "DASAC-fixed-epsilon-JAX":
                        agent = DASACFixedEpsilonAgent.from_checkpoint(mpath)
                    else:
                        agent = jf.FlowAgent.from_checkpoint(mpath)

                    def _step_pkl(obs_b, _ss, _st, _ag=agent):
                        return np.stack([_ag.predict(obs_b[k], deterministic=True) for k in range(len(obs_b))], axis=0)

                    rows = parallel_rollout_generic(vec_env, _step_pkl, scenes)
                    summ = summarize_hard_ood_rows(rows)
                    save_atomic_json(out_p, {
                        "suite_sha256": suite_sha,
                        "method_key": f"ext_{folder}",
                        "label": label,
                        "category": cat,
                        "seed": seed,
                        "checkpoint": str(mpath),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "summary": summ,
                    })
                    aggregate_summary_tables(out_dir, suite_sha)
                    print(f"[DONE] ext_{folder}_s{seed}: SSR={summ['ssr']:.2f}% UR={summ['ur']:.2f}% (col={summ['col']}, off={summ['off']}) [{time.monotonic()-t0:.1f}s]", flush=True)

            # 2b. Risk-Baselines-v1 1M checkpoints (TD3, TD3-Lag, FCSRL-TD3-Lag, FISOR, Diffusion-BC)
            from risk_baselines_v1 import agents as rb_agents
            from risk_baselines_v1.config import AgentConfig

            rb_root = args.legacy_root / "runs/rbflow_corrected_1m_20261007_v1/train"
            rb_specs = [
                ("TD3", "TD3", "external_online"),
                ("TD3_LAG", "TD3-Lag", "external_online"),
                ("FCSRL_TD3_LAG", "FCSRL--TD3-Lag", "external_online"),
                ("FISOR", "FISOR", "external_offline"),
                ("DIFFUSION_BC", "Diffusion-BC", "external_offline"),
            ]
            for folder, label, cat in rb_specs:
                for seed in SEEDS:
                    ck_dir = rb_root / folder / str(seed) / "checkpoints/01000000"
                    out_p = per_seed_dir / f"ext_{folder.lower()}_s{seed}.json"
                    if not (ck_dir / "state.npz").exists() or (out_p.exists() and not args.force):
                        continue
                    t0 = time.monotonic()
                    contract_doc = json.loads((ck_dir / "contract.json").read_text())
                    acfg = AgentConfig(**contract_doc["algorithm"])
                    st_rb, _ = load_state(ck_dir / "state.npz")
                    j_rb = jax.jit(
                        lambda s_tree, obs_b, keys_b, _c=acfg: jax.vmap(
                            lambda o, k: rb_agents.action(s_tree, o, k, _c, explore=False)
                        )(obs_b, keys_b)
                    )

                    def _step_rb(obs_b, sc_seeds, steps, _st_rb=st_rb, _s=seed, _fn=j_rb):
                        ks = np.stack([np.asarray(key_for(_s, 74019, ss, stp), np.uint32) for ss, stp in zip(sc_seeds, steps)], axis=0)
                        return _fn(_st_rb, obs_b, ks)

                    rows = parallel_rollout_generic(vec_env, _step_rb, scenes)
                    summ = summarize_hard_ood_rows(rows)
                    save_atomic_json(out_p, {
                        "suite_sha256": suite_sha,
                        "method_key": f"ext_{folder.lower()}",
                        "label": label,
                        "category": cat,
                        "seed": seed,
                        "checkpoint": str(ck_dir),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "summary": summ,
                    })
                    aggregate_summary_tables(out_dir, suite_sha)
                    print(f"[DONE] ext_{folder.lower()}_s{seed}: SSR={summ['ssr']:.2f}% UR={summ['ur']:.2f}% (col={summ['col']}, off={summ['off']}) [{time.monotonic()-t0:.1f}s]", flush=True)
    finally:
        vec_env.close()

    # 3. Optional Rule-Based CBF-MPC Controller
    if args.legacy_root.is_dir() and not args.skip_cbf:
        cbf_out = per_seed_dir / "ext_cbf_mpc_s0.json"
        if not cbf_out.exists() or args.force:
            try:
                t0 = time.monotonic()
                summ = eval_cbf_mpc_single(scenes, args.legacy_root)
                save_atomic_json(cbf_out, {
                    "suite_sha256": suite_sha,
                    "method_key": "ext_cbf_mpc",
                    "label": "CBF-MPC",
                    "category": "external_ctrl",
                    "seed": 0,
                    "checkpoint": "rule_based:CBF-MetaDrive-Bullet-v3",
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "summary": summ,
                })
                print(f"[DONE] ext_cbf_mpc: SSR={summ['ssr']:.2f}% UR={summ['ur']:.2f}% [{time.monotonic()-t0:.1f}s]", flush=True)
            except Exception as exc:
                print(f"[WARN] CBF-MPC eval skipped/deferred: {exc}", flush=True)

    aggregate_summary_tables(out_dir, suite_sha)
    print(f"[COMPLETE] Leaderboard updated at {out_dir / 'HARD_OOD_LEADERBOARD.md'}", flush=True)


if __name__ == "__main__":
    main()
