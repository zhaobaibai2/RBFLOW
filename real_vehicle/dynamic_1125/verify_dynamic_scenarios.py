#!/usr/bin/env python3
"""Closed-Loop End-to-End Verification Suite for 2026-11-25 Unified Static+Dynamic Kit.

Tests the COMPLETE online stack (WorldMultiObjectTracker + corridor_radar +
386-D RealDynamicSurvivalEnsemble + RealDynamicBaseFlow + OnlineDynamicRBFlowController +
ego-continuous spline + asymmetric smoothing + kinematic Kaiyi bicycle + real 1124
roadside tree clutter with LiDAR jitter) across ALL 7 required scenarios comparing
`Old Flow (beta=0)` vs `RBFlow (beta=18)`:
  1. Static obstacle (must bypass smoothly WITHOUT 1124's mid-bypass stop-go pulsing!)
  2. Slow pedestrian full crossing (0.65 m/s, R->L)
  3. Normal pedestrian full crossing (1.25 m/s, R->L)
  4. Cyclist medium-speed crossing (2.3 m/s, R->L)
  5. Cyclist fast crossing (3.6 m/s, L->R)
  6. Halfway-stop hesitant pedestrian (0.65 m/s -> stops dead at d=0 -> MUST switch to left bypass!)
  7. Compound scenario (static right-lane bicycle + secondary emerging crossing pedestrian)

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`). Also saves realistic `frames.jsonl`
logs into `checkpoints/sim_verification_logs/` to smoke-test `plot_dynamic_results.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

from models_dynamic import (
    OBSERVATION_DIM,
    PATH_POINTS,
    OnlineDynamicRBFlowController,
    RealCarGeometry,
    build_dynamic_observation,
    corridor_radar,
    decode_action_to_plan,
    load_flow_checkpoint,
    load_risk_checkpoint,
)
from tracker import WorldMultiObjectTracker, enu_to_rfu

DEFAULT_DIR = Path(__file__).resolve().parent


def make_roadside_trees(road_len_m: float = 55.0) -> List[Tuple[float, float, float]]:
    """Dense stationary roadside clutter matching real 2026-11-24 `distance_summary.json`."""
    trees = []
    for e_m in np.arange(3.0, road_len_m, 2.2):
        # Road runs along +East; right curb is -North (`d = +2.6..+3.6 m` -> `N = -2.6..-3.6 m`)
        n_m = -2.75 - 0.85 * ((int(e_m * 10) % 5) / 4.0)
        trees.append((float(e_m), float(n_m), 0.50))
    return trees


def world_path_to_rfu(ego_e: float, ego_n: float, ego_yaw: float, road_len: float = 80.0) -> np.ndarray:
    """Express the straight nominal right-lane centerline `(E, N=0)` in vehicle RFU."""
    s_start = max(0.0, ego_e)
    es = np.linspace(s_start, s_start + 24.0, PATH_POINTS)
    pts = np.empty((PATH_POINTS, 2), dtype=np.float32)
    for i, e_pt in enumerate(es):
        r, f = enu_to_rfu(float(e_pt), 0.0, ego_e, ego_n, ego_yaw)
        pts[i, 0] = r
        pts[i, 1] = f
    return pts


def run_closed_loop_episode(
    controller: OnlineDynamicRBFlowController,
    geom: RealCarGeometry,
    *,
    scenario_name: str,
    mode: str,
    actor_fn: Callable[[float, float], List[Dict[str, float]]],
    goal_e: float = 34.0,
    max_steps: int = 260,
    max_speed: float = 2.2,
    seed: int = 0,
    save_jsonl_path: Path | None = None,
) -> Dict[str, object]:
    """Simulate a full closed-loop Kaiyi run at 10 Hz with noisy LiDAR + roadside clutter."""
    rng = np.random.default_rng(seed)
    tracker = WorldMultiObjectTracker()
    trees = make_roadside_trees(goal_e + 18.0)

    # Kaiyi ego state in World ENU (road goes along +East, left lane is +North, right curb is -North)
    ego_e = 0.0
    ego_n = 0.0
    ego_yaw = 0.0  # rad CCW from East
    ego_v = 1.9    # approaching at steady cruise ~1.9 m/s
    prev_action = np.array([0.0, 0.08], dtype=np.float32)

    dt = 0.10
    collided = False
    offroad = False
    collision_detail = ""
    min_phys_clearance = 50.0
    peak_left_m = 0.0
    bypass_speeds: List[float] = []
    solve_times_ms: List[float] = []
    n_stops_in_bypass = 0
    saw_moving_lock = False
    saw_stop_transition = False
    frames_out: List[Dict] = []

    for step in range(max_steps):
        t = step * dt
        actors = actor_fn(t, ego_e)

        # Build FusionInterface.obstacledata (9 floats/object, latv=0.0 exactly like Kaiyi!)
        obstacledata: List[float] = []
        for ac in actors:
            r_rfu, f_rfu = enu_to_rfu(ac["e"], ac["n"], ego_e, ego_n, ego_yaw)
            # Realistic ±0.04 m LiDAR centroid jitter
            r_j = r_rfu + float(rng.normal(0.0, 0.04))
            f_j = f_rfu + float(rng.normal(0.0, 0.04))
            if -4.0 <= f_j <= 30.0 and -8.0 <= r_j <= 8.0:
                diam = 2.0 * ac["r"]
                obstacledata.extend([0.0, diam, diam, 1.6, r_j, f_j, 0.0, -ego_v, 0.0])

        # Inject dense real-world roadside trees (+2.75..+3.6 m right) with ±0.05 m LiDAR jitter
        for te, tn, tr in trees:
            r_rfu, f_rfu = enu_to_rfu(te, tn, ego_e, ego_n, ego_yaw)
            if -3.0 <= f_rfu <= 29.0 and -6.5 <= r_rfu <= 5.5:
                obstacledata.extend([
                    0.0, 2.0 * tr, 2.0 * tr, 2.0,
                    r_rfu + float(rng.normal(0.0, 0.05)),
                    f_rfu + float(rng.normal(0.0, 0.05)),
                    0.0, -ego_v, 0.0,
                ])

        path_rfu_xy = world_path_to_rfu(ego_e, ego_n, ego_yaw, goal_e + 30.0)
        flat_path = path_rfu_xy.reshape(-1).tolist()

        # 1. Tracker update (exactly as in ros2_rbflow_dynamic_node.py)
        dyn_42, tracked_slots = tracker.update(
            ts=t,
            obstacledata=obstacledata,
            path_xy=path_rfu_xy,
            yaw_deg=math.degrees(ego_yaw),
            ego_speed=ego_v,
            ego_enu_override=(ego_e, ego_n),
        )
        for sl in tracked_slots:
            if sl.moving_conf >= 0.45:
                saw_moving_lock = True
            if saw_moving_lock and sl.moving_conf < 0.15 and sl.s_rel > 0.0:
                saw_stop_transition = True

        # 2. Build 386-D observation
        radar = corridor_radar(obstacledata, flat_path, geom)
        error_yaw = -ego_yaw
        error_dist = -ego_n  # right-positive lane offset (ego_n > 0 -> left -> negative error_dist)
        obs_386 = build_dynamic_observation(error_yaw, error_dist, ego_v, 0.0, radar, flat_path, dyn_42)

        # 3. Controller step
        res = controller.step(obs_386, mode=mode, include_probes=False, include_sw1=False, return_particles=True)
        solve_times_ms.append(float(res["solve_ms"]))

        # 4. Asymmetric anti-chatter smoothing (identical to ros2_rbflow_dynamic_node.py)
        raw_act = np.asarray(res["action"], dtype=np.float32)
        a_lat = float(prev_action[0]) + 0.42 * (float(raw_act[0]) - float(prev_action[0]))
        lon_alpha = 0.65 if float(raw_act[1]) < float(prev_action[1]) else 0.30
        a_lon = float(prev_action[1]) + lon_alpha * (float(raw_act[1]) - float(prev_action[1]))
        smooth_act = np.array([np.clip(a_lat, -1.0, 1.0), np.clip(a_lon, -1.0, 1.0)], dtype=np.float32)
        prev_action = smooth_act

        plan_xy, v_target, lat_target = decode_action_to_plan(flat_path, smooth_act, geom, is_obs=False)
        if ego_v < 0.18 and v_target < 0.30:
            v_target = 0.0
        v_cmd = float(np.clip(v_target, 0.0, max_speed))

        # 5. Pure-tracking kinematic Kaiyi bicycle response (faithful to decoupled IPOPT MPC!)
        # Pick lookahead point at ~3.2 m along decoded plan_xy in RFU
        seg = np.linalg.norm(np.diff(plan_xy, axis=0), axis=1)
        arc = np.concatenate(([0.0], np.cumsum(seg)))
        la_s = min(float(arc[-1]), max(2.4, 1.6 + 0.85 * ego_v))
        la_r = float(np.interp(la_s, arc, plan_xy[:, 0]))
        la_f = float(np.interp(la_s, arc, plan_xy[:, 1]))
        # Angle to lookahead point in vehicle frame (positive = left/CCW, since right is +r)
        alpha = math.atan2(-la_r, max(0.3, la_f))
        L_la = max(1.0, math.hypot(la_r, la_f))
        delta = math.atan2(2.0 * geom.wheelbase_m * math.sin(alpha), L_la)
        delta = float(np.clip(delta, -math.radians(22.0), math.radians(22.0)))
        steer_deg = math.degrees(delta) * 16.0  # steering_ratio=16.0

        # Longitudinal speed tracking
        if v_cmd >= ego_v:
            ego_v = min(v_cmd, ego_v + 0.65 * dt)
        else:
            ego_v = max(v_cmd, ego_v - 2.60 * dt)

        # Advance bicycle pose
        ego_e += ego_v * math.cos(ego_yaw) * dt
        ego_n += ego_v * math.sin(ego_yaw) * dt
        ego_yaw += (ego_v / geom.wheelbase_m) * math.tan(delta) * dt

        # 6. Physical ground-truth two-circle safety check against TRUE actor positions!
        # Real Kaiyi half-width = 0.85 m, rear & front (+1.35 m) circles
        front_e = ego_e + 1.35 * math.cos(ego_yaw)
        front_n = ego_n + 1.35 * math.sin(ego_yaw)
        frame_min_clr = 50.0
        for ac in actors:
            d_r = math.hypot(ego_e - ac["e"], ego_n - ac["n"]) - ac["r"] - 0.85
            d_f = math.hypot(front_e - ac["e"], front_n - ac["n"]) - ac["r"] - 0.85
            clr = min(d_r, d_f)
            frame_min_clr = min(frame_min_clr, clr)
            if clr < min_phys_clearance:
                min_phys_clearance = clr
            if clr < 0.0 and not collided:
                collided = True
                collision_detail = (
                    f"t={t:.1f}s ego=({ego_e:.2f},{ego_n:.2f}) actor={ac.get('name','obj')}"
                    f"@({ac['e']:.2f},{ac['n']:.2f}) clr={clr:.2f}m"
                )

        if ego_n > 3.80 or ego_n < -1.10:
            offroad = True
        if ego_n > peak_left_m:
            peak_left_m = ego_n
        if ego_n > 0.65:
            bypass_speeds.append(ego_v)
            if ego_v < 0.25:
                n_stops_in_bypass += 1

        if save_jsonl_path is not None:
            frames_out.append({
                "timestamp": 1764000000.0 + t,
                "seq": step + 1,
                "mode": mode,
                "live": True,
                "scenario": scenario_name,
                "pose": {"x": round(ego_e, 4), "y": round(ego_n, 4), "yaw_deg": round(math.degrees(ego_yaw), 3)},
                "v_ego": round(ego_v, 3),
                "actual_steering_deg": round(steer_deg, 2),
                "command_steering_deg": round(steer_deg, 2),
                "d_min_m": round(max(0.0, frame_min_clr + 0.85), 3),
                "phys_clearance_m": round(frame_min_clr, 3),
                "actors": [
                    {"name": a.get("name", "obj"), "e": round(a["e"], 3), "n": round(a["n"], 3), "r": a["r"]}
                    for a in actors
                ],
                "tracked_obstacles": [
                    {
                        "id": sl.track_id, "s_rel": round(sl.s_rel, 3), "d_rel": round(sl.d_rel, 3),
                        "v_s": round(sl.v_s, 3), "v_d": round(sl.v_d, 3),
                        "radius": round(sl.radius, 3), "moving_conf": round(sl.moving_conf, 3),
                    }
                    for sl in tracked_slots
                ],
                "obs_386": [round(float(v), 5) for v in obs_386.tolist()],
                "old_mean_action": [round(float(v), 4) for v in res["old_mean_action"].tolist()],
                "raw_action": [round(float(v), 4) for v in raw_act.tolist()],
                "exec_action": [round(float(v), 4) for v in smooth_act.tolist()],
                "lateral_target_m": round(float(lat_target), 3),
                "target_speed_mps": round(v_cmd, 3),
                "risk_old_U40": round(float(res["risk_old_U40"]), 4),
                "risk_updated_U40": round(float(res["risk_updated_U40"]), 4),
                "risk_curve_selected_40": res["risk_curve_selected_40"],
                "candidates_64": [[round(float(a), 4), round(float(b), 4)] for a, b in res["old_particles"].tolist()],
                "candidates_risk_U40": [round(float(v), 4) for v in res["candidates_risk"].tolist()],
                "candidates_q": [round(float(v), 4) for v in res["candidates_q"].tolist()],
                "p_star_64": [round(float(v), 6) for v in res["p_star"].tolist()],
                "old_flow_particles": [[round(float(a), 4), round(float(b), 4)] for a, b in res["old_particles"].tolist()],
                "updated_flow_particles": [[round(float(a), 4), round(float(b), 4)] for a, b in res["updated_particles"].tolist()],
                "mmd_before": round(float(res["mmd_before"]), 5),
                "mmd_after": round(float(res["mmd_after"]), 5),
                "solve_ms": round(float(res["solve_ms"]), 2),
            })

        if ego_e >= goal_e:
            break

    if save_jsonl_path is not None:
        save_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with save_jsonl_path.open("w") as fh:
            for rec in frames_out:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    return {
        "scenario": scenario_name,
        "mode": mode,
        "collided": collided,
        "offroad": offroad,
        "reached_goal": ego_e >= goal_e,
        "final_e_m": round(ego_e, 2),
        "final_n_m": round(ego_n, 2),
        "duration_s": round((step + 1) * dt, 1),
        "min_phys_clearance_m": round(min_phys_clearance, 3),
        "peak_left_m": round(peak_left_m, 3),
        "min_bypass_speed_mps": round(min(bypass_speeds), 3) if bypass_speeds else None,
        "n_stops_in_bypass": n_stops_in_bypass,
        "saw_moving_lock": saw_moving_lock,
        "saw_stop_transition": saw_stop_transition,
        "median_solve_ms_cpu": round(float(np.median(solve_times_ms)), 2),
        "collision_detail": collision_detail,
    }


def build_scenarios() -> List[Tuple[str, Callable[[float, float], List[Dict[str, float]]], float]]:
    """All 7 real-world scenarios requested for 2026-11-25 Kaiyi deployment."""

    # 1. Static obstacle (mirrors 2026-11-24 `22:59:08` & `23:07:37`!)
    def sc_static(t: float, ego_e: float):
        return [{"name": "static_cone_box", "e": 18.5, "n": 0.0, "r": 0.50}]

    # 2. Slow pedestrian full crossing R->L (0.65 m/s)
    def sc_ped_slow(t: float, ego_e: float):
        # Starts at right sidewalk (N=-2.8 m -> d=+2.8 m) at t=1.2 s, walks North (+N = left!) at 0.65 m/s
        dt_w = max(0.0, t - 1.2)
        n_pos = -2.8 + 0.65 * dt_w
        return [{"name": "ped_slow_0.65", "e": 14.5, "n": n_pos, "r": 0.40}]

    # 3. Normal pedestrian full crossing R->L (1.25 m/s)
    def sc_ped_normal(t: float, ego_e: float):
        # Enters from right roadside (N=-3.6 m) at t=3.2 s, hits lane center right around t=6.1 s!
        dt_w = max(0.0, t - 3.2)
        n_pos = -3.6 + 1.25 * dt_w
        return [{"name": "ped_norm_1.25", "e": 14.5, "n": n_pos, "r": 0.42}]

    # 4. Cyclist medium-speed crossing R->L (2.3 m/s)
    def sc_cyclist_med(t: float, ego_e: float):
        # Enters at t=4.2 s from N=-4.2 m at 2.3 m/s -> hits lane center at t=6.0 s!
        dt_w = max(0.0, t - 4.2)
        n_pos = -4.2 + 2.30 * dt_w
        return [{"name": "cyclist_2.3_R2L", "e": 15.0, "n": n_pos, "r": 0.60}]

    # 5. Fast cyclist crossing L->R (3.6 m/s)
    def sc_cyclist_fast_l2r(t: float, ego_e: float):
        # Enters from far left (N=+5.2 m) at t=4.8 s moving right (-N) at 3.6 m/s -> hits lane at t=6.2 s!
        dt_w = max(0.0, t - 4.8)
        n_pos = 5.2 - 3.60 * dt_w
        return [{"name": "cyclist_3.6_L2R", "e": 15.5, "n": n_pos, "r": 0.60}]

    # 6. Halfway-stop hesitant pedestrian ("人慢慢吞吞走到路的一半停住了"!)
    def sc_halfway_stop(t: float, ego_e: float):
        # Walks slowly from N=-2.4 m at 0.65 m/s starting t=0.5 s, STOPS DEAD at N=+0.05 m (t=4.27 s)!
        dt_w = max(0.0, t - 0.5)
        n_pos = min(0.05, -2.4 + 0.65 * dt_w)
        return [{"name": "ped_halfway_stop", "e": 15.0, "n": n_pos, "r": 0.42}]

    # 7. Compound: static roadside bicycle + emerging crossing pedestrian right after!
    ped_trig_t = {"t0": None}

    def sc_compound(t: float, ego_e: float):
        if ped_trig_t["t0"] is None and ego_e >= 8.5:
            ped_trig_t["t0"] = t
        dt_p = 0.0 if ped_trig_t["t0"] is None else max(0.0, t - ped_trig_t["t0"])
        n_ped = -3.4 + 1.15 * dt_p
        return [
            {"name": "static_bike", "e": 13.0, "n": -0.15, "r": 0.50},
            {"name": "emerging_ped_1.15", "e": 23.0, "n": n_ped, "r": 0.42},
        ]

    return [
        ("1_static_obstacle", sc_static, 34.0),
        ("2_ped_slow_0.65_R2L", sc_ped_slow, 30.0),
        ("3_ped_norm_1.25_R2L", sc_ped_normal, 30.0),
        ("4_cyclist_2.3_R2L", sc_cyclist_med, 30.0),
        ("5_cyclist_3.6_L2R", sc_cyclist_fast_l2r, 30.0),
        ("6_halfway_stop_ped", sc_halfway_stop, 32.0),
        ("7_compound_static_plus_ped", sc_compound, 38.0),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 1125 unified static+dynamic RBFlow across all 7 scenarios")
    parser.add_argument("--risk-ckpt", default=str(DEFAULT_DIR / "checkpoints/real_dynamic_risk_head.pt"))
    parser.add_argument("--flow-ckpt", default=str(DEFAULT_DIR / "checkpoints/old_flow.pt"))
    parser.add_argument("--beta", type=float, default=18.0)
    parser.add_argument("--max-speed", type=float, default=2.2)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(4)

    risk_model, risk_meta = load_risk_checkpoint(args.risk_ckpt, device="cpu")
    old_flow, geom, flow_meta = load_flow_checkpoint(args.flow_ckpt, device="cpu")
    ctrl = OnlineDynamicRBFlowController(
        old_flow, risk_model, geom, device="cpu", beta=args.beta, use_cuda_graph=False
    )

    sim_log_dir = DEFAULT_DIR / "checkpoints" / "sim_verification_logs"
    sim_log_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    all_passed = True

    print("================================================================================================")
    print("  2026-11-25 CLOSED-LOOP VERIFICATION (Tracker + 386-D Risk + Endpoint-MMD + Roadside Clutter)  ")
    print("================================================================================================")
    print(f"{'Scenario':28s} | {'OldFlow':14s} | {'RBFlow':10s} | {'MinClr':7s} | {'PeakL':6s} | {'Goal':5s} | {'Notes'}")
    print("-" * 105)

    for idx, (name, fn, goal_e) in enumerate(build_scenarios()):
        # Reset closure state if any by rebuilding scenarios cleanly
        res_old = run_closed_loop_episode(
            ctrl, geom, scenario_name=name, mode="old_flow", actor_fn=fn,
            goal_e=goal_e, max_speed=args.max_speed, seed=100 + idx,
            save_jsonl_path=sim_log_dir / f"{name}_old_flow.jsonl",
        )
        # Re-instantiate scenario closure so compound trigger resets cleanly!
        fn_fresh = build_scenarios()[idx][1]
        res_rb = run_closed_loop_episode(
            ctrl, geom, scenario_name=name, mode="rbflow", actor_fn=fn_fresh,
            goal_e=goal_e, max_speed=args.max_speed, seed=100 + idx,
            save_jsonl_path=sim_log_dir / f"{name}_rbflow.jsonl",
        )

        # Scenario-specific acceptance criteria
        notes = []
        passed = (not res_rb["collided"]) and (not res_rb["offroad"]) and bool(res_rb["reached_goal"])
        if name == "1_static_obstacle":
            if res_rb["n_stops_in_bypass"] > 0 or (res_rb["min_bypass_speed_mps"] or 0.0) < 0.70:
                passed = False
                notes.append(f"PULSED(stops={res_rb['n_stops_in_bypass']},minV={res_rb['min_bypass_speed_mps']})")
            else:
                notes.append(f"smooth(minV={res_rb['min_bypass_speed_mps']:.2f},endN={res_rb['final_n_m']:+.2f})")
        elif name == "6_halfway_stop_ped":
            if res_rb["peak_left_m"] < 1.30:
                passed = False
                notes.append(f"NO_BYPASS(peakL={res_rb['peak_left_m']})")
            else:
                notes.append(f"yield->bypass(peakL={res_rb['peak_left_m']:.2f},endN={res_rb['final_n_m']:+.2f})")
        else:
            notes.append(f"dur={res_rb['duration_s']}s,endN={res_rb['final_n_m']:+.2f}")

        if not res_old["collided"]:
            notes.append("WARN:old_no_col")

        if not passed:
            all_passed = False

        old_tag = "COLLIDED" if res_old["collided"] else f"safe({res_old['min_phys_clearance_m']:.2f})"
        rb_tag = "PASS" if passed else ("COLLIDED" if res_rb["collided"] else "FAIL")
        print(
            f"{name:28s} | {old_tag:14s} | {rb_tag:10s} | {res_rb['min_phys_clearance_m']:+6.2f}m | "
            f"{res_rb['peak_left_m']:5.2f}m | {str(res_rb['reached_goal']):5s} | {', '.join(notes)}"
        )
        results.append({"scenario": name, "passed": passed, "old_flow": res_old, "rbflow": res_rb})

    print("-" * 105)
    report = {
        "all_passed": all_passed,
        "risk_heldout_metrics": risk_meta.get("heldout_metrics", {}),
        "flow_candidate_stats": flow_meta.get("flow_candidate_stats", {}),
        "scenarios": results,
    }
    rep_path = DEFAULT_DIR / "checkpoints" / "verification_report_1125.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved report -> {rep_path}")
    print("VERIFICATION_1125:", "ALL_7_SCENARIOS_PASSED!" if all_passed else "SOME_SCENARIOS_NEED_TUNING")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
