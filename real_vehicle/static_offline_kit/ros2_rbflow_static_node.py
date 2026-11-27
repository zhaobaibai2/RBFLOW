#!/usr/bin/env python3
"""Real-vehicle ROS2 node for Static Obstacle Avoidance: Old Flow vs RBFlow (Risk + Online Endpoint-MMD).

Strictly aligned with the 1115 Kaiyi `/home/nvidia/AutoDrive` stack:
  - Subscribes:
      * `surrounding_info_data` (SurroundingInfoInterface)
      * `fusion_data`           (FusionInterface)
      * `mpc_debug_data`        (MPCDebugInterface, for commanded steering/pedals logging)
  - Publishes:
      * `/rbflow_static_shadow/trajectory` by default (`--shadow`, NEVER moves car)
      * `/rl_trajectory_data` ONLY when `--live` is explicitly passed (consumed by
        `mpc_node.py` launched with `MPC_CONFIG_PATH=.../mpc_rbflow_pure_track.yaml`)
  - Logs EVERY frame into `frames.jsonl` with all fields required for paper Fig. 9 & Table VIII:
      (1) timestamp, local ENU pose (x, y, yaw), v_ego, actual & commanded steering, d_min_m
      (2) full 344-dim raw observation vector `obs_344`
      (3) 4 canonical probe actions' complete 40-step risk curves `probe_risk_curves_40`
      (4) 64 candidates' coords, U_40 risks, Q values, soft target P*_{x,64},
          Old Flow vs Updated Flow 64-particle clouds, and real-time SW1 / MMD^2.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from models import (
    OnlineRBFlowController,
    build_observation,
    corridor_radar,
    decode_action_to_plan,
    load_flow_checkpoint,
    load_risk_checkpoint,
)

DEFAULT_DIR = Path(__file__).resolve().parent
WGS84_A = 6378137.0
WGS84_B = 6356752.3142


def local_enu(lon: float, lat: float, lon0: float, lat0: float):
    east = WGS84_A * math.cos(math.radians(lat)) * math.radians(lon - lon0)
    north = WGS84_B * math.radians(lat - lat0)
    return float(east), float(north)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-vehicle Static Obstacle RBFlow ROS2 Node")
    parser.add_argument("--mode", choices=["old_flow", "rbflow"], default="rbflow",
                        help="old_flow: beta=0 baseline; rbflow: Risk + Online Endpoint-MMD")
    parser.add_argument("--live", action="store_true",
                        help="Publish to /rl_trajectory_data (default is shadow-only /rbflow_static_shadow/trajectory)")
    parser.add_argument("--shadow", action="store_true", help="Force shadow mode (default)")
    parser.add_argument("--risk-ckpt", default=str(DEFAULT_DIR / "checkpoints/real_static_risk_head.pt"))
    parser.add_argument("--flow-ckpt", default=str(DEFAULT_DIR / "checkpoints/old_flow.pt"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--beta", type=float, default=15.0, help="Risk price beta")
    parser.add_argument("--eta", type=float, default=0.35, help="Gibbs temperature eta")
    parser.add_argument("--kappa", type=float, default=2.0, help="Epistemic uncertainty multiplier kappa")
    parser.add_argument("--mmd-steps", type=int, default=16, help="Online Endpoint-MMD iterations")
    parser.add_argument("--max-speed", type=float, default=2.5,
                        help="Safety speed cap (m/s) applied to published RLTrajectoryInterface.target_speed")
    parser.add_argument("--action-smoothing", type=float, default=0.35,
                        help="EMA smoothing alpha in (0, 1] on executed 2D action")
    parser.add_argument("--fusion-stale-s", type=float, default=0.35)
    parser.add_argument("--log-dir", default=str(DEFAULT_DIR / "field_logs"))
    return parser.parse_args()


def main():
    args = parse_args()
    live_mode = bool(args.live) and not bool(args.shadow)
    if args.device == "cpu":
        torch.set_num_threads(4)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from car_interfaces.msg import (
        FusionInterface,
        MPCDebugInterface,
        RLTrajectoryInterface,
        SurroundingInfoInterface,
    )
    from std_msgs.msg import String

    risk_model, _ = load_risk_checkpoint(args.risk_ckpt, device=args.device)
    old_flow, geom, _ = load_flow_checkpoint(args.flow_ckpt, device=args.device)
    controller = OnlineRBFlowController(
        old_flow,
        risk_model,
        geom,
        num_candidates=64,
        beta=args.beta,
        eta=args.eta,
        kappa=args.kappa,
        mmd_steps=args.mmd_steps,
        device=args.device,
    )

    stamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.log_dir) / f"{stamp_tag}_{args.mode}_{'live' if live_mode else 'shadow'}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    class RBFlowStaticNode(Node):
        def __init__(self):
            super().__init__("rbflow_static_node")
            self.latest_fusion = None
            self.latest_fusion_mono = None
            self.latest_mpc_debug = None
            self.enu_origin = None
            self.prev_action = np.array([0.0, 0.25], dtype=np.float32)
            self.seq = 0
            self.last_tick = 0.0

            out_topic = "/rl_trajectory_data" if live_mode else "/rbflow_static_shadow/trajectory"
            self.traj_pub = self.create_publisher(RLTrajectoryInterface, out_topic, 1)
            self.diag_pub = self.create_publisher(String, "/rbflow_static/diagnostics", 1)

            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(FusionInterface, "fusion_data", self.on_fusion, qos)
            self.create_subscription(SurroundingInfoInterface, "surrounding_info_data", self.on_surrounding, 1)
            self.create_subscription(MPCDebugInterface, "mpc_debug_data", self.on_mpc_debug, 1)

            self.csv_file = (run_dir / "telemetry.csv").open("w", newline="")
            self.csv_writer = csv.DictWriter(
                self.csv_file,
                fieldnames=[
                    "timestamp", "seq", "mode", "live",
                    "x", "y", "yaw_deg", "v_ego", "actual_steering_deg", "command_steering_deg",
                    "d_min_m", "old_a_lat", "old_a_lon", "exec_a_lat", "exec_a_lon",
                    "lateral_target_m", "target_speed_mps",
                    "risk_old_U40", "risk_updated_U40",
                    "probe_straight_U40", "probe_right_U40", "probe_left_U40", "probe_brake_U40",
                    "mmd_before", "mmd_after", "sw1_before", "sw1_after",
                    "solve_ms", "fallback_active",
                ],
            )
            self.csv_writer.writeheader()
            self.jsonl_file = (run_dir / "frames.jsonl").open("w")

            self.get_logger().warn(
                f"RBFlowStaticNode started | mode={args.mode} | live={live_mode} | "
                f"topic={out_topic} | max_speed={args.max_speed:.2f} m/s | beta={args.beta} | logs={run_dir}"
            )

        def on_fusion(self, msg: FusionInterface):
            lon, lat = float(msg.longitude), float(msg.latitude)
            if self.enu_origin is None and abs(lon) > 1.0 and abs(lat) > 1.0:
                self.enu_origin = (lon, lat)
            if self.enu_origin is not None and abs(lon) > 1.0 and abs(lat) > 1.0:
                x_m, y_m = local_enu(lon, lat, *self.enu_origin)
            else:
                x_m, y_m = 0.0, 0.0
            self.latest_fusion = {
                "timestamp": float(msg.timestamp),
                "longitude": lon,
                "latitude": lat,
                "x": x_m,
                "y": y_m,
                "yaw_deg": float(msg.yaw),
                "speed": max(0.0, float(msg.carspeed)),
                "steerangle": float(msg.steerangle),
                "throttle_percentage": float(msg.throttle_percentage),
                "braking_percentage": float(msg.braking_percentage),
                "obstacledata": list(msg.obstacledata),
                "car_run_mode": int(msg.car_run_mode),
                "stop_button": bool(msg.stop_button),
            }
            self.latest_fusion_mono = time.monotonic()

        def on_mpc_debug(self, msg: MPCDebugInterface):
            self.latest_mpc_debug = {
                "command_steering_deg": float(msg.commanded_steering),
                "throttle_percentage": int(msg.throttle_percentage),
                "braking_percentage": int(msg.braking_percentage),
                "solution_safe": bool(msg.solution_safe),
            }

        def on_surrounding(self, msg: SurroundingInfoInterface):
            now = time.monotonic()
            if now - self.last_tick < 0.08:
                return
            self.last_tick = now
            self.seq += 1

            fusion_fresh = (
                self.latest_fusion is not None
                and self.latest_fusion_mono is not None
                and (now - self.latest_fusion_mono) <= args.fusion_stale_s
            )
            out_msg = RLTrajectoryInterface()
            wall_ts = float(time.time())
            out_msg.timestamp = wall_ts
            out_msg.sequence = int(self.seq)
            out_msg.policy_loaded = True

            if not fusion_fresh:
                out_msg.fallback_active = True
                out_msg.target_speed = 0.0
                out_msg.path_rfu = [float(v) for v in msg.path_rfu]
                self.traj_pub.publish(out_msg)
                return

            t0 = time.perf_counter()
            fus = self.latest_fusion
            radar = corridor_radar(fus["obstacledata"], msg.path_rfu, geom)
            speed_mps = max(0.0, float(msg.carspeed))
            obs_344 = build_observation(
                msg.error_yaw, msg.error_distance, speed_mps, msg.turn_signals, radar, msg.path_rfu
            )
            res = controller.step(obs_344, mode=args.mode, include_probes=True)

            raw_act = np.asarray(res["action"], dtype=np.float32)
            alpha = float(np.clip(args.action_smoothing, 0.05, 1.0))
            smooth_act = self.prev_action + alpha * (raw_act - self.prev_action)
            self.prev_action = smooth_act.astype(np.float32)

            plan_xy, v_target, lat_target = decode_action_to_plan(msg.path_rfu, smooth_act, geom, is_obs=False)
            v_capped = float(np.clip(v_target, 0.0, args.max_speed))

            out_msg.fallback_active = False
            out_msg.target_speed = v_capped
            out_msg.lateral_action = float(smooth_act[0])
            out_msg.longitudinal_action = float(smooth_act[1])
            out_msg.lateral_target = float(lat_target)
            out_msg.path_rfu = plan_xy.reshape(-1).astype(np.float32).tolist()
            out_msg.process_time = float(time.perf_counter() - t0)
            self.traj_pub.publish(out_msg)

            d_min_m = float(np.min(radar) * 50.0)
            cmd_steer = (
                float(self.latest_mpc_debug["command_steering_deg"])
                if self.latest_mpc_debug is not None else float("nan")
            )
            probes = res["probe_risk_curves_40"]

            csv_row = {
                "timestamp": round(wall_ts, 4),
                "seq": self.seq,
                "mode": args.mode,
                "live": int(live_mode),
                "x": round(fus["x"], 4),
                "y": round(fus["y"], 4),
                "yaw_deg": round(fus["yaw_deg"], 3),
                "v_ego": round(speed_mps, 3),
                "actual_steering_deg": round(fus["steerangle"], 2),
                "command_steering_deg": round(cmd_steer, 2) if math.isfinite(cmd_steer) else "",
                "d_min_m": round(d_min_m, 3),
                "old_a_lat": round(float(res["old_mean_action"][0]), 4),
                "old_a_lon": round(float(res["old_mean_action"][1]), 4),
                "exec_a_lat": round(float(smooth_act[0]), 4),
                "exec_a_lon": round(float(smooth_act[1]), 4),
                "lateral_target_m": round(float(lat_target), 3),
                "target_speed_mps": round(v_capped, 3),
                "risk_old_U40": round(float(res["risk_old_mean"]), 4),
                "risk_updated_U40": round(float(res["risk_updated_mean"]), 4),
                "probe_straight_U40": probes["straight"][-1],
                "probe_right_U40": probes["right_curb"][-1],
                "probe_left_U40": probes["left_bypass"][-1],
                "probe_brake_U40": probes["brake"][-1],
                "mmd_before": round(float(res["mmd_before"]), 5),
                "mmd_after": round(float(res["mmd_after"]), 5),
                "sw1_before": round(float(res["sw1_before"]), 5),
                "sw1_after": round(float(res["sw1_after"]), 5),
                "solve_ms": round(float(res["solve_ms"]), 2),
                "fallback_active": 0,
            }
            self.csv_writer.writerow(csv_row)
            self.csv_file.flush()

            # Complete paper-ready JSONL frame (includes full obs_344 + 4 probe 40-step curves
            # + 64 candidates + P* + Old/Updated Flow particles + SW1/MMD!)
            frame_record = {
                "timestamp": wall_ts,
                "seq": self.seq,
                "mode": args.mode,
                "live": bool(live_mode),
                "pose": {
                    "x": fus["x"],
                    "y": fus["y"],
                    "yaw_deg": fus["yaw_deg"],
                    "longitude": fus["longitude"],
                    "latitude": fus["latitude"],
                },
                "v_ego": speed_mps,
                "actual_steering_deg": fus["steerangle"],
                "command_steering_deg": cmd_steer if math.isfinite(cmd_steer) else None,
                "actual_throttle": fus["throttle_percentage"],
                "actual_brake": fus["braking_percentage"],
                "car_run_mode": fus["car_run_mode"],
                "d_min_m": d_min_m,
                "obs_344": [round(float(v), 5) for v in obs_344.tolist()],
                "old_mean_action": [round(float(v), 4) for v in res["old_mean_action"].tolist()],
                "raw_action": [round(float(v), 4) for v in raw_act.tolist()],
                "exec_action": [round(float(v), 4) for v in smooth_act.tolist()],
                "lateral_target_m": float(lat_target),
                "target_speed_mps": v_capped,
                "risk_old_U40": float(res["risk_old_mean"]),
                "risk_updated_U40": float(res["risk_updated_mean"]),
                "risk_curve_selected_40": [round(float(v), 4) for v in res["risk_curve_selected"].tolist()],
                "probe_risk_curves_40": probes,
                "candidates_64": [[round(float(a), 4), round(float(b), 4)] for a, b in res["old_particles"].tolist()],
                "candidates_risk_U40": [round(float(v), 4) for v in res["candidates_risk"].tolist()],
                "candidates_q": [round(float(v), 4) for v in res["candidates_q"].tolist()],
                "p_star_64": [round(float(v), 6) for v in res["p_star"].tolist()],
                "old_flow_particles": [[round(float(a), 4), round(float(b), 4)] for a, b in res["old_particles"].tolist()],
                "updated_flow_particles": [[round(float(a), 4), round(float(b), 4)] for a, b in res["updated_particles"].tolist()],
                "mmd_before": float(res["mmd_before"]),
                "mmd_after": float(res["mmd_after"]),
                "sw1_before": float(res["sw1_before"]),
                "sw1_after": float(res["sw1_after"]),
                "solve_ms": float(res["solve_ms"]),
            }
            self.jsonl_file.write(json.dumps(frame_record) + "\n")
            self.jsonl_file.flush()

            # Lightweight live diagnostic summary on ROS topic
            self.diag_pub.publish(String(data=json.dumps(csv_row)))

        def close_files(self):
            self.csv_file.close()
            self.jsonl_file.close()

    rclpy.init()
    node = RBFlowStaticNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_files()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
