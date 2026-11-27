#!/usr/bin/env python3
"""Real-Vehicle ROS2 Node for Unified Static + Dynamic Pedestrian/Cyclist RBFlow (1125).

Key Upgrades over 2026-11-15/24 `ros2_rbflow_static_node.py`:
  1. World-ENU sliding-window OLS multi-object tracker (`tracker.py`, ~0.15 ms/frame)
     estimating pedestrian/cyclist longitudinal & lateral velocity `(v_s, v_d)` with
     0/600 false positives on real campus roadside trees and instant halfway-stop decay.
  2. Single end-to-end CUDA Graph (`models_dynamic.py`, `< 20 ms` target on Jetson Orin)
     pre-warmed BEFORE ROS subscriptions spin up (zero first-frame stall!).
  3. Non-blocking background `AsyncLogWriter` thread (`queue.Queue`) so disk JSON/CSV
     flushes NEVER block the 10 Hz control callback, while still recording FULL `obs_386`,
     tracked obstacles, 64 candidates, P*, particles, and risk curves for offline paper
     plots & Table VIII evaluation.
  4. Asymmetric anti-chatter smoothing (fast brake `alpha=0.65`, smooth release `alpha=0.30`,
     zero-creep stop hold) + ego-continuous spline trajectory decoding (eliminates 1124's
     mid-bypass stop-go pulsing at `d=3.5-4.5 m`).
  5. Built-in `--check-only` mode: verifies checkpoint SHA-256, checks CUDA Graph numerical
     parity (`max_err < 1e-4`), benchmarks 20-frame latency on Orin GPU, and exits cleanly.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from models_dynamic import (
    OBSERVATION_DIM,
    OnlineDynamicRBFlowController,
    build_dynamic_observation,
    corridor_radar,
    decode_action_to_plan,
    fixed_path,
    load_flow_checkpoint,
    load_risk_checkpoint,
)
from tracker import WorldMultiObjectTracker
from runtime_checks_1125 import health_errors, path_valid, timestamp_fresh

DEFAULT_DIR = Path(__file__).resolve().parent
WGS84_A = 6378137.0
WGS84_B = 6356752.3142


def local_enu(lon: float, lat: float, lon0: float, lat0: float):
    east = WGS84_A * math.cos(math.radians(lat)) * math.radians(lon - lon0)
    north = WGS84_B * math.radians(lat - lat0)
    return float(east), float(north)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AsyncLogWriter:
    """Non-blocking background writer keeping disk I/O 100% off the 10 Hz control loop."""

    def __init__(self, run_dir: Path, csv_fields: List[str], flush_every: int = 10) -> None:
        self.csv_file = (run_dir / "telemetry.csv").open("w", newline="")
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=csv_fields)
        self.csv_writer.writeheader()
        self.csv_file.flush()
        self.jsonl_file = (run_dir / "frames.jsonl").open("w")
        self.flush_every = max(1, int(flush_every))
        self.q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=256)
        self.dropped = 0
        self.errors = 0
        self.last_error = None
        self._count = 0
        self._thread = threading.Thread(target=self._worker, name="rbflow_async_logger", daemon=True)
        self._thread.start()

    def enqueue(self, csv_row: Dict[str, Any], frame_record: Dict[str, Any]) -> None:
        try:
            self.q.put_nowait((csv_row, frame_record))
        except queue.Full:
            self.dropped += 1

    def _worker(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            csv_row, frame_record = item
            try:
                self.csv_writer.writerow(csv_row)
                self.jsonl_file.write(json.dumps(frame_record, separators=(",", ":"), default=_json_default) + "\n")
                self._count += 1
                if self._count % self.flush_every == 0:
                    self.csv_file.flush()
                    self.jsonl_file.flush()
            except Exception as exc:
                self.errors += 1
                self.last_error = repr(exc)
                if self.errors == 1:
                    print(f"[LOG ERROR] {exc}", file=sys.stderr, flush=True)
            finally:
                self.q.task_done()
        try:
            self.csv_file.flush()
            self.jsonl_file.flush()
            self.csv_file.close()
            self.jsonl_file.close()
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.q.put(None, timeout=2.0)
        except queue.Full:
            print("[LOG WARN] Log queue did not drain during shutdown", file=sys.stderr)
            return
        self._thread.join(timeout=3.0)
        Path(self.csv_file.name).parent.joinpath("logger_status.json").write_text(
            json.dumps({"written": self._count, "dropped": self.dropped, "errors": self.errors,
                        "last_error": self.last_error, "drained": not self._thread.is_alive()}, indent=2))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def parse_args():
    parser = argparse.ArgumentParser(description="1125 Unified Static+Dynamic RBFlow ROS2 Node")
    parser.add_argument("--mode", choices=["old_flow", "rbflow"], default="rbflow",
                        help="old_flow: beta=0 baseline; rbflow: Spatiotemporal Risk + Online Endpoint-MMD")
    parser.add_argument("--live", action="store_true",
                        help="Publish to /rl_trajectory_data (default is shadow-only /rbflow_dynamic_shadow/trajectory)")
    parser.add_argument("--shadow", action="store_true", help="Force shadow mode (default)")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify SHA-256, test CUDA Graph parity, benchmark 20 frames, and exit without ROS")
    parser.add_argument("--risk-ckpt", default=str(DEFAULT_DIR / "checkpoints/real_dynamic_risk_head.pt"))
    parser.add_argument("--flow-ckpt", default=str(DEFAULT_DIR / "checkpoints/old_flow.pt"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable single CUDA Graph acceleration")
    parser.add_argument("--beta", type=float, default=18.0, help="Risk price beta")
    parser.add_argument("--eta", type=float, default=0.35, help="Gibbs temperature eta")
    parser.add_argument("--kappa", type=float, default=2.0, help="Epistemic uncertainty multiplier kappa")
    parser.add_argument("--mmd-steps", type=int, default=16, help="Online Endpoint-MMD iterations")
    parser.add_argument("--max-speed", type=float, default=2.2,
                        help="Safety speed cap (m/s) applied to published RLTrajectoryInterface.target_speed")
    parser.add_argument("--lat-alpha", type=float, default=0.42, help="Lateral EMA smoothing alpha")
    parser.add_argument("--brake-alpha", type=float, default=0.65, help="Fast braking EMA smoothing alpha")
    parser.add_argument("--accel-alpha", type=float, default=0.30, help="Smooth acceleration EMA alpha")
    parser.add_argument("--fusion-stale-s", type=float, default=0.35)
    parser.add_argument("--online-probes", action="store_true",
                        help="Also evaluate 5 canonical probe curves online (recommended only for --shadow)")
    parser.add_argument("--probe-every", type=int, default=5, help="Diagnostic probe interval in control frames")
    parser.add_argument("--max-cycle-ms", type=float, default=100.0, help="Discard plans exceeding this computation budget")
    parser.add_argument("--shadow-sim-speed", type=float, default=None,
                        help="SHADOW-ONLY: override ego speed (m/s, e.g. 2.0) while parked so walking at 8-12 m tests real driving horizon (blocked in --live)")
    parser.add_argument("--log-dir", default=str(DEFAULT_DIR / "1125-result"))
    return parser.parse_args()


def benchmark_errors(parity, times, budget_ms=100.0):
    errors = []
    if parity.get("cuda_graph_enabled"):
        for name in ("action_max_err", "particle_max_err", "risk_max_err", "mmd_max_err"):
            value = parity.get(name, float("nan"))
            if not math.isfinite(value) or value > 1e-4:
                errors.append(f"{name}={value} exceeds 1e-4")
    values = np.asarray(times, dtype=np.float64)
    if not len(values) or not np.all(np.isfinite(values)):
        return errors + ["invalid latency samples"]
    if np.median(values) >= min(60.0, budget_ms) or np.percentile(values, 95) >= budget_ms or max(values) >= budget_ms:
        errors.append(f"latency exceeds budget (median < {min(60.0, budget_ms):g} ms; p95/max < {budget_ms:g} ms)")
    return errors


def verify_and_benchmark(args) -> None:
    """Offline model/parity/timing check. Always persist the outcome, including failures."""
    run_dir = Path(os.environ["RBFLOW_RUN_DIR"]) if os.environ.get("RBFLOW_RUN_DIR") else (
        Path(args.log_dir) / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_check"))
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "requested_device": args.device, "args": vars(args)}
    try:
        for filename in (args.risk_ckpt, args.flow_ckpt):
            fp = Path(filename).resolve()
            manifest = json.loads((fp.parent / "SHA256SUMS.json").read_text())
            expected = manifest.get(fp.name)
            if not expected or sha256_file(fp) != expected:
                raise RuntimeError(f"Missing manifest entry or SHA-256 mismatch: {fp}")
            print(f"[ OK ] SHA-256 verified: {fp.name}")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.set_num_threads(2 if args.device == "cuda" else 4)
        start = time.perf_counter()
        risk, meta = load_risk_checkpoint(args.risk_ckpt, device=args.device)
        flow, geom, _ = load_flow_checkpoint(args.flow_ckpt, device=args.device)
        ctrl = OnlineDynamicRBFlowController(flow, risk, geom, device=args.device,
            beta=args.beta, eta=args.eta, kappa=args.kappa, mmd_steps=args.mmd_steps,
            use_cuda_graph=not args.no_cuda_graph)
        report.update(device=str(ctrl.device), cuda_graph=ctrl.cuda_graph is not None,
                      capture_error=ctrl.cuda_graph_error, init_ms=(time.perf_counter()-start)*1000)
        print(f"[ OK ] Models on {ctrl.device} | cuda_graph={'ON' if ctrl.cuda_graph else 'OFF'} | torch_threads={torch.get_num_threads()}")
        if ctrl.cuda_graph_error:
            print(f"[WARN] CUDA Graph fallback: {ctrl.cuda_graph_error}")
        obs = np.zeros(OBSERVATION_DIM, dtype=np.float32)
        obs[2] = 2.0 / 15.0
        obs[4:244] = 1.0
        grid = np.linspace(0.0, 24.0, 50, dtype=np.float32)
        obs[244:344] = np.column_stack((np.zeros_like(grid), grid)).reshape(-1) / 30.0
        obs[344:351] = [1.0, 7.0/25.0, 2.0/5.0, 0.0, -1.2/3.0, 0.45/2.0, 0.95]
        parity = ctrl.verify_cuda_graph_parity(obs)
        report["parity"] = parity
        print(f"[{' OK ' if ctrl.cuda_graph else 'SKIP'}] CUDA Graph parity: {parity}")
        for _ in range(5):
            ctrl.step(obs, return_head_params=False)
        times = []
        for _ in range(20):
            start = time.perf_counter()
            result = ctrl.step(obs, return_head_params=False)
            times.append((time.perf_counter()-start)*1000)
        report["latency_ms"] = {"median": float(np.median(times)), "p95": float(np.percentile(times,95)),
                                "max": float(max(times)), "samples": times}
        report["action"] = result["action"].tolist()
        print(f"[TIMING] 20-frame RBFlow latency on {ctrl.device}: median={np.median(times):.2f} ms, p95={np.percentile(times,95):.2f} ms, max={max(times):.2f} ms")
        errors = benchmark_errors(parity, times, args.max_cycle_ms)
        if not np.all(np.isfinite(result["action"])):
            errors.append("non-finite action")
        if errors:
            raise RuntimeError("; ".join(errors))
        report["passed"] = True
        print("[CHECK-ONLY] PASSED!")
    except Exception as exc:
        report["error"] = repr(exc)
        print(f"[CHECK-ONLY] FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        (run_dir / "benchmark.json").write_text(json.dumps(report, indent=2))
        print(f"[RESULTS] {run_dir}", flush=True)


def main():
    args = parse_args()
    if args.check_only:
        verify_and_benchmark(args)
        return

    live_mode = bool(args.live) and not bool(args.shadow)
    if live_mode and args.shadow_sim_speed is not None:
        raise SystemExit("[ERROR] --shadow-sim-speed is STRICTLY forbidden in --live mode!")
    req_dev = args.device
    if req_dev == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; falling back to CPU!", file=sys.stderr)
        req_dev = "cpu"
    # Orin SoC tuning (2026-11-24 lesson): cap PyTorch CPU threads on CUDA so IPOPT MPC & LiDAR stay smooth!
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_num_threads(2 if req_dev == "cuda" else 4)

    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from car_interfaces.msg import (
        FusionInterface,
        MPCDebugInterface,
        RLTrajectoryInterface,
        SurroundingInfoInterface,
    )
    from std_msgs.msg import String

    # Load and warm up models BEFORE subscribing to ROS topics (zero first-frame stall!)
    risk_model, _ = load_risk_checkpoint(args.risk_ckpt, device=req_dev)
    old_flow, geom, _ = load_flow_checkpoint(args.flow_ckpt, device=req_dev)
    controller = OnlineDynamicRBFlowController(
        old_flow,
        risk_model,
        geom,
        device=req_dev,
        n_candidates=64,
        beta=args.beta,
        eta=args.eta,
        kappa=args.kappa,
        mmd_steps=args.mmd_steps,
        use_cuda_graph=(not args.no_cuda_graph),
    )
    dummy_obs = np.zeros(OBSERVATION_DIM, dtype=np.float32)
    dummy_obs[4:244] = 1.0
    for _ in range(5):
        controller.step(dummy_obs, mode=args.mode, return_particles=False)

    stamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(os.environ["RBFLOW_RUN_DIR"]) if os.environ.get("RBFLOW_RUN_DIR") else (
        Path(args.log_dir) / f"{stamp_tag}_{args.mode}_{'live' if live_mode else 'shadow'}")
    run_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **vars(args),
        "live_effective": live_mode,
        "device_effective": str(controller.device),
        "cuda_graph_enabled": bool(controller.cuda_graph is not None),
        "obs_dim": OBSERVATION_DIM,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False))

    csv_fields = [
        "timestamp", "seq", "mode", "live",
        "x", "y", "yaw_deg", "v_ego", "actual_steering_deg", "command_steering_deg",
        "d_min_m", "n_tracks", "top_track_s", "top_track_d", "top_track_vd", "top_track_mconf",
        "old_a_lat", "old_a_lon", "raw_a_lat", "raw_a_lon", "exec_a_lat", "exec_a_lon",
        "lateral_target_m", "target_speed_mps",
        "risk_old_U40", "risk_updated_U40",
        "mmd_before", "mmd_after",
        "tracker_ms", "preprocess_ms", "solve_ms", "total_ms", "callback_ms", "fusion_age_ms", "fallback_active",
        "fallback_reason", "log_dropped",
    ]
    async_logger = AsyncLogWriter(run_dir, csv_fields, flush_every=10)

    class RBFlowDynamicNode(Node):
        def __init__(self):
            super().__init__("rbflow_dynamic_node_1125")
            self.latest_fusion: Optional[Dict[str, Any]] = None
            self.latest_fusion_mono: Optional[float] = None
            self.latest_mpc_debug: Optional[Dict[str, Any]] = None
            self.enu_origin: Optional[tuple] = None
            self.tracker = WorldMultiObjectTracker()
            self.prev_action = np.array([0.0, 0.08], dtype=np.float32)
            self.seq = 0
            self.last_tick = 0.0
            self.ori_health = None
            self.fusion_health = None
            self.cached_probes = None
            self.last_fallback_reason = None

            out_topic = "/rl_trajectory_data" if live_mode else "/rbflow_dynamic_shadow/trajectory"
            self.traj_pub = self.create_publisher(RLTrajectoryInterface, out_topic, 1)
            self.diag_pub = self.create_publisher(String, "/rbflow_1125/diagnostics", 1)

            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(FusionInterface, "fusion_data", self.on_fusion, qos)
            self.create_subscription(SurroundingInfoInterface, "surrounding_info_data", self.on_surrounding, 1)
            self.create_subscription(MPCDebugInterface, "mpc_debug_data", self.on_mpc_debug, 1)
            self.create_subscription(String, "/car_ori/source_health", self.on_ori_health, 1)
            self.create_subscription(String, "/fusion/source_health", self.on_fusion_health, 1)

            self.get_logger().warn(
                f"RBFlowDynamicNode(1125) READY | mode={args.mode} | live={live_mode} | "
                f"device={controller.device} (cuda_graph={controller.cuda_graph is not None}) | "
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

        def on_ori_health(self, msg):
            try:
                self.ori_health = json.loads(msg.data)
            except (ValueError, TypeError):
                self.ori_health = None

        def on_fusion_health(self, msg):
            try:
                self.fusion_health = json.loads(msg.data)
            except (ValueError, TypeError):
                self.fusion_health = None

        def publish_fallback(self, reason, started):
            out = RLTrajectoryInterface()
            out.timestamp = time.time()
            out.sequence = self.seq
            out.policy_loaded = True
            out.fallback_active = True
            out.target_speed = 0.0
            out.path_rfu = []
            out.process_time = time.perf_counter() - started
            self.traj_pub.publish(out)
            self.prev_action = np.array([0.0, -1.0], dtype=np.float32)
            self.tracker.reset()
            row = {"timestamp": out.timestamp, "seq": self.seq, "mode": args.mode,
                   "live": int(live_mode), "target_speed_mps": 0.0, "fallback_active": 1,
                   "fallback_reason": reason, "total_ms": out.process_time * 1000.0}
            async_logger.enqueue(row, dict(row))
            self.diag_pub.publish(String(data=json.dumps(row)))
            if reason != self.last_fallback_reason:
                self.get_logger().warn(f"Policy stop fallback: {reason}")
                self.last_fallback_reason = reason

        def on_surrounding(self, msg: SurroundingInfoInterface):
            t_total0 = time.perf_counter()
            now = time.monotonic()
            if now - self.last_tick < 0.08:
                return
            self.last_tick = now
            self.seq += 1

            fusion_age_s = (
                (now - self.latest_fusion_mono)
                if (self.latest_fusion is not None and self.latest_fusion_mono is not None)
                else 999.0
            )
            out_msg = RLTrajectoryInterface()
            wall_ts = float(time.time())
            out_msg.timestamp = wall_ts
            out_msg.sequence = int(self.seq)
            out_msg.policy_loaded = True

            reason = None
            if (fusion_age_s > args.fusion_stale_s or self.latest_fusion is None
                    or not timestamp_fresh(self.latest_fusion["timestamp"], wall_ts, args.fusion_stale_s)):
                reason = "fusion missing or stale"
            elif not timestamp_fresh(float(msg.timestamp), wall_ts, args.fusion_stale_s):
                reason = "surrounding timestamp stale"
            elif not path_valid(msg.path_rfu):
                reason = "reference path empty or invalid"
            elif not all(math.isfinite(float(v)) for v in
                         (msg.carspeed, msg.error_yaw, msg.error_distance,
                          self.latest_fusion["yaw_deg"], self.latest_fusion["longitude"], self.latest_fusion["latitude"])):
                reason = "non-finite vehicle input"
            elif self.latest_fusion["stop_button"]:
                reason = "stop button active"
            elif live_mode:
                errors = health_errors(self.ori_health, self.fusion_health, wall_ts, args.fusion_stale_s)
                if errors:
                    reason = "; ".join(errors)
            if reason:
                self.publish_fallback(reason, t_total0)
                return

            fus = self.latest_fusion
            real_speed_mps = max(0.0, float(msg.carspeed))
            if (not live_mode) and args.shadow_sim_speed is not None:
                speed_mps = max(0.0, float(args.shadow_sim_speed))
            else:
                speed_mps = real_speed_mps
            has_gps = abs(fus["longitude"]) > 1e-4 and abs(fus["latitude"]) > 1e-4
            path_xy = fixed_path(msg.path_rfu, 50)

            # 1. World-ENU sliding-window OLS multi-object tracker (~0.15 ms)
            t_tr0 = time.perf_counter()
            dyn_42, tracked_slots = self.tracker.update(
                ts=now,
                obstacledata=fus["obstacledata"],
                path_xy=path_xy,
                yaw_deg=fus["yaw_deg"],
                ego_speed=speed_mps if has_gps else real_speed_mps,
                lon=fus["longitude"],
                lat=fus["latitude"],
            )
            tracker_ms = (time.perf_counter() - t_tr0) * 1000.0

            # 2. Build unified 386-D observation (344-D exact base + 42-D dynamic slots)
            radar = corridor_radar(fus["obstacledata"], msg.path_rfu, geom)
            obs_386 = build_dynamic_observation(
                msg.error_yaw, msg.error_distance, speed_mps, msg.turn_signals, radar, msg.path_rfu, dyn_42
            )

            preprocess_ms = (time.perf_counter() - t_total0) * 1000.0

            # 3. Single CUDA Graph RBFlow step (probes disabled in --live to prevent >100 ms jitter!)
            res = controller.step(
                obs_386,
                mode=args.mode,
                include_probes=(not live_mode) and bool(args.online_probes) and (self.seq - 1) % max(1, args.probe_every) == 0,
                include_sw1=False,
                return_particles=True,
                return_head_params=False,
            )
            if res["probe_risk_curves_40"] is not None:
                self.cached_probes = res["probe_risk_curves_40"]

            # 4. Asymmetric anti-chatter smoothing (fast brake, smooth accel, clean stop hold)
            raw_act = np.asarray(res["action"], dtype=np.float32)
            if not np.all(np.isfinite(raw_act)):
                self.publish_fallback("non-finite policy action", t_total0)
                return
            a_lat = float(self.prev_action[0]) + float(args.lat_alpha) * (float(raw_act[0]) - float(self.prev_action[0]))
            lon_alpha = float(args.brake_alpha) if float(raw_act[1]) < float(self.prev_action[1]) else float(args.accel_alpha)
            a_lon = float(self.prev_action[1]) + lon_alpha * (float(raw_act[1]) - float(self.prev_action[1]))
            smooth_act = np.array([np.clip(a_lat, -1.0, 1.0), np.clip(a_lon, -1.0, 1.0)], dtype=np.float32)

            plan_xy, v_target, lat_target = decode_action_to_plan(msg.path_rfu, smooth_act, geom, is_obs=False)
            # Keep EMA lateral state synchronized with hard-clamped lateral target (prevents windup!)
            smooth_act[0] = float(np.clip(lat_target / max(1e-3, geom.lateral_limit_m), -1.0, 1.0))
            self.prev_action = smooth_act
            # Zero-creep stop hold when yielding at very low speed
            if speed_mps < 0.18 and v_target < 0.30:
                v_target = 0.0
            v_capped = float(np.clip(v_target, 0.0, args.max_speed))

            total_ms = (time.perf_counter() - t_total0) * 1000.0
            if (total_ms > args.max_cycle_ms
                    or not timestamp_fresh(fus["timestamp"], time.time(), args.fusion_stale_s)):
                self.publish_fallback("plan expired during computation", t_total0)
                return
            if not np.all(np.isfinite(plan_xy)):
                self.publish_fallback("non-finite planned path", t_total0)
                return
            self.last_fallback_reason = None
            out_msg.timestamp = time.time()
            out_msg.fallback_active = False
            out_msg.target_speed = v_capped
            out_msg.lateral_action = float(smooth_act[0])
            out_msg.longitudinal_action = float(smooth_act[1])
            out_msg.lateral_target = float(lat_target)
            out_msg.path_rfu = plan_xy.reshape(-1).astype(np.float32).tolist()
            out_msg.process_time = total_ms / 1000.0
            self.traj_pub.publish(out_msg)

            # 5. Enqueue complete paper-grade telemetry to background AsyncLogWriter thread!
            d_min_m = float(np.min(radar) * 50.0)
            if tracked_slots:
                d_min_m = min(d_min_m, min(max(0.0, math.hypot(sl.right_rfu, sl.fwd_rfu) - sl.radius) for sl in tracked_slots))
            cmd_steer = (
                float(self.latest_mpc_debug["command_steering_deg"])
                if self.latest_mpc_debug is not None else float("nan")
            )
            top_sl = tracked_slots[0] if tracked_slots else None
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
                "n_tracks": len(tracked_slots),
                "top_track_s": round(top_sl.s_rel, 2) if top_sl else "",
                "top_track_d": round(top_sl.d_rel, 2) if top_sl else "",
                "top_track_vd": round(top_sl.v_d, 2) if top_sl else "",
                "top_track_mconf": round(top_sl.moving_conf, 2) if top_sl else "",
                "old_a_lat": round(float(res["old_mean_action"][0]), 4),
                "old_a_lon": round(float(res["old_mean_action"][1]), 4),
                "raw_a_lat": round(float(raw_act[0]), 4),
                "raw_a_lon": round(float(raw_act[1]), 4),
                "exec_a_lat": round(float(smooth_act[0]), 4),
                "exec_a_lon": round(float(smooth_act[1]), 4),
                "lateral_target_m": round(float(lat_target), 3),
                "target_speed_mps": round(v_capped, 3),
                "risk_old_U40": round(float(res["risk_old_U40"]), 4),
                "risk_updated_U40": round(float(res["risk_updated_U40"]), 4),
                "mmd_before": round(float(res["mmd_before"]), 5),
                "mmd_after": round(float(res["mmd_after"]), 5),
                "preprocess_ms": round(preprocess_ms, 2),
                "tracker_ms": round(tracker_ms, 2),
                "solve_ms": round(float(res["solve_ms"]), 2),
                "total_ms": round(total_ms, 2),
                "fusion_age_ms": round(fusion_age_s * 1000.0, 1),
                "fallback_active": 0,
                "fallback_reason": "",
                "log_dropped": async_logger.dropped,
            }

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
                "tracked_obstacles": [
                    {
                        "id": sl.track_id,
                        "s_rel": round(sl.s_rel, 3),
                        "d_rel": round(sl.d_rel, 3),
                        "v_s": round(sl.v_s, 3),
                        "v_d": round(sl.v_d, 3),
                        "radius": round(sl.radius, 3),
                        "moving_conf": round(sl.moving_conf, 3),
                        "cpa_dist": round(sl.cpa_dist, 3),
                        "cpa_time": round(sl.cpa_time, 3),
                    }
                    for sl in tracked_slots
                ],
                "obs_386": obs_386,
                "old_mean_action": res["old_mean_action"],
                "raw_action": raw_act,
                "exec_action": smooth_act,
                "lateral_target_m": float(lat_target),
                "target_speed_mps": v_capped,
                "risk_old_U40": float(res["risk_old_U40"]),
                "risk_updated_U40": float(res["risk_updated_U40"]),
                "risk_curve_selected_40": res["risk_curve_selected_40"],
                "probe_risk_curves_40": self.cached_probes,
                "candidates_64": res["old_particles"],
                "candidates_risk_U40": res["candidates_risk"],
                "candidates_q": res["candidates_q"],
                "p_star_64": res["p_star"],
                "old_flow_particles": res["old_particles"],
                "updated_flow_particles": res["updated_particles"],
                "mmd_before": float(res["mmd_before"]),
                "mmd_after": float(res["mmd_after"]),
                "preprocess_ms": round(preprocess_ms, 2),
                "tracker_ms": round(tracker_ms, 2),
                "solve_ms": round(float(res["solve_ms"]), 2),
                "total_ms": round(total_ms, 2),
                "fusion_age_ms": round(fusion_age_s * 1000.0, 1),
            }
            csv_row["callback_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 2)
            frame_record["callback_ms"] = csv_row["callback_ms"]
            async_logger.enqueue(csv_row, frame_record)
            self.diag_pub.publish(String(data=json.dumps(csv_row)))

    rclpy.init()
    node = RBFlowDynamicNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        # SIGINT can invalidate the context while an in-flight callback publishes.
        # Preserve genuine ROS errors during normal operation.
        if rclpy.ok():
            raise
    finally:
        async_logger.close()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
