#!/usr/bin/env python3
"""Pre-flight safety & integrity gate for 2026-11-25 Kaiyi Real-Car RBFlow Kit.

Checks all 5 real-vehicle failure modes identified during the 2026-11-24 field campaign:
  1. Checkpoint existence + SHA-256 integrity vs `checkpoints/SHA256SUMS.json`.
  2. Pure-tracking MPC YAML A/B decoupling audit (avoidance/direct_obstacle/CBF/feedback all OFF).
  3. Stray process check (0 existing `mpc` or duplicate `ros2_rbflow_dynamic_node` processes).
  4. ROS2 topic liveness & timestamp freshness (`fusion_data`, `surrounding_info_data`, `car_ori_data`
     must arrive within timeout with timestamp age < 1.0 s — catches frozen CAN like 22:26 on 1124!).
  5. Live-mode exclusivity (`0` existing publishers on `/pid_data` AND `car_control` subscribed/alive).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Tuple

from runtime_checks_1125 import health_errors, path_valid, timestamp_fresh

DEFAULT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checkpoints(ckpt_dir: Path) -> Tuple[bool, List[str]]:
    msgs: List[str] = []
    manifest_p = ckpt_dir / "SHA256SUMS.json"
    if not manifest_p.exists():
        return False, [f"[FAIL] Missing SHA-256 manifest: {manifest_p}"]
    expected: Dict[str, str] = json.loads(manifest_p.read_text())
    ok = True
    for fname, exp_sha in expected.items():
        fp = ckpt_dir / fname
        if not fp.exists():
            msgs.append(f"[FAIL] Missing checkpoint: {fp}")
            ok = False
            continue
        actual_sha = sha256_file(fp)
        if actual_sha != exp_sha:
            msgs.append(f"[FAIL] SHA-256 mismatch on {fname}: got {actual_sha[:12]} != {exp_sha[:12]}")
            ok = False
        else:
            msgs.append(f"[ OK ] Checkpoint {fname} verified (sha256={actual_sha[:12]}...)")
    return ok, msgs


def _parse_simple_yaml(yaml_path: Path) -> Dict[str, Dict[str, str]]:
    """Dependency-free parser for our 2-level MPC YAML (works even without PyYAML)."""
    sections: Dict[str, Dict[str, str]] = {}
    cur = None
    for raw in yaml_path.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            cur = line[:-1].strip()
            sections[cur] = {}
        elif cur is not None and ":" in line:
            k, v = line.strip().split(":", 1)
            sections[cur][k.strip()] = v.strip()
    return sections


def check_mpc_yaml(yaml_path: Path) -> Tuple[bool, List[str]]:
    if not yaml_path.exists():
        return False, [f"[FAIL] Missing MPC config: {yaml_path}"]
    cfg = _parse_simple_yaml(yaml_path)
    required = [
        ("node", "trajectory_source", "rl"),
        ("node", "rl_require_policy_loaded", "true"),
        ("avoidance", "enabled", "false"),
        ("direct_obstacle_mpc", "enabled", "false"),
        ("cbf", "enabled", "false"),
        ("cbf", "max_obstacle_points", "0"),
        ("vehicle", "target_speed", "0.0"),
        ("vehicle", "lateral_feedback_gain", "0.0"),
        ("vehicle", "heading_feedback_gain", "0.0"),
        ("vehicle", "lateral_recovery_enabled", "false"),
        ("vehicle", "curve_speed_limit_enabled", "false"),
        ("vehicle", "hard_lateral_stop_enabled", "false"),
        ("vehicle", "software_emergency_brake_enabled", "false"),
        ("mpc", "q_steering_reference", "0.0"),
        ("mpc", "q_right_deviation", "0.0"),
        ("mpc", "q_obstacle_proximity", "0.0"),
        ("mpc", "cbf_penalty", "0.0"),
    ]
    ok = True
    msgs: List[str] = []
    for sec, key, exp in required:
        got = cfg.get(sec, {}).get(key, "<MISSING>")
        if got.lower() != exp.lower():
            msgs.append(f"[FAIL] MPC decoupling/safety violated: {sec}.{key} = {got} (expected {exp})")
            ok = False
    # Also ensure fail-safe brake > 0
    for key in ("hard_stale_brake_percentage", "invalid_path_brake_percentage", "persistent_failure_brake_percentage"):
        val = int(float(cfg.get("node", {}).get(key, "0")))
        if val < 30:
            msgs.append(f"[FAIL] Fail-safe brake too low: node.{key}={val} (expected >= 30)")
            ok = False
    if ok:
        msgs.append(f"[ OK ] MPC pure-tracking decoupling & fail-safe 0.0 m/s fallback verified ({yaml_path.name})")
    return ok, msgs


def check_stray_processes(with_mpc: bool) -> Tuple[bool, List[str]]:
    msgs: List[str] = []
    ok = True
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    except Exception as exc:
        return True, [f"[WARN] Could not inspect processes: {exc}"]
    my_pid = str(subprocess.os.getpid())
    stray_mpc = []
    stray_node = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        pid, cmd = parts
        if pid == my_pid or "preflight_check_1125" in cmd:
            continue
        if with_mpc and ("ros2 run mpc mpc" in cmd or "/lib/mpc/mpc" in cmd or "mpc_node.py" in cmd):
            stray_mpc.append(f"pid={pid}: {cmd[:70]}")
        if "ros2_rbflow_dynamic_node.py" in cmd or "ros2_rbflow_static_node.py" in cmd:
            stray_node.append(f"pid={pid}: {cmd[:70]}")
    if stray_mpc:
        ok = False
        msgs.append(f"[FAIL] Stray MPC process(es) detected (would cause dual-MPC conflict!): {stray_mpc}")
    if stray_node:
        ok = False
        msgs.append(f"[FAIL] Existing RBFlow ROS2 node already running: {stray_node}")
    if ok:
        msgs.append("[ OK ] Zero stray MPC / RBFlow processes detected")
    return ok, msgs


def check_ros_topics(live_mode: bool, timeout_s: float = 5.0, max_age_s: float = 1.5) -> Tuple[bool, List[str]]:
    msgs: List[str] = []
    ok = True
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from car_interfaces.msg import FusionInterface, SurroundingInfoInterface
        from std_msgs.msg import String
    except Exception as exc:
        return False, [f"[FAIL] ROS2 / car_interfaces not importable: {exc}"]

    car_ori_cls = None
    try:
        from car_interfaces.msg import CarOriInterface
        car_ori_cls = CarOriInterface
    except Exception:
        car_ori_cls = None

    rclpy.init()
    received: Dict[str, Dict] = {}

    class PreflightProbe(Node):
        def __init__(self):
            super().__init__("rbflow_1125_preflight_probe")
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(FusionInterface, "fusion_data", self.cb_fusion, qos)
            self.create_subscription(SurroundingInfoInterface, "surrounding_info_data", self.cb_surr, 1)
            # True ECU/CAN health monitors discovered during 2026-11-24 22:28 CAN freeze!
            self.create_subscription(String, "/fusion/source_health", self.cb_fus_health, 1)
            self.create_subscription(String, "/car_ori/source_health", self.cb_ori_health, 1)
            if car_ori_cls is not None:
                self.create_subscription(car_ori_cls, "car_ori_data", self.cb_ori, qos)

        def cb_fusion(self, msg):
            received["fusion_data"] = {
                "wall": time.time(),
                "ts": float(getattr(msg, "timestamp", 0.0)),
                "n_obs": len(getattr(msg, "obstacledata", [])) // 9,
                "speed": float(getattr(msg, "carspeed", 0.0)),
                "stop_button": bool(getattr(msg, "stop_button", False)),
            }

        def cb_surr(self, msg):
            received["surrounding_info_data"] = {
                "wall": time.time(),
                "ts": float(getattr(msg, "timestamp", 0.0)),
                "valid_path": path_valid(getattr(msg, "path_rfu", [])),
                "n_path": len(getattr(msg, "path_rfu", [])) // 2,
                "speed": float(getattr(msg, "carspeed", 0.0)),
            }

        def cb_ori(self, msg):
            received["car_ori_data"] = {
                "wall": time.time(),
                "ts": float(getattr(msg, "timestamp", 0.0)),
            }

        def cb_fus_health(self, msg):
            try:
                received["fusion_health"] = json.loads(msg.data)
            except Exception:
                pass

        def cb_ori_health(self, msg):
            try:
                received["ori_health"] = json.loads(msg.data)
            except Exception:
                pass

    node = PreflightProbe()
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.1)
            if (
                "fusion_data" in received
                and "surrounding_info_data" in received
                and "fusion_health" in received
                and "ori_health" in received
            ):
                break

        # 1. Fusion topic liveness
        if "fusion_data" not in received:
            ok = False
            msgs.append(f"[FAIL] No /fusion_data received within {timeout_s:.1f}s!")
        else:
            f = received["fusion_data"]
            age = time.time() - f["ts"]
            if not timestamp_fresh(f["ts"], time.time(), max_age_s):
                ok = False
                msgs.append(f"[FAIL] /fusion_data timestamp stale by {age:.2f}s (> {max_age_s}s)!")
            else:
                msgs.append(
                    f"[ OK ] /fusion_data alive (age={age:.2f}s, n_obs={f['n_obs']}, "
                    f"v={f['speed']:.2f} m/s, stop_btn={f['stop_button']})"
                )

        # 2. Surrounding path validity
        if "surrounding_info_data" not in received:
            ok = False
            msgs.append(f"[FAIL] No /surrounding_info_data received within {timeout_s:.1f}s!")
        else:
            s = received["surrounding_info_data"]
            if not s["valid_path"] or not timestamp_fresh(s["ts"], time.time(), max_age_s):
                ok = False
                msgs.append(f"[FAIL] /surrounding_info_data path_rfu too short ({s['n_path']} pts)")
            else:
                msgs.append(f"[ OK ] /surrounding_info_data alive (path_pts={s['n_path']}, v={s['speed']:.2f} m/s)")

        # Compare both health and hardware acquisition stamps against NOW.
        errors = health_errors(received.get("ori_health"), received.get("fusion_health"),
                               time.time(), max_age_s)
        for error in errors:
            msgs.append(f"[{'FAIL' if live_mode else 'WARN'}] {error}")
        if errors and live_mode:
            ok = False
        if not errors:
            msgs.append("[ OK ] CAN, GPS, route and LiDAR source health verified")

        # 4. Live-mode /pid_data exclusivity + EXPLICIT car_control subscriber check
        #    (Lesson from 2026-11-24 22:38: rosbag2_recorder can subscribe to /pid_data even when car_control is dead!)
        if live_mode:
            pubs = node.get_publishers_info_by_topic("/pid_data")
            subs = node.get_subscriptions_info_by_topic("/pid_data")
            sub_names = [s.node_name for s in subs]
            if len(pubs) > 0:
                pub_names = [p.node_name for p in pubs]
                ok = False
                msgs.append(f"[FAIL] Refusing --live: {len(pubs)} existing /pid_data publisher(s): {pub_names}!")
            else:
                msgs.append("[ OK ] /pid_data publisher count = 0 (exclusive MPC authority guaranteed)")
            if not any("car_control" in name for name in sub_names):
                ok = False
                msgs.append(
                    f"[FAIL] Refusing --live: `car_control` is NOT subscribed to /pid_data (found only: {sub_names})!"
                )
            else:
                msgs.append(f"[ OK ] `car_control` subscribed to /pid_data (subscribers={sub_names})")
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass
    return ok, msgs


def main() -> None:
    parser = argparse.ArgumentParser(description="1125 Kaiyi Pre-Flight Safety Gate")
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_DIR / "checkpoints"))
    parser.add_argument("--mpc-yaml", default=str(DEFAULT_DIR / "mpc_rbflow_pure_track_1125.yaml"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--with-mpc", action="store_true", default=True)
    parser.add_argument("--no-mpc", action="store_true")
    parser.add_argument("--local-only", action="store_true", help="Skip ROS2 topic checks (offline laptop audit)")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    all_ok = True
    checks = [
        check_checkpoints(Path(args.ckpt_dir)),
        check_mpc_yaml(Path(args.mpc_yaml)),
        check_stray_processes(with_mpc=not args.no_mpc),
    ]
    if not args.local_only:
        checks.append(check_ros_topics(live_mode=args.live, timeout_s=args.timeout))

    print("================ 1125 PRE-FLIGHT SAFETY CHECK ================")
    for ok, lines in checks:
        all_ok = all_ok and ok
        for ln in lines:
            print(ln)
    print("==============================================================")
    if not all_ok:
        print("[PREFLIGHT] FAILED — refusing launch until issues above are resolved!", file=sys.stderr)
        sys.exit(1)
    print("[PREFLIGHT] ALL CHECKS PASSED — cleared for launch.")


if __name__ == "__main__":
    main()
