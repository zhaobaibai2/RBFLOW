#!/usr/bin/env python3
"""Read-only verification after the live launcher's children have stopped."""

import argparse
import json
import time
from pathlib import Path


def mpc_processes():
    result = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            argv = process.joinpath("cmdline").read_bytes().decode().split("\0")
            state = process.joinpath("stat").read_text().rsplit(") ", 1)[1].split()[0]
        except (OSError, UnicodeError, IndexError):
            continue
        if state in ("Z", "X"):
            continue
        direct = any(arg.endswith("/lib/mpc/mpc") or
                     Path(arg).name == "mpc_node.py" for arg in argv if arg)
        wrapper = any(Path(arg).name == "ros2" and
                      argv[i + 1:i + 4] == ["run", "mpc", "mpc"]
                      for i, arg in enumerate(argv) if arg)
        if direct or wrapper:
            result.append({"pid": int(process.name), "argv": [arg for arg in argv if arg]})
    return result


def check_ros(timeout_s):
    import rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions

    # Preserve the launcher's ignored Ctrl+C during its cleanup phase.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = Node("rbflow_1125_shutdown_probe")
        start = time.monotonic()
        stable_since = None
        publishers, subscribers = [], []
        while time.monotonic() - start < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.1)
            publishers = [item.node_name for item in
                          node.get_publishers_info_by_topic("/pid_data")]
            subscribers = [item.node_name for item in
                           node.get_subscriptions_info_by_topic("/pid_data")]
            now = time.monotonic()
            # Do not mistake an empty, undiscovered DDS graph for success.
            if not publishers and any("car_control" in name for name in subscribers):
                stable_since = now if stable_since is None else stable_since
                if now - start >= 3.0 and now - stable_since >= 0.5:
                    break
            else:
                stable_since = None
        return {"publishers": publishers, "subscribers": subscribers,
                "passed": not publishers and
                any("car_control" in name for name in subscribers)}
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    try:
        result["pid_data"] = check_ros(6.0)
    except Exception as exc:
        result["pid_data"] = {"passed": False, "error": str(exc)}
    result["mpc_processes"] = mpc_processes()
    ros = result["pid_data"]
    processes_ok = not result["mpc_processes"]
    print("[CLEANUP OK] MPC 进程已清零" if processes_ok else
          f"[CLEANUP FAIL] MPC 进程仍在: {result['mpc_processes']}", flush=True)
    if "error" in ros:
        print(f"[CLEANUP FAIL] ROS 状态检查失败: {ros['error']}", flush=True)
    else:
        print("[CLEANUP OK] /pid_data 发布者为 0" if not ros["publishers"] else
              f"[CLEANUP FAIL] /pid_data 仍有发布者: {ros['publishers']}", flush=True)
        print("[CLEANUP OK] car_control 仍在线订阅" if
              any("car_control" in name for name in ros["subscribers"]) else
              "[CLEANUP FAIL] 未发现 car_control 订阅，请检查基础节点", flush=True)
    result["passed"] = processes_ok and ros["passed"]
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
