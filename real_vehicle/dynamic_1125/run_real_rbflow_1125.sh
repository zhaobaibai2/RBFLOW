#!/usr/bin/env bash
set -euo pipefail
# Keep background setsid leaders at $! even if the caller enabled job control.
set +m

# ==============================================================================
# One-Click Dual-Node Launcher: Pure-Tracking MPC + Unified Static/Dynamic RBFlow (1125)
# ==============================================================================
# Fixes ALL operational pitfalls from 2026-11-24 field campaign:
#   1. Wraps ROS2 `setup.bash` sourcing in `set +u ... set -u` (fixes AMENT unset-var crash).
#   2. Mandatory 5-second `preflight_check_1125.py` gate checking SHA-256, MPC decoupling,
#      zero stray MPC/RBFlow processes, live/fresh CAN & fusion topics, and /pid_data exclusivity.
#   3. Default is SHADOW mode (`MPC_FORCE_SHADOW=1`, NEVER moves car).
#   4. Built-in `--check-only` verifies CUDA Graph parity + <20 ms Orin GPU latency in 3 seconds.
#   5. Clean Ctrl+C `trap` terminates both MPC and RBFlow nodes together.
#
# Usage on Kaiyi Orin (/home/nvidia/AutoDrive/1125):
#   # Step 1 (3 s): Verify SHA-256 + CUDA Graph parity + Orin GPU latency:
#   ./run_real_rbflow_1125.sh --check-only --device cuda
#
#   # Step 2 (Shadow): Walk/ride pedestrian/cyclist in front of stationary car (safe, no motion):
#   ./run_real_rbflow_1125.sh --mode rbflow --shadow --device cuda --online-probes
#
#   # Step 3 (Live Control Group - Old Flow, beta=0):
#   ./run_real_rbflow_1125.sh --mode old_flow --live --max-speed 2.0 --device cuda
#
#   # Step 4 (Live Experimental Group - Unified Static + Dynamic RBFlow):
#   ./run_real_rbflow_1125.sh --mode rbflow --live --max-speed 2.2 --beta 18.0 --device cuda
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTODRIVE_WS="${AUTODRIVE_WS:-/home/nvidia/AutoDrive}"
MPC_YAML="${SCRIPT_DIR}/mpc_rbflow_pure_track_1125.yaml"
PYTHON_BIN="${PYTHON_BIN:-python3}"

WITH_MPC=1
LIVE_MODE=0
CHECK_ONLY=0
SKIP_PREFLIGHT=0
SHADOW_REQUESTED=0
PASS_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --policy-only)
      WITH_MPC=0
      ;;
    --check-only)
      CHECK_ONLY=1
      WITH_MPC=0
      PASS_ARGS+=("$arg")
      ;;
    --skip-preflight)
      SKIP_PREFLIGHT=1
      ;;
    --live)
      LIVE_MODE=1
      PASS_ARGS+=("$arg")
      ;;
    --shadow)
      SHADOW_REQUESTED=1
      LIVE_MODE=0
      PASS_ARGS+=("$arg")
      ;;
    *)
      PASS_ARGS+=("$arg")
      ;;
  esac
done
if [ "${SHADOW_REQUESTED}" -eq 1 ]; then LIVE_MODE=0; fi

# Safely source ROS2 Humble & AutoDrive workspace (guard against unbound vars under `set -u`!)
set +u
if [ -f "/opt/ros/humble/setup.bash" ]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi
if [ -f "${AUTODRIVE_WS}/install/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "${AUTODRIVE_WS}/install/setup.bash"
fi
set -u

export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
RESULT_ROOT="${SCRIPT_DIR}/1125-result"
mkdir -p "${RESULT_ROOT}"
RUN_LABEL="shadow"
if [ "${LIVE_MODE}" -eq 1 ]; then RUN_LABEL="live"; fi
if [ "${CHECK_ONLY}" -eq 1 ]; then RUN_LABEL="check"; fi
RUN_DIR="$(mktemp -d "${RESULT_ROOT}/$(date +%Y%m%d_%H%M%S)_${RUN_LABEL}_XXXXXX")"
export RBFLOW_RUN_DIR="${RUN_DIR}"
export ROS_LOG_DIR="${RUN_DIR}/ros_logs"
export MPC_RUN_DIR="${RUN_DIR}/mpc"
export PYTHONUNBUFFERED=1
mkdir -p "${ROS_LOG_DIR}" "${RUN_DIR}/configuration"
cp "${SCRIPT_DIR}"/*.py "${SCRIPT_DIR}"/*.yaml "${SCRIPT_DIR}/run_real_rbflow_1125.sh" "${RUN_DIR}/configuration/"
cp "${SCRIPT_DIR}/checkpoints/SHA256SUMS.json" "${RUN_DIR}/configuration/"
printf '%q ' "$0" "$@" > "${RUN_DIR}/command.txt"
printf '\n' >> "${RUN_DIR}/command.txt"
exec > >(trap '' INT TERM; exec tee -a "${RUN_DIR}/console.log") 2>&1
echo "[RESULTS] All outputs: ${RUN_DIR}"

# Make the shadow MPC consume the shadow trajectory while keeping output on mpc_data.
if [ "${LIVE_MODE}" -eq 0 ]; then
  sed 's|rl_trajectory_topic: rl_trajectory_data|rl_trajectory_topic: /rbflow_dynamic_shadow/trajectory|' "${MPC_YAML}" > "${RUN_DIR}/mpc_effective.yaml"
  MPC_YAML="${RUN_DIR}/mpc_effective.yaml"
fi

if [ "${CHECK_ONLY}" -eq 1 ]; then
  echo "[LAUNCHER] Running 1125 --check-only (SHA-256 + CUDA Graph parity + latency benchmark)..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/preflight_check_1125.py" --local-only --no-mpc
  exec "${PYTHON_BIN}" "${SCRIPT_DIR}/ros2_rbflow_dynamic_node.py" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}
fi

if [ "${SKIP_PREFLIGHT}" -eq 0 ]; then
  PREFLIGHT_ARGS=(--mpc-yaml "${MPC_YAML}")
  if [ "${LIVE_MODE}" -eq 1 ]; then
    PREFLIGHT_ARGS+=(--live)
  fi
  if [ "${WITH_MPC}" -eq 0 ]; then
    PREFLIGHT_ARGS+=(--no-mpc)
  fi
  echo "[LAUNCHER] Running mandatory 1125 pre-flight safety check..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/preflight_check_1125.py" "${PREFLIGHT_ARGS[@]}"
fi

MPC_PGID=""
BAG_PGID=""
POLICY_PGID=""

group_running() {
  # kill -0 also counts zombies; they cannot publish and must not stall shutdown.
  ps -eo pgid=,stat= | awk -v pgid="$1" \
    '$1 == pgid && $2 !~ /^Z/ { alive=1 } END { exit !alive }'
}

stop_group() {
  local label="$1" pgid="$2" grace_ticks="$3" tick
  [ -n "${pgid}" ] || return 0
  echo "[CLEANUP] Waiting for ${label} (PGID=${pgid})..."
  for ((tick=0; tick<grace_ticks; tick++)); do
    if ! group_running "${pgid}"; then break; fi
    sleep 0.2
  done
  if group_running "${pgid}"; then
    echo "[CLEANUP] ${label} still running; sending SIGTERM..."
    kill -TERM -- "-${pgid}" 2>/dev/null || true
    for tick in {1..10}; do
      if ! group_running "${pgid}"; then break; fi
      sleep 0.2
    done
  fi
  if group_running "${pgid}"; then
    echo "[CLEANUP] ${label} still running; sending SIGKILL..."
    kill -KILL -- "-${pgid}" 2>/dev/null || true
    for tick in {1..5}; do
      if ! group_running "${pgid}"; then break; fi
      sleep 0.2
    done
  fi
  if group_running "${pgid}"; then
    echo "[CLEANUP FAIL] ${label} still has running processes (PGID=${pgid})"
    return 1
  fi
  # Only reap after the group stopped. Never block indefinitely in wait.
  wait "${pgid}" 2>/dev/null || true
  echo "[CLEANUP OK] ${label} process group stopped"
}

cleanup() {
  local exit_code="$1" cleanup_failed=0 pgid
  # A second Ctrl+C used to abort this EXIT trap before it reached MPC.
  # Keep cleanup alive through repeated Ctrl+C, terminal closure and SIGTERM.
  trap '' INT TERM HUP
  trap - EXIT
  set +e
  echo "[CLEANUP] Stopping this run; repeated Ctrl+C will not interrupt cleanup."
  # Tell MPC to stop immediately, before waiting for policy/log flushing.
  for pgid in "${MPC_PGID}" "${POLICY_PGID}" "${BAG_PGID}"; do
    if [ -n "${pgid}" ]; then kill -INT -- "-${pgid}" 2>/dev/null || true; fi
  done
  if [ -n "${MPC_PGID}" ]; then
    stop_group MPC "${MPC_PGID}" 10 || cleanup_failed=1
  fi
  if [ -n "${POLICY_PGID}" ]; then
    stop_group RBFlow "${POLICY_PGID}" 25 || cleanup_failed=1
  fi
  if [ -n "${BAG_PGID}" ]; then
    stop_group rosbag "${BAG_PGID}" 50 || cleanup_failed=1
    if [ -f "${BAG_PATH}/metadata.yaml" ]; then
      echo "[RECORDER] Bag saved: ${BAG_PATH}"
      timeout --signal=KILL 5s ros2 bag info "${BAG_PATH}" > "${RUN_DIR}/pointcloud_bag_info.txt" 2>&1 || true
    else
      echo "[RECORDER WARN] Bag metadata missing; inspect ${RUN_DIR}/pointcloud_recorder.log"
    fi
  fi
  if [ -n "${MPC_PGID}" ] && [ "${LIVE_MODE}" -eq 1 ]; then
    # Read-only DDS discovery; no vehicle commands and no car_control signals.
    timeout --signal=KILL 9s "${PYTHON_BIN}" "${SCRIPT_DIR}/shutdown_check_1125.py" \
      --report "${RUN_DIR}/shutdown_status.json" || {
        echo "[CLEANUP FAIL] Shutdown verification failed or timed out; inspect process/topic status."
        cleanup_failed=1
      }
  fi
  if [ "${cleanup_failed}" -eq 0 ]; then
    echo "[CLEANUP] Complete. Results: ${RUN_DIR}"
  elif [ "${exit_code}" -eq 0 ]; then
    exit_code=1
  fi
  exit "${exit_code}"
}
trap 'cleanup "$?"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

POINTCLOUD_ROOT="/media/nvidia/nvme0n1/ZCY/1125"
mkdir -p "${POINTCLOUD_ROOT}"
BAG_PATH="${POINTCLOUD_ROOT}/$(basename "${RUN_DIR}")"
# Raw front/side scans plus processed point clouds and state needed for replay.
# Discovery remains enabled, so topics started later are recorded too. No compression
# or Python point conversion runs on the policy callback. Split every 2 GiB.
BAG_REGEX='^(/((forward|left|right)/)?rslidar_points|/(forward|left|right)_rslidar_points|/(left|right)_point_after_trans|/point_cloud_(raw|obstacle|ground)|/tf|/tf_static|/fusion_data|/surrounding_info_data|/car_ori_data|/gps_data|/(car_ori|fusion|gps|lidar_obstacle)/source_health|/rbflow_1125/diagnostics|/rbflow_dynamic_shadow/trajectory|/rl_trajectory_data|/mpc_debug_data)$'
printf '%s\n' "${BAG_PATH}" > "${RUN_DIR}/pointcloud_bag_path.txt"
printf '%s\n' "${RUN_DIR}" > "${POINTCLOUD_ROOT}/$(basename "${RUN_DIR}")_result_path.txt"
setsid ros2 bag record -o "${BAG_PATH}" -s sqlite3 \
  --max-bag-size 2147483648 --max-cache-size 67108864 \
  --regex "${BAG_REGEX}" > "${RUN_DIR}/pointcloud_recorder.log" 2>&1 &
BAG_PGID=$!
printf 'bag %s\n' "${BAG_PGID}" >> "${RUN_DIR}/process_ids.txt"
sleep 1
if ! kill -0 "${BAG_PGID}" 2>/dev/null; then
  echo "[RECORDER ERROR] Could not start point cloud recording"
  cat "${RUN_DIR}/pointcloud_recorder.log"
  exit 1
fi
echo "[RECORDER] Background point clouds: ${BAG_PATH}"

if [ "${WITH_MPC}" -eq 1 ]; then
  if [ "${LIVE_MODE}" -eq 1 ]; then
    echo "[LAUNCHER] Starting pure-tracking MPC in LIVE mode (config=${MPC_YAML})..."
    MPC_CONFIG_PATH="${MPC_YAML}" \
    MPC_TRAJECTORY_SOURCE="rl" \
    MPC_RL_REQUIRE_POLICY_LOADED="true" \
    MPC_FORCE_SHADOW="0" \
      setsid ros2 run mpc mpc &
    MPC_PGID=$!
    printf 'mpc %s\n' "${MPC_PGID}" >> "${RUN_DIR}/process_ids.txt"
  else
    echo "[LAUNCHER] Starting pure-tracking MPC in SHADOW mode (MPC_FORCE_SHADOW=1, config=${MPC_YAML})..."
    MPC_CONFIG_PATH="${MPC_YAML}" \
    MPC_TRAJECTORY_SOURCE="rl" \
    MPC_RL_REQUIRE_POLICY_LOADED="true" \
    MPC_FORCE_SHADOW="1" \
      setsid ros2 run mpc mpc &
    MPC_PGID=$!
    printf 'mpc %s\n' "${MPC_PGID}" >> "${RUN_DIR}/process_ids.txt"
  fi
  sleep 1
fi

echo "[LAUNCHER] Starting ros2_rbflow_dynamic_node.py ${PASS_ARGS[*]:-}"
setsid "${PYTHON_BIN}" "${SCRIPT_DIR}/ros2_rbflow_dynamic_node.py" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"} &
POLICY_PGID=$!
printf 'policy %s\n' "${POLICY_PGID}" >> "${RUN_DIR}/process_ids.txt"
wait "${POLICY_PGID}"
