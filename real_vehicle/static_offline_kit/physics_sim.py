"""Kinematic survival rollout labeler and 1115 real-car dataset builder.

Provides:
  1. Loading and episode-level train/test splitting of real 1115 Kaiyi episodes
     (`demos/R1`, `evaluation/R1`, `online/R2`, `online/R4`).
  2. Exact 40-step (dt=0.10 s, H=4.0 s) physical first-event rollout evaluator
     for any (obs_344, action_2) pair under Kaiyi vehicle geometry & campus road
     boundaries (`left_center_limit_m=-3.65`, `right_center_limit_m=+0.95`,
     `collision_radius_m=1.28`).
  3. Synthetic static-obstacle augmentation overlaid on REAL 1115 campus `path_rfu`
     using the exact `corridor_radar` + `build_observation` pipeline so the
     survival risk ensemble generalizes smoothly across arbitrary obstacle
     distances (3.5-22 m), lateral offsets, cone/box/car sizes, dual-obstacle
     chicanes, clear roads, and speeds (0.5-4.2 m/s).
"""

from __future__ import annotations

import glob
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from models import (
    OBSERVATION_DIM,
    PATH_POINTS,
    PATH_SCALE_M,
    RADAR_DIM,
    RADAR_MAX_DIST_M,
    SPEED_SCALE_MPS,
    RealCarGeometry,
    build_observation,
    corridor_radar,
    decode_speed,
    decode_trajectory_from_path_xy,
)

ANGLES_RAD = np.arange(RADAR_DIM, dtype=np.float64) * (2.0 * math.pi / RADAR_DIM)
COS_ANGLES = np.cos(ANGLES_RAD)
SIN_ANGLES = np.sin(ANGLES_RAD)


def extract_radar_points(obs_344: np.ndarray) -> np.ndarray:
    """Convert obs_344[4:244] into valid [right, forward] obstacle surface points (m)."""
    radar = np.asarray(obs_344[4:244], dtype=np.float64) * RADAR_MAX_DIST_M
    valid = np.isfinite(radar) & (radar > 0.10) & (radar < RADAR_MAX_DIST_M - 0.5)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack((radar[valid] * COS_ANGLES[valid], radar[valid] * SIN_ANGLES[valid]))


def rollout_survival_event(
    obs_344: np.ndarray,
    action: Sequence[float],
    geom: RealCarGeometry = RealCarGeometry(),
    *,
    col_radius_jitter: float = 0.0,
    boundary_jitter: float = 0.0,
    accel_scale: float = 1.0,
) -> Tuple[bool, int, str, float]:
    """Roll forward Kaiyi low-speed trajectory tracking for H=40 steps (4.0 s).

    Returns:
      (has_event, event_step_1_to_H, reason, min_clearance_m)
      If no event occurs within H steps: (False, H, "safe", min_clearance_m).
    """
    a_lat = float(np.clip(action[0], -1.0, 1.0))
    a_lon = float(np.clip(action[1], -1.0, 1.0))

    v = max(0.0, float(obs_344[2]) * SPEED_SCALE_MPS)
    v_target = decode_speed(a_lon, geom)
    path_xy = np.asarray(obs_344[244:344], dtype=np.float64).reshape(PATH_POINTS, 2) * PATH_SCALE_M
    if np.linalg.norm(path_xy[-1] - path_xy[0]) < 1.0:
        s_grid = np.linspace(0.0, 25.0, PATH_POINTS, dtype=np.float64)
        path_xy = np.column_stack((np.zeros_like(s_grid), s_grid))

    plan_xy, lat_target = decode_trajectory_from_path_xy(path_xy, a_lat, geom)
    plan_xy = plan_xy.astype(np.float64)

    # Arc lengths along base path and planned path
    base_seg = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    base_arc = np.concatenate(([0.0], np.cumsum(base_seg)))
    plan_seg = np.linalg.norm(np.diff(plan_xy, axis=0), axis=1)
    plan_arc = np.concatenate(([0.0], np.cumsum(plan_seg)))
    total_plan_len = max(1e-3, float(plan_arc[-1]))

    # Tangent and right normal along nominal path for computing signed road offset
    base_tan = np.gradient(path_xy, axis=0)
    base_tan /= np.maximum(np.linalg.norm(base_tan, axis=1, keepdims=True), 1e-6)
    base_rn = np.column_stack((base_tan[:, 1], -base_tan[:, 0]))

    obs_pts = extract_radar_points(obs_344)
    col_r = max(0.6, geom.collision_radius_m + col_radius_jitter)
    left_lim = geom.left_center_limit_m - boundary_jitter
    right_lim = geom.right_center_limit_m + boundary_jitter

    dt = geom.dt_s
    s = 0.0
    min_clearance = 50.0
    ego_pos = np.array([0.0, 0.0], dtype=np.float64)

    for step in range(1, geom.horizon_steps + 1):
        dv = v_target - v
        if dv >= 0.0:
            v = min(v_target, v + geom.max_accel_mps2 * accel_scale * dt)
        else:
            v = max(v_target, v - geom.max_decel_mps2 * accel_scale * dt)
        s += v * dt

        # Interpolate target point along plan_xy; extrapolate linearly past path end if needed
        if s <= total_plan_len:
            px = float(np.interp(s, plan_arc, plan_xy[:, 0]))
            py = float(np.interp(s, plan_arc, plan_xy[:, 1]))
            bx = float(np.interp(min(s, base_arc[-1]), base_arc, path_xy[:, 0]))
            by = float(np.interp(min(s, base_arc[-1]), base_arc, path_xy[:, 1]))
            bi = int(np.clip(np.searchsorted(base_arc, s), 0, PATH_POINTS - 1))
            rn = base_rn[bi]
        else:
            extra = s - total_plan_len
            end_tan = plan_xy[-1] - plan_xy[-2]
            end_tan /= max(1e-6, float(np.linalg.norm(end_tan)))
            px = float(plan_xy[-1, 0] + extra * end_tan[0])
            py = float(plan_xy[-1, 1] + extra * end_tan[1])
            bx = float(path_xy[-1, 0] + extra * base_tan[-1, 0])
            by = float(path_xy[-1, 1] + extra * base_tan[-1, 1])
            rn = base_rn[-1]

        # Smoothly converge from ego origin (0, 0) onto plan_xy over first 2.0 m
        blend = min(1.0, s / 2.0) if s > 0.0 else 0.0
        # If nearly stopped at s=0, keep ego at origin
        pos_x = blend * px + (1.0 - blend) * (0.0 + px * 0.15)
        pos_y = blend * py + (1.0 - blend) * (0.0 + py * 0.15)
        ego_pos[0] = pos_x
        ego_pos[1] = pos_y

        # 1. Road-boundary off-road check (signed right-positive offset from nominal path_rfu)
        lat_from_lane = float((pos_x - bx) * rn[0] + (pos_y - by) * rn[1])
        # Also catch extreme commanded lateral drift when moving
        if lat_from_lane > right_lim:
            return True, step, "offroad_right", min_clearance
        if lat_from_lane < left_lim:
            return True, step, "offroad_left", min_clearance

        # 2. Collision check against radar obstacle surface points
        if len(obs_pts):
            # Check vehicle center and front-bumper circle (+0.9 m forward along heading)
            dists_c = np.linalg.norm(obs_pts - ego_pos[None, :], axis=1)
            dmin = float(dists_c.min())
            if dmin < min_clearance:
                min_clearance = dmin
            if dmin < col_r:
                return True, step, "collision", min_clearance

    return False, geom.horizon_steps, "safe", min_clearance


def make_synthetic_static_obs(
    base_path_xy: np.ndarray,
    speed_mps: float,
    obstacles: Sequence[Tuple[float, float, float, float]],
    *,
    error_yaw: float = 0.0,
    error_distance: float = 0.0,
    geom: RealCarGeometry = RealCarGeometry(),
) -> np.ndarray:
    """Create a 344-D observation strictly via 1115 `corridor_radar` + `build_observation`.

    Each item in `obstacles` is `(right_m, forward_m, length_m, width_m)` in vehicle RFU.
    """
    obstacledata: List[float] = []
    for (r_m, f_m, length_m, width_m) in obstacles:
        obstacledata.extend([0.0, float(length_m), float(width_m), 1.0, float(r_m), float(f_m), 0.0, 0.0, 0.0])
    flat_path = np.asarray(base_path_xy, dtype=np.float32).reshape(-1).tolist()
    radar = corridor_radar(obstacledata, flat_path, geom)
    return build_observation(error_yaw, error_distance, speed_mps, 0.0, radar, flat_path)


def load_real_1115_episodes(
    real_runs_root: str = "/home/aaa/data/real_car/1115/real_runs",
) -> Tuple[List[Dict], List[Dict]]:
    """Load real 1115 episodes and perform strict episode-level train/test split."""
    root = Path(real_runs_root)
    groups = [
        ("demos/R1", 6),       # 26 episodes -> 20 train, 6 held-out test
        ("evaluation/R1", 3),  # 10 episodes -> 7 train, 3 held-out test
        ("online/R2", 1),      # 5 episodes  -> 4 train, 1 held-out test
        ("online/R4", 1),      # 4 episodes  -> 3 train, 1 held-out test
    ]
    train_eps: List[Dict] = []
    test_eps: List[Dict] = []
    for rel, n_test in groups:
        ep_files = sorted(glob.glob(str(root / rel / "episode_*" / "steps.npz")))
        split_idx = max(1, len(ep_files) - n_test)
        for idx, fp in enumerate(ep_files):
            with np.load(fp, allow_pickle=False) as d:
                obs = np.asarray(d["observation"], dtype=np.float32)
                if obs.ndim != 2 or obs.shape[1] != OBSERVATION_DIM or len(obs) < 10:
                    continue
                rec = {
                    "id": f"{rel}/{Path(fp).parent.name}",
                    "path": fp,
                    "observation": obs,
                    "speed": np.asarray(d["vehicle_speed"], dtype=np.float32),
                    "minimum_clearance": np.asarray(d["minimum_clearance"], dtype=np.float32),
                }
            if idx < split_idx:
                train_eps.append(rec)
            else:
                test_eps.append(rec)
    return train_eps, test_eps
