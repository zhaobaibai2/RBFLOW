"""Spatiotemporal 40-step (4.0 s) survival physics simulator & dataset builder (1125).

Upgrades over 2026-11-15/24 `physics_sim.py`:
  1. Unified 386-D observation (`obs_344` + 42-D Top-6 CPA-sorted dynamic slots).
  2. Two-circle Kaiyi vehicle body model (`body_circle_radius_m=1.05` at rear axle
     and front bumper `+1.35 m` along instantaneous heading) paired with the
     ego-continuous spline in `decode_trajectory_from_path_xy` (fixes the 1124
     mid-bypass pull-back & stop-go pulsing bug at `d=3.5-4.5 m`).
  3. Exact spatiotemporal moving-obstacle propagation `(s + v_s*t, d + v_d*t)` with
     time-growing motion uncertainty inflation `r(t) = r_0 + 0.15 + min(0.55, 0.14*t)`.
  4. Automatic moving-ghost de-duplication: radar points belonging to tracked moving
     targets (`moving_conf >= 0.25`) are propagated dynamically rather than frozen as
     permanent static walls at `t=0`, enabling clean yield-then-go after crossing
     AND instant transition to left bypass if a pedestrian stops halfway (`moving_conf -> 0`).
  5. Loads strict episode-level train/test splits of real 1115 Kaiyi episodes PLUS
     real 1124 straight-track `path_rfu` templates (including mid-bypass states).
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from models_dynamic import (
    BASE_OBS_DIM,
    OBSERVATION_DIM,
    PATH_POINTS,
    PATH_SCALE_M,
    RADAR_DIM,
    RADAR_MAX_DIST_M,
    SPEED_SCALE_MPS,
    RealCarGeometry,
    build_dynamic_observation,
    corridor_radar,
    decode_speed,
    decode_trajectory_from_path_xy,
    fixed_path,
)
from tracker import (
    DYNAMIC_FEAT_DIM,
    MAX_TRACK_SLOTS,
    SLOT_DIM,
    TrackedSlot,
    compute_nominal_cpa,
    encode_dynamic_slots,
    project_point_and_vel_to_path,
)

ANGLES_RAD = np.arange(RADAR_DIM, dtype=np.float64) * (2.0 * math.pi / RADAR_DIM)
COS_ANGLES = np.cos(ANGLES_RAD)
SIN_ANGLES = np.sin(ANGLES_RAD)


def extract_radar_points(obs: np.ndarray) -> np.ndarray:
    """Convert obs[4:244] into valid [right, forward] obstacle points (m) in vehicle RFU."""
    radar = np.asarray(obs[4:244], dtype=np.float64) * RADAR_MAX_DIST_M
    valid = np.isfinite(radar) & (radar > 0.10) & (radar < RADAR_MAX_DIST_M - 0.5)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack((radar[valid] * COS_ANGLES[valid], radar[valid] * SIN_ANGLES[valid]))


def decode_dynamic_slots(obs_386: np.ndarray) -> List[Dict[str, float]]:
    """Decode `obs_386[344:386]` back into physical path-Frenet obstacle dicts."""
    if len(obs_386) < OBSERVATION_DIM:
        return []
    raw = np.asarray(obs_386[BASE_OBS_DIM:OBSERVATION_DIM], dtype=np.float64).reshape(MAX_TRACK_SLOTS, SLOT_DIM)
    slots: List[Dict[str, float]] = []
    for row in raw:
        if row[0] < 0.5:
            continue
        slots.append(
            {
                "s_rel": float(row[1] * 25.0),
                "d_rel": float(row[2] * 5.0),
                "v_s": float(row[3] * 5.0),
                "v_d": float(row[4] * 3.0),
                "radius": float(np.clip(row[5] * 2.0, 0.25, 1.8)),
                "moving_conf": float(np.clip(row[6], 0.0, 1.0)),
            }
        )
    return slots


def _path_geometry(path_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(arc, tangent, right_normal)` for `[N, 2]` RFU path points."""
    seg = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    tan = np.gradient(path_xy, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
    rn = np.column_stack((tan[:, 1], -tan[:, 0]))
    return arc, tan, rn


def _frenet_to_rfu(
    s_val: float,
    d_val: float,
    path_xy: np.ndarray,
    base_arc: np.ndarray,
    base_tan: np.ndarray,
    base_rn: np.ndarray,
) -> np.ndarray:
    """Map path-Frenet `(s, d)` to vehicle RFU `(right, forward)`."""
    total_len = max(1e-3, float(base_arc[-1]))
    if s_val <= 0.0:
        bx = path_xy[0, 0] + s_val * base_tan[0, 0]
        by = path_xy[0, 1] + s_val * base_tan[0, 1]
        rn = base_rn[0]
    elif s_val <= total_len:
        bx = float(np.interp(s_val, base_arc, path_xy[:, 0]))
        by = float(np.interp(s_val, base_arc, path_xy[:, 1]))
        bi = int(np.clip(np.searchsorted(base_arc, s_val), 0, len(path_xy) - 1))
        rn = base_rn[bi]
    else:
        extra = s_val - total_len
        bx = path_xy[-1, 0] + extra * base_tan[-1, 0]
        by = path_xy[-1, 1] + extra * base_tan[-1, 1]
        rn = base_rn[-1]
    return np.array([bx + d_val * rn[0], by + d_val * rn[1]], dtype=np.float64)


def rollout_dynamic_survival_event(
    obs_386: np.ndarray,
    action: Sequence[float],
    geom: RealCarGeometry = RealCarGeometry(),
    *,
    col_radius_jitter: float = 0.0,
    boundary_jitter: float = 0.0,
    accel_scale: float = 1.0,
    dyn_vel_jitter_s: float = 0.0,
    dyn_vel_jitter_d: float = 0.0,
) -> Tuple[bool, int, str, float]:
    """Roll forward Kaiyi low-speed trajectory for H=40 steps (4.0 s) against static + dynamic obstacles.

    Returns:
      `(has_event, event_step_1_to_H, reason, min_clearance_m)`
      Reason in `{"safe", "collision_static", "collision_dynamic", "offroad_left", "offroad_right"}`.
    """
    a_lat = float(np.clip(action[0], -1.0, 1.0))
    a_lon = float(np.clip(action[1], -1.0, 1.0))

    v = max(0.0, float(obs_386[2]) * SPEED_SCALE_MPS)
    v_target = decode_speed(a_lon, geom)
    path_xy = np.asarray(obs_386[244:344], dtype=np.float64).reshape(PATH_POINTS, 2) * PATH_SCALE_M
    if np.linalg.norm(path_xy[-1] - path_xy[0]) < 1.0:
        s_grid = np.linspace(0.0, 25.0, PATH_POINTS, dtype=np.float64)
        path_xy = np.column_stack((np.zeros_like(s_grid), s_grid))

    plan_xy, _ = decode_trajectory_from_path_xy(path_xy, a_lat, geom)
    plan_xy = plan_xy.astype(np.float64)

    base_arc, base_tan, base_rn = _path_geometry(path_xy)
    plan_arc, plan_tan, _ = _path_geometry(plan_xy)
    total_plan_len = max(1e-3, float(plan_arc[-1]))

    # Current ego signed lateral offset at s=0 (for boundary tolerance when already shifted)
    ego_d0 = float((-path_xy[0, 0]) * base_rn[0, 0] + (-path_xy[0, 1]) * base_rn[0, 1])

    # Parse dynamic & static slots
    slots = decode_dynamic_slots(obs_386)
    moving_slots: List[Dict[str, float]] = []
    static_slots: List[Dict[str, float]] = []
    moving_init_rfu: List[Tuple[np.ndarray, float]] = []
    for sl in slots:
        if sl["moving_conf"] >= 0.25:
            moving_slots.append(sl)
            p_rfu = _frenet_to_rfu(sl["s_rel"], sl["d_rel"], path_xy, base_arc, base_tan, base_rn)
            moving_init_rfu.append((p_rfu, sl["radius"] + 0.55))
        else:
            static_slots.append(sl)

    # Filter radar points: remove points belonging to moving targets' t=0 footprint so they
    # are propagated dynamically instead of leaving frozen "ghost walls" behind!
    raw_radar_pts = extract_radar_points(obs_386)
    if len(raw_radar_pts) and moving_init_rfu:
        keep = np.ones(len(raw_radar_pts), dtype=bool)
        for p_rfu, excl_r in moving_init_rfu:
            d2 = np.sum((raw_radar_pts - p_rfu[None, :]) ** 2, axis=1)
            keep &= d2 > (excl_r * excl_r)
        static_radar_pts = raw_radar_pts[keep]
    else:
        static_radar_pts = raw_radar_pts

    # Also compute RFU centers of static tracked slots (catches anything missed/occluded on radar)
    static_slot_rfu: List[Tuple[np.ndarray, float]] = []
    for sl in static_slots:
        p_rfu = _frenet_to_rfu(sl["s_rel"], sl["d_rel"], path_xy, base_arc, base_tan, base_rn)
        static_slot_rfu.append((p_rfu, sl["radius"]))

    body_r = max(0.75, geom.body_circle_radius_m + col_radius_jitter)
    front_off = geom.front_circle_offset_m
    left_lim = min(geom.left_center_limit_m - boundary_jitter, ego_d0 - 0.12)
    right_lim = max(geom.right_center_limit_m + boundary_jitter, ego_d0 + 0.12)

    dt = geom.dt_s
    s = 0.0
    min_clearance = 50.0
    prev_pos = np.array([0.0, 0.0], dtype=np.float64)
    heading = np.array([0.0, 1.0], dtype=np.float64)  # vehicle initially faces +forward

    for step in range(1, geom.horizon_steps + 1):
        t_h = step * dt
        dv = v_target - v
        if dv >= 0.0:
            v = min(v_target, v + geom.max_accel_mps2 * accel_scale * dt)
        else:
            v = max(v_target, v - geom.max_decel_mps2 * accel_scale * dt)
        s += v * dt

        if s <= total_plan_len:
            px = float(np.interp(s, plan_arc, plan_xy[:, 0]))
            py = float(np.interp(s, plan_arc, plan_xy[:, 1]))
            pi = int(np.clip(np.searchsorted(plan_arc, s), 0, PATH_POINTS - 1))
            ptan = plan_tan[pi]
        else:
            extra = s - total_plan_len
            ptan = plan_tan[-1]
            px = float(plan_xy[-1, 0] + extra * ptan[0])
            py = float(plan_xy[-1, 1] + extra * ptan[1])

        # Smoothly blend from initial origin (0,0) onto ego-continuous plan_xy over 1.2 m
        blend = min(1.0, s / 1.2) if s > 0.0 else 0.0
        pos_x = blend * px + (1.0 - blend) * (px * 0.25)
        pos_y = blend * py + (1.0 - blend) * (py * 0.25)
        ego_rear = np.array([pos_x, pos_y], dtype=np.float64)

        step_vec = ego_rear - prev_pos
        step_norm = float(np.linalg.norm(step_vec))
        if step_norm > 0.02:
            heading = step_vec / step_norm
        else:
            # Interpolate heading smoothly from initial (0, 1) toward plan tangent
            h_blend = min(1.0, s / 1.8)
            h_mix = (1.0 - h_blend) * np.array([0.0, 1.0]) + h_blend * ptan
            heading = h_mix / max(1e-6, float(np.linalg.norm(h_mix)))
        prev_pos = ego_rear
        ego_front = ego_rear + front_off * heading

        # Project ego rear & front onto base_path for exact Frenet (s_ego, d_ego)
        if s <= float(base_arc[-1]):
            bx = float(np.interp(s, base_arc, path_xy[:, 0]))
            by = float(np.interp(s, base_arc, path_xy[:, 1]))
            bi = int(np.clip(np.searchsorted(base_arc, s), 0, PATH_POINTS - 1))
            rn = base_rn[bi]
            bt = base_tan[bi]
        else:
            extra_b = s - float(base_arc[-1])
            bx = float(path_xy[-1, 0] + extra_b * base_tan[-1, 0])
            by = float(path_xy[-1, 1] + extra_b * base_tan[-1, 1])
            rn = base_rn[-1]
            bt = base_tan[-1]

        rel_rear = np.array([ego_rear[0] - bx, ego_rear[1] - by], dtype=np.float64)
        lat_rear = float(rel_rear[0] * rn[0] + rel_rear[1] * rn[1])
        rel_front = np.array([ego_front[0] - bx, ego_front[1] - by], dtype=np.float64)
        lat_front = float(rel_front[0] * rn[0] + rel_front[1] * rn[1])
        s_rear = s + float(rel_rear[0] * bt[0] + rel_rear[1] * bt[1])
        s_front = s + float(rel_front[0] * bt[0] + rel_front[1] * bt[1])

        # 1. Road-boundary off-road check
        if max(lat_rear, lat_front) > right_lim:
            return True, step, "offroad_right", min_clearance
        if min(lat_rear, lat_front) < left_lim:
            return True, step, "offroad_left", min_clearance

        # 2. Static radar collision check (two-circle vehicle footprint)
        if len(static_radar_pts):
            d_r = float(np.linalg.norm(static_radar_pts - ego_rear[None, :], axis=1).min())
            d_f = float(np.linalg.norm(static_radar_pts - ego_front[None, :], axis=1).min())
            dmin_rad = min(d_r, d_f)
            if dmin_rad < min_clearance:
                min_clearance = dmin_rad
            if dmin_rad < body_r:
                return True, step, "collision_static", min_clearance

        # 3. Static tracked-slot collision check (center + object_radius)
        for p_rfu, obj_r in static_slot_rfu:
            d_r = float(np.linalg.norm(p_rfu - ego_rear)) - obj_r
            d_f = float(np.linalg.norm(p_rfu - ego_front)) - obj_r
            dmin_st = min(d_r, d_f)
            if dmin_st < min_clearance:
                min_clearance = dmin_st
            if dmin_st < body_r:
                return True, step, "collision_static", min_clearance

        # 4. Dynamic moving-slot spatiotemporal check with time-growing uncertainty cone!
        for sl in moving_slots:
            vs_eff = sl["v_s"] + dyn_vel_jitter_s
            vd_eff = sl["v_d"] + dyn_vel_jitter_d
            s_obj = sl["s_rel"] + vs_eff * t_h
            d_obj = sl["d_rel"] + vd_eff * t_h
            # Time-growing motion safety buffer (pedestrians/cyclists can accelerate or wobble)
            unc_pad = 0.18 + min(0.55, 0.14 * t_h)
            eff_thresh = body_r + sl["radius"] + unc_pad

            d_r = math.hypot(s_rear - s_obj, lat_rear - d_obj)
            d_f = math.hypot(s_front - s_obj, lat_front - d_obj)
            dmin_dyn = min(d_r, d_f)
            clear_dyn = dmin_dyn - sl["radius"]
            if clear_dyn < min_clearance:
                min_clearance = clear_dyn
            if dmin_dyn < eff_thresh:
                return True, step, "collision_dynamic", min_clearance

    return False, geom.horizon_steps, "safe", min_clearance


def make_synthetic_dynamic_obs(
    base_path_xy: np.ndarray,
    speed_mps: float,
    static_obstacles: Sequence[Tuple[float, float, float, float]] = (),
    dynamic_obstacles: Sequence[Tuple[float, float, float, float, float, float]] = (),
    *,
    error_yaw: float = 0.0,
    error_distance: float = 0.0,
    geom: RealCarGeometry = RealCarGeometry(),
) -> np.ndarray:
    """Build an exact 386-D observation matching `corridor_radar` + `tracker.py`.

    Args:
      base_path_xy: `[50, 2]` RFU nominal path points (m).
      speed_mps: ego longitudinal speed (m/s).
      static_obstacles: list of `(s_rel, d_rel, length_m, width_m)` in path Frenet!
      dynamic_obstacles: list of `(s_rel, d_rel, v_s, v_d, radius_m, moving_conf)` in path Frenet!
    """
    path_xy = fixed_path(np.asarray(base_path_xy, dtype=np.float32).reshape(-1), PATH_POINTS).astype(np.float64)
    base_arc, base_tan, base_rn = _path_geometry(path_xy)

    obstacledata: List[float] = []
    slots: List[TrackedSlot] = []
    tid = 1

    # Add static obstacles to both fusion obstacledata (radar) AND tracked slots (moving_conf=0)
    for (s_rel, d_rel, length_m, width_m) in static_obstacles:
        p_rfu = _frenet_to_rfu(s_rel, d_rel, path_xy, base_arc, base_tan, base_rn)
        obstacledata.extend([0.0, float(length_m), float(width_m), 1.0, float(p_rfu[0]), float(p_rfu[1]), 0.0, 0.0, 0.0])
        rad = float(np.clip(0.5 * max(length_m, width_m), 0.28, 1.6))
        if -geom.left_width_m <= d_rel <= geom.right_width_m and s_rel >= -1.5:
            cpa_d, cpa_t = compute_nominal_cpa(s_rel, d_rel, 0.0, 0.0, speed_mps)
            slots.append(
                TrackedSlot(
                    track_id=tid,
                    s_rel=float(s_rel),
                    d_rel=float(d_rel),
                    v_s=0.0,
                    v_d=0.0,
                    radius=rad,
                    moving_conf=0.0,
                    cpa_dist=cpa_d,
                    cpa_time=cpa_t,
                    right_rfu=float(p_rfu[0]),
                    fwd_rfu=float(p_rfu[1]),
                    speed_world=0.0,
                )
            )
            tid += 1

    # Add dynamic obstacles: rasterize into corridor_radar (only those inside corridor get picked up by radar)
    # AND encode into tracked slots (including approaching sidewalk pedestrians/cyclists!)
    for (s_rel, d_rel, v_s, v_d, rad, mconf) in dynamic_obstacles:
        p_rfu = _frenet_to_rfu(s_rel, d_rel, path_xy, base_arc, base_tan, base_rn)
        diam = 2.0 * float(rad)
        obstacledata.extend([0.0, diam, diam, 1.6, float(p_rfu[0]), float(p_rfu[1]), 0.0, 0.0, 0.0])
        eff_vs = float(v_s) if mconf >= 0.25 else 0.0
        eff_vd = float(v_d) if mconf >= 0.25 else 0.0
        cpa_d, cpa_t = compute_nominal_cpa(s_rel, d_rel, eff_vs, eff_vd, speed_mps)
        slots.append(
            TrackedSlot(
                track_id=tid,
                s_rel=float(s_rel),
                d_rel=float(d_rel),
                v_s=eff_vs,
                v_d=eff_vd,
                radius=float(np.clip(rad, 0.28, 1.6)),
                moving_conf=float(np.clip(mconf, 0.0, 1.0)),
                cpa_dist=cpa_d,
                cpa_time=cpa_t,
                right_rfu=float(p_rfu[0]),
                fwd_rfu=float(p_rfu[1]),
                speed_world=math.hypot(eff_vs, eff_vd),
            )
        )
        tid += 1

    slots.sort(key=lambda x: (x.cpa_dist - 0.6 * x.moving_conf, max(0.0, x.s_rel)))
    dyn_42 = encode_dynamic_slots(slots[:MAX_TRACK_SLOTS])
    flat_path = path_xy.astype(np.float32).reshape(-1).tolist()
    radar = corridor_radar(obstacledata, flat_path, geom)
    return build_dynamic_observation(error_yaw, error_distance, speed_mps, 0.0, radar, flat_path, dyn_42)


def transform_path_for_ego_pose(
    straight_path_xy: np.ndarray,
    ego_lat_offset_m: float,
    ego_yaw_err_rad: float,
) -> np.ndarray:
    """Transform a nominal path into the RFU frame of an ego vehicle shifted by `ego_lat_offset_m`
    (negative = ego left of lane) and rotated by `ego_yaw_err_rad` (positive = ego turned left/CCW).

    Matches the exact empirical sign convention observed in 2026-11-24 `225908` `frames.jsonl`!
    """
    pts = np.asarray(straight_path_xy, dtype=np.float64).copy()
    # Translate into shifted ego origin: if ego is at d = ego_lat_offset_m, lane is at -ego_lat_offset_m
    rx = pts[:, 0] - ego_lat_offset_m
    fy = pts[:, 1]
    # Rotate by +ego_yaw_err_rad: when ego turns CCW (left) by theta, forward lane rotates to +right!
    c = math.cos(ego_yaw_err_rad)
    s = math.sin(ego_yaw_err_rad)
    out_r = rx * c + fy * s
    out_f = -rx * s + fy * c
    return np.column_stack((out_r, out_f)).astype(np.float32)


def pad_obs344_to_obs386(obs_344: np.ndarray, geom: RealCarGeometry = RealCarGeometry()) -> np.ndarray:
    """Convert historical static-only `obs_344` into `obs_386` by clustering its radar into static slots."""
    obs = np.asarray(obs_344, dtype=np.float32)
    pts = extract_radar_points(obs)
    if len(pts) == 0:
        return np.concatenate([obs, np.zeros(DYNAMIC_FEAT_DIM, dtype=np.float32)], axis=0)

    path_xy = obs[244:344].reshape(PATH_POINTS, 2).astype(np.float64) * PATH_SCALE_M
    speed = max(0.0, float(obs[2]) * SPEED_SCALE_MPS)

    # Simple greedy clustering of radar points into static objects (radius 1.1 m)
    used = np.zeros(len(pts), dtype=bool)
    slots: List[TrackedSlot] = []
    tid = 1
    order = np.argsort(np.linalg.norm(pts, axis=1))
    for idx in order:
        if used[idx]:
            continue
        p0 = pts[idx]
        d = np.linalg.norm(pts - p0[None, :], axis=1)
        grp = (~used) & (d <= 1.2)
        used |= grp
        c = pts[grp].mean(axis=0)
        spread = float(np.linalg.norm(pts[grp] - c[None, :], axis=1).max()) if grp.sum() > 1 else 0.45
        rad = float(np.clip(max(0.40, spread), 0.35, 1.4))
        s_rel, d_rel, _, _ = project_point_and_vel_to_path(float(c[0]), float(c[1]), 0.0, 0.0, path_xy)
        if not (-geom.left_width_m <= d_rel <= geom.right_width_m and s_rel >= -1.5):
            continue
        cpa_d, cpa_t = compute_nominal_cpa(s_rel, d_rel, 0.0, 0.0, speed)
        slots.append(
            TrackedSlot(
                track_id=tid,
                s_rel=s_rel,
                d_rel=d_rel,
                v_s=0.0,
                v_d=0.0,
                radius=rad,
                moving_conf=0.0,
                cpa_dist=cpa_d,
                cpa_time=cpa_t,
                right_rfu=float(c[0]),
                fwd_rfu=float(c[1]),
                speed_world=0.0,
            )
        )
        tid += 1

    slots.sort(key=lambda x: (x.cpa_dist, max(0.0, x.s_rel)))
    dyn_42 = encode_dynamic_slots(slots[:MAX_TRACK_SLOTS])
    return np.concatenate([obs, dyn_42], axis=0)


def load_real_1115_episodes(
    real_runs_root: str = "/home/aaa/data/real_car/1115/real_runs",
) -> Tuple[List[Dict], List[Dict]]:
    """Load real 1115 episodes with strict episode-level train/test split (34 train, 11 test)."""
    root = Path(real_runs_root)
    groups = [
        ("demos/R1", 6),
        ("evaluation/R1", 3),
        ("online/R2", 1),
        ("online/R4", 1),
    ]
    train_eps: List[Dict] = []
    test_eps: List[Dict] = []
    for rel, n_test in groups:
        ep_files = sorted(glob.glob(str(root / rel / "episode_*" / "steps.npz")))
        split_idx = max(1, len(ep_files) - n_test)
        for idx, fp in enumerate(ep_files):
            with np.load(fp, allow_pickle=False) as d:
                obs = np.asarray(d["observation"], dtype=np.float32)
                if obs.ndim != 2 or obs.shape[1] != BASE_OBS_DIM or len(obs) < 10:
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


def load_real_1124_path_templates(
    logs_root: str = "/home/aaa/data/real_car/1124_recovered/1124/field_logs",
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract real 2026-11-24 Kaiyi straight-track & mid-bypass `obs_344` frames for realism."""
    straight_paths: List[np.ndarray] = []
    mid_bypass_obs: List[np.ndarray] = []
    root = Path(logs_root)
    for run_name in (
        "20261124_224552_old_flow_live",
        "20261124_225908_rbflow_live",
        "20261124_230737_rbflow_live",
    ):
        fp = root / run_name / "frames.jsonl"
        if not fp.exists():
            continue
        with fp.open() as fh:
            for idx, line in enumerate(fh):
                rec = json.loads(line)
                obs = np.asarray(rec["obs_344"], dtype=np.float32)
                if len(obs) != BASE_OBS_DIM:
                    continue
                path_xy = obs[244:344].reshape(PATH_POINTS, 2) * PATH_SCALE_M
                edist = float(obs[1] * 5.0)
                if abs(edist) < 0.25 and idx % 5 == 0:
                    straight_paths.append(path_xy.astype(np.float32))
                if edist < -0.25 and rec.get("d_min_m", 50.0) < 12.0:
                    mid_bypass_obs.append(obs)
    return straight_paths, mid_bypass_obs
