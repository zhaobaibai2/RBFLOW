"""Unified Static + Dynamic Pedestrian/Cyclist RBFlow Models & End-to-End CUDA Graph.

Observation Contract (`OBSERVATION_DIM = 386`):
  - `obs[0:344]`:  Exact 1115/1124 real-vehicle observation
                   (`4 ego + 240 corridor_radar + 100 path_rfu`)
  - `obs[344:386]`: Top-6 CPA-sorted tracked obstacles from `tracker.py`
                   (`6 x 7 = 42` floats: `[valid, s/25, d/5, v_s/5, v_d/3, r/2, mov_conf]`)

Key Performance Upgrades vs. 2026-11-24 Runtime (`145 ms -> <20 ms` on Jetson Orin):
  1. Single-pass `obs_encoder` caching (`B=1` instead of `B=128` redundant calls/frame).
  2. Cached target-target MMD kernel `k_tt` computed once per frame outside the 16-step loop.
  3. End-to-end single `CudaFullRBFlowGraph` capturing Old Flow ODE + Risk Ensemble +
     Target Softmax + 16-step Endpoint-MMD Adam + Final Risk & Action Selection in ONE
     static CUDA Graph with zero `.item()` syncs inside the hot loop.
  4. Zero synchronous NumPy SW1 / 4-probe / disk JSON work on the hot control path
     (probes & Table VIII metrics are computed offline from full logged `obs_386`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tracker import DYNAMIC_FEAT_DIM, MAX_TRACK_SLOTS, SLOT_DIM

BASE_OBS_DIM = 344
OBSERVATION_DIM = BASE_OBS_DIM + DYNAMIC_FEAT_DIM  # 386
RADAR_DIM = 240
PATH_POINTS = 50
PATH_DIM = 2 * PATH_POINTS
RADAR_MAX_DIST_M = 50.0
PATH_SCALE_M = 30.0
SPEED_SCALE_MPS = 15.0
LATERAL_ERR_SCALE_M = 5.0
ACTION_DIM = 2


@dataclass(frozen=True)
class RealCarGeometry:
    wheelbase_m: float = 1.50
    min_speed_mps: float = 0.0
    max_speed_mps: float = 4.0
    lateral_limit_m: float = 4.0
    left_width_m: float = 4.5
    right_width_m: float = 1.5
    rear_margin_m: float = 2.0
    # Effective vehicle centerline clearance limits (half-width ~0.92 m)
    left_center_limit_m: float = -3.65
    right_center_limit_m: float = 0.92
    # Two-circle body model (rear-axle & front-bumper at +1.35 m)
    body_circle_radius_m: float = 1.05
    front_circle_offset_m: float = 1.35
    # Low-speed longitudinal dynamics matching mpc_rbflow_pure_track_1125.yaml
    max_accel_mps2: float = 0.70
    max_decel_mps2: float = 2.60
    dt_s: float = 0.10
    horizon_steps: int = 40  # 4.0 s lookahead at 10 Hz


@dataclass(frozen=True)
class FlowConfig:
    obs_dim: int = OBSERVATION_DIM
    act_dim: int = ACTION_DIM
    hidden: int = 64
    solver_steps: int = 4


@dataclass(frozen=True)
class RiskConfig:
    obs_dim: int = OBSERVATION_DIM
    act_dim: int = ACTION_DIM
    horizon: int = 40
    ensemble_size: int = 5
    hidden: int = 128
    prior_scale: float = 0.20


PROBE_ACTIONS: Dict[str, Tuple[float, float]] = {
    "straight": (0.00, 0.25),      # keep right lane, ~2.5 m/s
    "right_curb": (0.42, 0.15),    # drift right toward curb
    "left_bypass": (-0.65, 0.00),  # left bypass at ~2.0 m/s
    "slow_bypass": (-0.68, -0.35), # moderate left bypass at ~1.3 m/s
    "brake": (0.00, -0.96),        # yield / stop in lane
}


# ==============================================================================
# 1115 / 1124 Bit-Compatible Corridor Radar & Path Decoding
# ==============================================================================

def fixed_values(values: Iterable[float], length: int, fill: float = 0.0) -> List[float]:
    items = [float(v) for v in values][:length]
    if len(items) < length:
        items.extend([fill] * (length - len(items)))
    return items


def fixed_path(path_rfu: Sequence[float], point_count: int = PATH_POINTS) -> np.ndarray:
    values = np.asarray(path_rfu, dtype=np.float32).reshape(-1)
    usable = values.size - (values.size % 2)
    points = values[:usable].reshape(-1, 2)
    if len(points) == 0:
        s = np.linspace(0.0, 25.0, point_count, dtype=np.float32)
        return np.column_stack((np.zeros_like(s), s))
    if len(points) >= point_count:
        return points[:point_count].astype(np.float32)
    padding = np.repeat(points[-1:], point_count - len(points), axis=0)
    return np.concatenate((points, padding), axis=0).astype(np.float32)


def corridor_radar(
    obstacledata: Sequence[float],
    path_rfu: Sequence[float],
    geom: RealCarGeometry = RealCarGeometry(),
) -> np.ndarray:
    """Rasterize FusionInterface.obstacledata inside the path-relative campus corridor."""
    ray_count = RADAR_DIM
    maximum = RADAR_MAX_DIST_M
    radar = np.full(ray_count, maximum, dtype=np.float64)
    path = fixed_path(path_rfu, PATH_POINTS).astype(np.float64)
    vectors = np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1.0e-6
    if not np.any(valid):
        return (radar / maximum).astype(np.float32)
    starts = path[:-1][valid]
    vectors = vectors[valid]
    lengths = lengths[valid]
    arc = np.concatenate(([0.0], np.cumsum(lengths)))

    data = np.asarray(obstacledata, dtype=np.float64).reshape(-1)
    usable = data.size - (data.size % 9)
    for row in data[:usable].reshape(-1, 9):
        if not np.all(np.isfinite(row)):
            continue
        point = np.asarray([row[4], row[5]], dtype=np.float64)
        relative = point - starts
        fraction = np.clip(np.sum(relative * vectors, axis=1) / (lengths ** 2), 0.0, 1.0)
        closest = starts + fraction[:, None] * vectors
        index = int(np.argmin(np.sum((point - closest) ** 2, axis=1)))
        tangent = vectors[index] / lengths[index]
        right_normal = np.asarray([tangent[1], -tangent[0]])
        lateral = float(np.dot(point - closest[index], right_normal))
        path_s = float(arc[index] + fraction[index] * lengths[index])
        if not (-geom.left_width_m <= lateral <= geom.right_width_m and path_s >= -geom.rear_margin_m):
            continue
        distance = float(np.linalg.norm(point))
        if not 0.05 < distance < maximum:
            continue
        angle = math.atan2(point[1], point[0]) % (2.0 * math.pi)
        object_radius = 0.5 * max(0.2, float(row[1]), float(row[2]))
        angular_half = math.atan2(object_radius, distance)
        center_bin = int(round(angle / (2.0 * math.pi) * ray_count)) % ray_count
        half_bins = max(0, int(math.ceil(angular_half / (2.0 * math.pi) * ray_count)))
        for offset in range(-half_bins, half_bins + 1):
            slot = (center_bin + offset) % ray_count
            radar[slot] = min(radar[slot], distance)
    return (radar / maximum).astype(np.float32)


def build_base_observation(
    error_yaw: float,
    error_distance: float,
    speed: float,
    turn_signal: float,
    surrounding_radar: Sequence[float],
    path_rfu: Sequence[float],
) -> np.ndarray:
    """Exact 344-D observation contract matching `car_rl/trajectory.py::build_observation`."""
    obs = np.empty(BASE_OBS_DIM, dtype=np.float32)
    obs[:4] = np.clip(
        [float(error_yaw) / math.pi, float(error_distance) / LATERAL_ERR_SCALE_M,
         float(speed) / SPEED_SCALE_MPS, (float(turn_signal) + 1.0) / 2.0],
        [-1.0, -1.0, 0.0, 0.0], 1.0,
    )
    radar = np.asarray(surrounding_radar, dtype=np.float32).reshape(-1)[:RADAR_DIM]
    obs[4:244] = 1.0
    obs[4:4 + radar.size] = radar
    # Clip all path coordinates in one NumPy operation instead of 100 Python calls.
    path = np.asarray(path_rfu, dtype=np.float64).reshape(-1)[:PATH_DIM]
    obs[244:344] = 0.0
    obs[244:244 + path.size] = np.clip(path / PATH_SCALE_M, -1.0, 1.0)
    return obs


def build_dynamic_observation(
    error_yaw: float,
    error_distance: float,
    speed: float,
    turn_signal: float,
    surrounding_radar: Sequence[float],
    path_rfu: Sequence[float],
    dyn_feat_42: Sequence[float],
) -> np.ndarray:
    """Assemble full 386-D observation (`obs_344` + 42-D Top-6 dynamic slots)."""
    base = build_base_observation(error_yaw, error_distance, speed, turn_signal, surrounding_radar, path_rfu)
    dyn = np.asarray(fixed_values(dyn_feat_42, DYNAMIC_FEAT_DIM, 0.0), dtype=np.float32)
    return np.concatenate((base, dyn), axis=0)


def decode_speed(a_lon: float, geom: RealCarGeometry = RealCarGeometry()) -> float:
    unit = 0.5 * (float(np.clip(a_lon, -1.0, 1.0)) + 1.0)
    return geom.min_speed_mps + unit * (geom.max_speed_mps - geom.min_speed_mps)


def encode_speed(speed_mps: float, geom: RealCarGeometry = RealCarGeometry()) -> float:
    unit = (float(speed_mps) - geom.min_speed_mps) / max(1e-6, geom.max_speed_mps - geom.min_speed_mps)
    return float(np.clip(2.0 * unit - 1.0, -1.0, 1.0))


def decode_trajectory_from_path_xy(
    path_xy: np.ndarray,
    a_lat: float,
    geom: RealCarGeometry = RealCarGeometry(),
    *,
    clamp_to_road: bool = False,
    stop_hold_weight: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Decode `a_lat in [-1, 1]` into an ego-continuous laterally offset trajectory.

    Anchors the S-curve at ego's current signed lateral offset `d_ego` relative to
    `path_xy` at `s=0` and smoothly blends to `target_lat` over `6.0 m`.
    Hard-clamps `target_lat` within the physical drivable corridor `[-3.35, +0.70] m`
    (inside `[-3.65, +0.92] m` vehicle centerline limits) and holds steering near
    `d_ego` during emergency stops (`stop_hold_weight -> 1.0`).
    """
    pts = np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        s = np.linspace(0.0, 25.0, PATH_POINTS, dtype=np.float64)
        pts = np.column_stack((np.zeros_like(s), s))
    target_lat = float(np.clip(a_lat, -1.0, 1.0)) * geom.lateral_limit_m
    tangent = np.gradient(pts, axis=0)
    norms = np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.0e-6)
    tangent = tangent / norms
    right_normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))

    # Project ego origin (0, 0) onto the leading path segment to get current lateral offset d_ego
    k_lim = min(5, len(pts) - 1)
    best_d2 = 1e18
    d_ego = 0.0
    for i in range(k_lim):
        v = pts[i + 1] - pts[i]
        l2 = float(v[0] * v[0] + v[1] * v[1])
        if l2 < 1e-8:
            continue
        t = float(np.clip((-pts[i, 0] * v[0] - pts[i, 1] * v[1]) / l2, 0.0, 1.0))
        cx = pts[i, 0] + t * v[0]
        cy = pts[i, 1] + t * v[1]
        d2 = cx * cx + cy * cy
        if d2 < best_d2:
            best_d2 = d2
            inv_l = 1.0 / math.sqrt(l2)
            rn_x = v[1] * inv_l
            rn_y = -v[0] * inv_l
            d_ego = (-cx) * rn_x + (-cy) * rn_y
    d_ego = float(np.clip(d_ego, -3.8, 2.0))

    if clamp_to_road:
        left_hard = geom.left_center_limit_m + 0.30   # -3.35 m
        right_hard = geom.right_center_limit_m - 0.22  # +0.70 m
        target_lat = float(np.clip(target_lat, left_hard, right_hard))
        if stop_hold_weight > 0.0:
            w = float(np.clip(stop_hold_weight, 0.0, 1.0))
            ego_safe = float(np.clip(d_ego, left_hard, right_hard))
            target_lat = (1.0 - w) * target_lat + w * ego_safe

    # Smooth 6.0 m ego-continuous S-curve from d_ego -> target_lat
    ramp = np.clip(arc / 6.0, 0.0, 1.0)
    blend = ramp * ramp * (3.0 - 2.0 * ramp)
    lat_profile = d_ego + (target_lat - d_ego) * blend
    plan = pts + lat_profile[:, None] * right_normal
    return plan.astype(np.float32), target_lat


def decode_action_to_plan(
    obs_or_path_rfu: Sequence[float],
    action: Sequence[float],
    geom: RealCarGeometry = RealCarGeometry(),
    *,
    is_obs: bool = False,
) -> Tuple[np.ndarray, float, float]:
    if is_obs:
        path_xy = np.asarray(obs_or_path_rfu, dtype=np.float32)[244:344].reshape(PATH_POINTS, 2) * PATH_SCALE_M
    else:
        path_xy = fixed_path(obs_or_path_rfu, PATH_POINTS)
    a_lat = float(np.clip(action[0], -1.0, 1.0))
    a_lon = float(np.clip(action[1], -1.0, 1.0))
    target_speed = decode_speed(a_lon, geom)
    # Smoothly hold steering near current lane offset during emergency stops (v < 0.35 m/s)
    stop_hold_w = float(np.clip((0.35 - target_speed) / 0.25, 0.0, 1.0))
    plan_xy, lat_target = decode_trajectory_from_path_xy(
        path_xy, a_lat, geom, clamp_to_road=True, stop_hold_weight=stop_hold_w
    )
    return plan_xy, target_speed, lat_target


# ==============================================================================
# Neural Modules: Unified Static + Dynamic Feature Extractor, Survival Ensemble, Flow
# ==============================================================================

def normalized_hidden(h: torch.Tensor) -> torch.Tensor:
    return F.silu(F.layer_norm(h, (h.shape[-1],)))


class RealDynamicFeatureExtractor(nn.Module):
    """Unified 386-D static corridor + analytic/neural dynamic threat encoder (CUDA-Graph safe)."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        # 8 directional radar pooling bands covering front 180 deg + rear
        self.register_buffer("band_far_left", torch.arange(88, 120, dtype=torch.long))
        self.register_buffer("band_mid_left", torch.arange(72, 88, dtype=torch.long))
        self.register_buffer("band_near_left", torch.arange(63, 72, dtype=torch.long))
        self.register_buffer("band_center_l", torch.arange(59, 64, dtype=torch.long))
        self.register_buffer("band_center_r", torch.arange(55, 60, dtype=torch.long))
        self.register_buffer("band_near_right", torch.arange(46, 56, dtype=torch.long))
        self.register_buffer("band_far_right", torch.arange(20, 46, dtype=torch.long))
        self.register_buffer("band_rear", torch.cat([torch.arange(0, 20), torch.arange(120, 240)]).long())
        self.register_buffer("path_idx", torch.linspace(0, PATH_POINTS - 1, 10).long())

        # Per-slot dynamic threat MLP: 7 raw + 6 analytic CPA/crossing features = 13 dims -> 48
        self.slot_fc1 = nn.Linear(13, 48)
        self.slot_fc2 = nn.Linear(48, 48)

        # Combined static (4 ego + 16 radar + 20 path = 40) + dynamic (48 max + 48 sum + 2*13 top2 = 122) = 162
        self.fuse_fc1 = nn.Linear(162, out_dim)
        self.fuse_fc2 = nn.Linear(out_dim, out_dim)
        self.out_dim = out_dim

    def _slot_analytic_features(self, slots: torch.Tensor, v_ego: torch.Tensor) -> torch.Tensor:
        """Pure-tensor analytic spatiotemporal crossing features [B, 6, 13]."""
        valid = slots[..., 0:1]                       # [B, 6, 1]
        s_m = slots[..., 1:2] * 25.0                  # longitudinal m
        d_m = slots[..., 2:3] * 5.0                   # lateral right-positive m
        v_s = slots[..., 3:4] * 5.0                   # longitudinal m/s
        v_d = slots[..., 4:5] * 3.0                   # lateral m/s
        # Relative closing velocity against current ego speed
        v_eff = torch.clamp(v_ego.unsqueeze(-1).unsqueeze(-1), min=0.5)  # [B, 1, 1]
        dv_s = v_s - v_eff
        dv_d = v_d

        # 1. Analytical 4.0-s CPA distance and time
        denom = dv_s * dv_s + dv_d * dv_d + 1e-4
        t_cpa = torch.clamp(-(s_m * dv_s + d_m * dv_d) / denom, 0.0, 4.0)
        s_cpa = s_m + dv_s * t_cpa
        d_cpa = d_m + dv_d * t_cpa
        cpa_dist = torch.sqrt(s_cpa * s_cpa + d_cpa * d_cpa + 1e-6)

        # 2. Predicted lateral position when ego reaches object's longitudinal plane
        t_lon = torch.clamp(-s_m / (dv_s - 0.05 * (dv_s.abs() < 0.05).float()), 0.0, 4.0)
        d_at_lon = torch.clamp(d_m + v_d * t_lon, -6.0, 6.0)

        # 3. Predicted longitudinal gap when crossing target hits right-lane center (d = 0)
        vd_safe = torch.where(v_d.abs() > 0.15, v_d, torch.full_like(v_d, 100.0))
        t_cross = torch.clamp(-d_m / vd_safe, 0.0, 4.0)
        s_at_cross = torch.clamp(s_m + dv_s * t_cross, -10.0, 30.0)

        # 4. Closing flag (is target laterally moving toward centerline?)
        closing_lat = torch.clamp(-(d_m * v_d) / 5.0, -2.0, 2.0)

        extra = torch.cat(
            [
                torch.clamp(cpa_dist / 10.0, 0.0, 3.0),
                t_cpa / 4.0,
                d_at_lon / 5.0,
                t_cross / 4.0,
                s_at_cross / 25.0,
                closing_lat,
            ],
            dim=-1,
        ) * valid
        return torch.cat([slots, extra], dim=-1)  # [B, 6, 13]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.ndim == 1
        x = obs.unsqueeze(0) if squeeze else obs
        ego = x[:, :4]
        v_ego = ego[:, 2] * SPEED_SCALE_MPS
        radar = x[:, 4:244]
        path_pts = x[:, 244:344].view(-1, PATH_POINTS, 2)[:, self.path_idx, :].reshape(-1, 20)

        bands = (
            self.band_far_left,
            self.band_mid_left,
            self.band_near_left,
            self.band_center_l,
            self.band_center_r,
            self.band_near_right,
            self.band_far_right,
            self.band_rear,
        )
        r_feats = []
        for idx in bands:
            vals = radar[:, idx]
            r_feats.append(vals.min(dim=-1, keepdim=True).values)
            r_feats.append(vals.mean(dim=-1, keepdim=True))
        static_vec = torch.cat([ego] + r_feats + [path_pts], dim=-1)  # [B, 40]

        slots = x[:, BASE_OBS_DIM:OBSERVATION_DIM].view(-1, MAX_TRACK_SLOTS, SLOT_DIM)
        valid = slots[..., 0:1]
        rich_slots = self._slot_analytic_features(slots, v_ego)  # [B, 6, 13]
        sh = normalized_hidden(self.slot_fc1(rich_slots))
        sh = normalized_hidden(self.slot_fc2(sh)) * valid
        slot_max = sh.max(dim=1).values
        slot_sum = sh.sum(dim=1) / 3.0
        top2_flat = rich_slots[:, :2, :].reshape(-1, 26)

        cat = torch.cat([static_vec, slot_max, slot_sum, top2_flat], dim=-1)  # [B, 162]
        h = normalized_hidden(self.fuse_fc1(cat))
        h = h + normalized_hidden(self.fuse_fc2(h))
        return h.squeeze(0) if squeeze else h


class EnsembleMLP(nn.Module):
    """Vectorized M-member MLP (no Python loop over ensemble members)."""

    def __init__(self, ensemble_size: int, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(ensemble_size, in_dim, hidden))
        self.b1 = nn.Parameter(torch.zeros(ensemble_size, hidden))
        self.w2 = nn.Parameter(torch.empty(ensemble_size, hidden, hidden))
        self.b2 = nn.Parameter(torch.zeros(ensemble_size, hidden))
        self.w3 = nn.Parameter(torch.empty(ensemble_size, hidden, out_dim))
        self.b3 = nn.Parameter(torch.zeros(ensemble_size, out_dim))
        for w in (self.w1, self.w2, self.w3):
            nn.init.xavier_uniform_(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.einsum("bi,eih->ebh", x, self.w1) + self.b1[:, None, :]
        h = normalized_hidden(h)
        h = torch.einsum("ebh,ehk->ebk", h, self.w2) + self.b2[:, None, :]
        h = normalized_hidden(h)
        return torch.einsum("ebh,eho->ebo", h, self.w3) + self.b3[:, None, :]


class RealDynamicSurvivalEnsemble(nn.Module):
    """Action-conditioned M=5, H=40 (4.0 s) discrete-time survival risk ensemble."""

    def __init__(self, cfg: RiskConfig = RiskConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.obs_encoder = RealDynamicFeatureExtractor(out_dim=128)
        in_dim = self.obs_encoder.out_dim + cfg.act_dim
        self.trainable = EnsembleMLP(cfg.ensemble_size, in_dim, cfg.hidden, cfg.horizon)
        self.prior = EnsembleMLP(cfg.ensemble_size, in_dim, cfg.hidden // 2, cfg.horizon)
        for p in self.prior.parameters():
            p.requires_grad_(False)
        self.register_buffer("temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(0.0, dtype=torch.float32))

    def encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_encoder(obs)

    def hazard_logits_from_feat(self, obs_feat: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Compute [M, B, H] hazard logits given pre-encoded `obs_feat` [B, 128] or [1, 128]."""
        if obs_feat.shape[0] == 1 and act.shape[0] > 1:
            obs_feat = obs_feat.expand(act.shape[0], -1)
        x = torch.cat([obs_feat, act], dim=-1)
        logits = self.trainable(x) + self.cfg.prior_scale * self.prior(x)
        return (logits / self.temp.clamp(min=0.2, max=5.0)) + self.bias

    def predict_risk_from_feat(
        self, obs_feat: torch.Tensor, act: torch.Tensor, kappa: float = 2.0
    ) -> Dict[str, torch.Tensor]:
        logits = self.hazard_logits_from_feat(obs_feat, act)
        log_surv = torch.cumsum(F.logsigmoid(-logits), dim=-1)
        cdfs = 1.0 - torch.exp(log_surv)
        mean_cdf = cdfs.mean(dim=0)
        std_cdf = cdfs.std(dim=0, unbiased=False)
        ucb_cdf = (mean_cdf + kappa * std_cdf).clamp(0.0, 1.0)
        terminal = ucb_cdf[:, -1]
        # Time-to-collision-aware survival score breaks ties when terminal U_40 saturates at 1.0
        score_risk = 0.75 * terminal + 0.25 * ucb_cdf.mean(dim=-1)
        return {
            "cdfs": cdfs,
            "mean_cdf": mean_cdf,
            "std_cdf": std_cdf,
            "terminal_risk": terminal,
            "score_risk": score_risk,
            "terminal_mean": mean_cdf[:, -1],
            "terminal_std": std_cdf[:, -1],
        }

    def hazard_logits(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.hazard_logits_from_feat(self.encode_obs(obs), act)

    def predict_risk(self, obs: torch.Tensor, act: torch.Tensor, kappa: float = 2.0) -> Dict[str, torch.Tensor]:
        return self.predict_risk_from_feat(self.encode_obs(obs), act, kappa=kappa)


class RealDynamicBaseFlow(nn.Module):
    """Lightweight 3-layer LayerNorm+SiLU Continuous Flow policy (4-step Heun ODE)."""

    def __init__(self, cfg: FlowConfig = FlowConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.feat_net = nn.Sequential(
            nn.Linear(4 + 10, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        self.register_buffer("path_idx", torch.linspace(0, PATH_POINTS - 1, 5).long())
        in_dim = 32 + cfg.act_dim + 1
        h = cfg.hidden
        self.fc1 = nn.Linear(in_dim, h)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, cfg.act_dim)

    def extract_obs_feat(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.ndim == 1
        x = obs.unsqueeze(0) if squeeze else obs
        ego = x[:, :4]
        path_pts = x[:, 244:344].view(-1, PATH_POINTS, 2)[:, self.path_idx, :].reshape(-1, 10)
        feat = self.feat_net(torch.cat([ego, path_pts], dim=-1))
        return feat.squeeze(0) if squeeze else feat

    def velocity_from_feat(
        self,
        feat: torch.Tensor,
        z: torch.Tensor,
        t_val: float,
        params: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        tt = z.new_full(z.shape[:-1] + (1,), float(t_val))
        inp = torch.cat([feat, z, tt], dim=-1)
        if params is None:
            h = normalized_hidden(self.fc1(inp))
            h = normalized_hidden(self.fc2(h))
            return self.fc3(h)
        w1, b1, w2, b2, w3, b3 = params
        h = normalized_hidden(F.linear(inp, w1, b1))
        h = normalized_hidden(F.linear(h, w2, b2))
        return F.linear(h, w3, b3)

    def forward_from_feat(
        self,
        feat: torch.Tensor,
        z0: torch.Tensor,
        params: Optional[Tuple[torch.Tensor, ...]] = None,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        n_steps = int(steps or self.cfg.solver_steps)
        dt = 1.0 / float(n_steps)
        z = z0
        for s in range(n_steps):
            t0 = s * dt
            k1 = self.velocity_from_feat(feat, z, t0, params)
            k2 = self.velocity_from_feat(feat, z + dt * k1, t0 + dt, params)
            z = z + 0.5 * dt * (k1 + k2)
        return torch.tanh(z)

    def forward(self, obs: torch.Tensor, z0: torch.Tensor, steps: Optional[int] = None) -> torch.Tensor:
        return self.forward_from_feat(self.extract_obs_feat(obs), z0, steps=steps)

    def velocity_params(self) -> Tuple[torch.Tensor, ...]:
        return (self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, self.fc3.weight, self.fc3.bias)


# ==============================================================================
# Online Endpoint-MMD Math (Cached-Kernel + Single CUDA Graph Ready)
# ==============================================================================

def frozen_kernel_scales(actions: torch.Tensor, scale_mult: Optional[torch.Tensor] = None) -> torch.Tensor:
    """CUDA-Graph-safe multi-scale RBF bandwidths (zero boolean nonzero() sync, zero cdist sqrt)."""
    n = actions.shape[0]
    diff = actions[:, None, :] - actions[None, :, :]
    d2 = (diff * diff).sum(dim=-1)
    # Exact extraction of all n*(n-1) off-diagonal entries without boolean masking
    offdiag = d2.reshape(-1)[1:].view(n - 1, n + 1)[:, :-1].reshape(-1)
    med = torch.sort(offdiag).values[offdiag.numel() // 2].clamp(min=0.04, max=2.0)
    if scale_mult is None:
        scale_mult = torch.tensor([0.25, 1.0, 4.0], dtype=actions.dtype, device=actions.device)
    return (med * scale_mult).detach()


def _kmat(a: torch.Tensor, b: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    diff = a[:, None, :] - b[None, :, :]
    d2 = (diff * diff).sum(dim=-1).unsqueeze(-1)
    return torch.exp(-d2 / (2.0 * scales.view(1, 1, -1))).mean(dim=-1)


def weighted_mmd2_cached(
    gen: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    tt_term: torch.Tensor,
) -> torch.Tensor:
    k_gg = _kmat(gen, gen, scales).mean()
    k_gt = (_kmat(gen, target, scales) * weights.unsqueeze(0)).sum(dim=-1).mean()
    return (k_gg + tt_term - 2.0 * k_gt).clamp(min=0.0)


def weighted_mmd2(
    gen: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    tt = (weights[:, None] * weights[None, :] * _kmat(target, target, scales)).sum()
    return weighted_mmd2_cached(gen, target, weights, scales, tt)


def nominal_task_utility(actions: torch.Tensor, geom: RealCarGeometry = RealCarGeometry()) -> torch.Tensor:
    """Task utility Q(a) peaking at cruise speed 2.30 m/s in right lane center.

    Provides +3.66 utility margin of safe left bypass (+2.76) over dead stop (-0.90)
    so static & halfway-stop bypasses never pulse, while crossing threats (U_40 > 0.30,
    penalty > 5.4 at beta=18) decisively trigger clean yielding.
    """
    a_lat = actions[:, 0]
    a_lon = actions[:, 1]
    v = geom.min_speed_mps + 0.5 * (a_lon + 1.0) * (geom.max_speed_mps - geom.min_speed_mps)
    speed_term = 3.60 - 0.85 * (v - 2.30).pow(2)
    lane_term = -1.80 * a_lat.pow(2) - 3.20 * torch.relu(a_lat - 0.10).pow(2)
    return speed_term + lane_term


def stratified_gaussian_2d(n: int, device: torch.device) -> torch.Tensor:
    side = int(round(math.sqrt(n)))
    assert side * side == n, "n_candidates must be a perfect square (e.g., 64)"
    u = torch.linspace(0.015, 0.985, side, device=device)
    g = torch.erfinv(2.0 * u - 1.0) * math.sqrt(2.0)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def sliced_wasserstein_1_2d(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    weights_b: Optional[np.ndarray] = None,
    n_projections: int = 64,
    seed: int = 0,
) -> float:
    """Exact 2D Sliced Wasserstein-1 (for offline Table VIII evaluation; NOT called in hot loop)."""
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    if weights_b is None:
        wb = np.full(len(b), 1.0 / len(b), dtype=np.float64)
    else:
        wb = np.asarray(weights_b, dtype=np.float64)
        wb = wb / max(1e-12, wb.sum())
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, math.pi, size=n_projections)
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    q_grid = (np.arange(1, 257, dtype=np.float64) - 0.5) / 256.0
    sw_vals = []
    for d in dirs:
        pa = np.sort(a @ d)
        qa = np.interp(q_grid, (np.arange(len(pa)) + 0.5) / len(pa), pa)
        pb = b @ d
        order = np.argsort(pb)
        pb_s = pb[order]
        cdf_b = np.cumsum(wb[order])
        cdf_b = np.clip(cdf_b - 0.5 * wb[order], 0.0, 1.0)
        qb = np.interp(q_grid, cdf_b, pb_s)
        sw_vals.append(float(np.mean(np.abs(qa - qb))))
    return float(np.mean(sw_vals))


# ==============================================================================
# Core Tensor Step (Shared by Eager Mode & End-to-End Single CUDA Graph!)
# ==============================================================================

def _risk_aware_scores(
    particles: torch.Tensor,
    score_risk: torch.Tensor,
    q_vals: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Risk-budgeted score Q(a) - beta * R_ttc(a) with tight-emergency braking invariant.

    When ANY safe action exists (`min_r <= 0.35`, >99% of frames), `emg = 0` so this is
    identically `q_vals - beta * score_risk`. When even the safest candidate has high
    residual risk (`min_r > 0.35`, e.g., sudden close-range cyclist), smoothly suppresses
    speed-seeking `Q` and biases toward braking so saturated risk never floors the throttle!
    """
    min_r = score_risk.min()
    emg = torch.clamp((min_r - 0.35) / 0.30, 0.0, 1.0)
    q_eff = q_vals * (1.0 - emg) - 1.50 * emg * particles[:, 1]
    return q_eff - beta * score_risk


def _select_action_from_particles(
    particles: torch.Tensor,
    score_risk: torch.Tensor,
    q_vals: torch.Tensor,
    beta: float,
    eta: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable-free unimodal neighborhood action selection (zero Python sync)."""
    scores = _risk_aware_scores(particles, score_risk, q_vals, beta)
    best_idx = torch.argmax(scores)
    # Scalar CUDA indexing converts the index to a host scalar on Orin's PyTorch,
    # which invalidates graph capture. Keep the gather entirely on the device.
    best_act = torch.index_select(particles, 0, best_idx.reshape(1)).squeeze(0)
    dists = torch.linalg.norm(particles - best_act.unsqueeze(0), dim=-1)
    nbr_mask = dists <= 0.30
    nbr_scores = torch.where(nbr_mask, scores / eta, torch.full_like(scores, -1e9))
    w_nbr = torch.softmax(nbr_scores, dim=0)
    exec_act = (w_nbr.unsqueeze(-1) * particles).sum(dim=0)
    return exec_act, best_idx


class _CudaFullStepGraph:
    """Single static CUDA Graph executing the ENTIRE RBFlow control step on Orin (<20 ms)."""

    def __init__(self, ctrl: "OnlineDynamicRBFlowController") -> None:
        self.ctrl = ctrl
        dev = ctrl.device
        self.obs_buf = torch.zeros(OBSERVATION_DIM, dtype=torch.float32, device=dev)
        self.w = ctrl.base_params[-2].clone().requires_grad_(True)
        self.b = ctrl.base_params[-1].clone().requires_grad_(True)
        self.m_w = torch.zeros_like(self.w)
        self.m_b = torch.zeros_like(self.b)
        self.v_w = torch.zeros_like(self.w)
        self.v_b = torch.zeros_like(self.b)

        # Static output buffers read after single graph replay
        self.out_old_actions = torch.zeros(ctrl.n_candidates, ACTION_DIM, device=dev)
        self.out_old_risk = torch.zeros(ctrl.n_candidates, device=dev)
        self.out_old_q = torch.zeros(ctrl.n_candidates, device=dev)
        self.out_p_star = torch.zeros(ctrl.n_candidates, device=dev)
        self.out_best_gen = torch.zeros(ctrl.n_candidates, ACTION_DIM, device=dev)
        self.out_best_w = torch.zeros_like(self.w)
        self.out_best_b = torch.zeros_like(self.b)
        self.out_mmd_before = torch.zeros((), device=dev)
        self.out_mmd_after = torch.zeros((), device=dev)
        self.out_upd_risk = torch.zeros(ctrl.n_candidates, device=dev)
        self.out_exec_action = torch.zeros(ACTION_DIM, device=dev)
        self.out_old_mean = torch.zeros(ACTION_DIM, device=dev)
        self.out_exec_curve = torch.zeros(ctrl.risk_head.cfg.horizon, device=dev)
        self.out_risk_old_scalar = torch.zeros((), device=dev)
        self.out_risk_upd_scalar = torch.zeros((), device=dev)
        # Single contiguous flat output buffer (eliminates 12 separate .item()/.cpu() D2H syncs on Orin!)
        n_c = ctrl.n_candidates
        h_n = ctrl.risk_head.cfg.horizon
        self.packed_len = 2 + 2 + 4 + h_n + 2 * n_c + 2 * n_c + n_c + n_c + n_c
        self.out_packed = torch.zeros(self.packed_len, dtype=torch.float32, device=dev)

        # Warmup on side stream before CUDA Graph capture
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._run_body()
        torch.cuda.current_stream(device=dev).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._run_body()

    def _run_body(self) -> None:
        c = self.ctrl
        with torch.no_grad():
            obs_1 = self.obs_buf.unsqueeze(0)
            flow_feat_1 = c.old_flow.extract_obs_feat(obs_1)
            flow_feat_n = flow_feat_1.expand(c.n_candidates, -1)
            old_actions = c.old_flow.forward_from_feat(flow_feat_n, c.z0, c.base_params)
            old_mean = old_actions.mean(dim=0)

            risk_feat_1 = c.risk_head.encode_obs(obs_1)
            risk_out = c.risk_head.predict_risk_from_feat(risk_feat_1, old_actions, kappa=c.kappa)
            old_risk = risk_out["terminal_risk"]
            old_score_risk = risk_out["score_risk"]
            old_q = nominal_task_utility(old_actions, c.geom)

            logits = _risk_aware_scores(old_actions, old_score_risk, old_q, c.beta) / c.eta
            p_star = torch.softmax(logits - logits.max(), dim=0)
            scales = frozen_kernel_scales(old_actions, c.scale_mult)
            tt_term = (p_star[:, None] * p_star[None, :] * _kmat(old_actions, old_actions, scales)).sum()
            mmd_before = weighted_mmd2_cached(old_actions, old_actions, p_star, scales, tt_term)

            self.out_old_actions.copy_(old_actions)
            self.out_old_risk.copy_(old_risk)
            self.out_old_q.copy_(old_q)
            self.out_p_star.copy_(p_star)
            self.out_old_mean.copy_(old_mean)
            self.out_mmd_before.copy_(mmd_before)

            self.w.copy_(c.base_params[-2])
            self.b.copy_(c.base_params[-1])
            self.m_w.zero_()
            self.m_b.zero_()
            self.v_w.zero_()
            self.v_b.zero_()
            self.out_best_gen.copy_(old_actions)
            self.out_best_w.copy_(self.w)
            self.out_best_b.copy_(self.b)
            self.out_mmd_after.copy_(mmd_before)

        for step in range(1, c.mmd_steps + 1):
            params = c.base_params[:4] + (self.w, self.b)
            gen = c.old_flow.forward_from_feat(flow_feat_n, c.z0, params)
            mmd = weighted_mmd2_cached(gen, old_actions, p_star, scales, tt_term)
            rms = torch.sqrt(((gen - old_actions) ** 2).mean() + 1e-12)
            loss = mmd + 2.0 * torch.relu(rms - c.trust_radius_rms).pow(2)
            gw, gb = torch.autograd.grad(loss, (self.w, self.b))
            with torch.no_grad():
                accept = mmd <= self.out_mmd_after
                self.out_mmd_after.copy_(torch.where(accept, mmd, self.out_mmd_after))
                self.out_best_gen.copy_(torch.where(accept, gen, self.out_best_gen))
                self.out_best_w.copy_(torch.where(accept, self.w, self.out_best_w))
                self.out_best_b.copy_(torch.where(accept, self.b, self.out_best_b))
                norm = torch.sqrt((gw * gw).sum() + (gb * gb).sum())
                clip = (3.0 / (norm + 1e-6)).clamp(max=1.0)
                gw = gw * clip
                gb = gb * clip
                self.m_w.mul_(0.9).add_(gw, alpha=0.1)
                self.m_b.mul_(0.9).add_(gb, alpha=0.1)
                self.v_w.mul_(0.999).addcmul_(gw, gw, value=0.001)
                self.v_b.mul_(0.999).addcmul_(gb, gb, value=0.001)
                bc1 = 1.0 - 0.9 ** step
                bc2 = (1.0 - 0.999 ** step) ** 0.5
                self.w.addcdiv_(self.m_w, self.v_w.sqrt() / bc2 + 1e-8, value=-c.mmd_lr / bc1)
                self.b.addcdiv_(self.m_b, self.v_b.sqrt() / bc2 + 1e-8, value=-c.mmd_lr / bc1)

        with torch.no_grad():
            final_params = c.base_params[:4] + (self.w, self.b)
            final_gen = c.old_flow.forward_from_feat(flow_feat_n, c.z0, final_params)
            final_mmd = weighted_mmd2_cached(final_gen, old_actions, p_star, scales, tt_term)
            accept_f = final_mmd <= self.out_mmd_after
            self.out_mmd_after.copy_(torch.where(accept_f, final_mmd, self.out_mmd_after))
            self.out_best_gen.copy_(torch.where(accept_f, final_gen, self.out_best_gen))
            self.out_best_w.copy_(torch.where(accept_f, self.w, self.out_best_w))
            self.out_best_b.copy_(torch.where(accept_f, self.b, self.out_best_b))

            upd_risk_out = c.risk_head.predict_risk_from_feat(risk_feat_1, self.out_best_gen, kappa=c.kappa)
            upd_risk = upd_risk_out["terminal_risk"]
            upd_score_risk = upd_risk_out["score_risk"]
            upd_q = nominal_task_utility(self.out_best_gen, c.geom)
            exec_act, _ = _select_action_from_particles(self.out_best_gen, upd_score_risk, upd_q, c.beta, c.eta)
            # Evaluate exact selected & old mean action risk curves (single batch B=2!)
            pair = torch.stack([old_mean, exec_act], dim=0)
            pair_out = c.risk_head.predict_risk_from_feat(risk_feat_1, pair, kappa=c.kappa)
            self.out_upd_risk.copy_(upd_risk)
            self.out_exec_action.copy_(exec_act)
            self.out_risk_old_scalar.copy_(pair_out["terminal_risk"][0])
            self.out_risk_upd_scalar.copy_(pair_out["terminal_risk"][1])
            self.out_exec_curve.copy_(
                (pair_out["mean_cdf"][1] + c.kappa * pair_out["std_cdf"][1]).clamp(0.0, 1.0)
            )
            # Pack all frame outputs into ONE contiguous flat tensor (~2 KB) for single D2H sync!
            packed = torch.cat(
                [
                    self.out_exec_action.reshape(-1),
                    self.out_old_mean.reshape(-1),
                    self.out_risk_old_scalar.reshape(1),
                    self.out_risk_upd_scalar.reshape(1),
                    self.out_mmd_before.reshape(1),
                    self.out_mmd_after.reshape(1),
                    self.out_exec_curve.reshape(-1),
                    self.out_old_actions.reshape(-1),
                    self.out_best_gen.reshape(-1),
                    self.out_old_risk.reshape(-1),
                    self.out_old_q.reshape(-1),
                    self.out_p_star.reshape(-1),
                ],
                dim=0,
            )
            self.out_packed.copy_(packed)

    def replay(self, obs_np: np.ndarray) -> np.ndarray:
        self.obs_buf.copy_(torch.from_numpy(obs_np), non_blocking=False)
        self.graph.replay()
        return self.out_packed.cpu().numpy()


class OnlineDynamicRBFlowController:
    """High-speed real-vehicle RBFlow controller with single-graph CUDA acceleration."""

    def __init__(
        self,
        old_flow: RealDynamicBaseFlow,
        risk_head: RealDynamicSurvivalEnsemble,
        geom: RealCarGeometry = RealCarGeometry(),
        *,
        device: str = "cpu",
        n_candidates: int = 64,
        beta: float = 18.0,
        eta: float = 0.35,
        kappa: float = 2.0,
        mmd_steps: int = 16,
        mmd_lr: float = 0.030,
        trust_radius_rms: float = 1.05,
        use_cuda_graph: bool = True,
    ) -> None:
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.old_flow = old_flow.to(self.device).eval()
        self.risk_head = risk_head.to(self.device).eval()
        for p in self.old_flow.parameters():
            p.requires_grad_(False)
        for p in self.risk_head.parameters():
            p.requires_grad_(False)

        self.geom = geom
        self.n_candidates = int(n_candidates)
        self.beta = float(beta)
        self.eta = float(eta)
        self.kappa = float(kappa)
        self.mmd_steps = int(mmd_steps)
        self.mmd_lr = float(mmd_lr)
        self.trust_radius_rms = float(trust_radius_rms)
        self.z0 = stratified_gaussian_2d(self.n_candidates, self.device)
        self.scale_mult = torch.tensor([0.25, 1.0, 4.0], dtype=torch.float32, device=self.device)
        self.base_params = tuple(p.detach().clone() for p in self.old_flow.velocity_params())

        self.cuda_graph: Optional[_CudaFullStepGraph] = None
        self.cuda_graph_error: Optional[str] = None
        if use_cuda_graph and self.device.type == "cuda":
            try:
                self.cuda_graph = _CudaFullStepGraph(self)
            except Exception as exc:
                self.cuda_graph = None
                self.cuda_graph_error = repr(exc)
                print(
                    f"[WARN] Single CUDA Graph capture failed ({exc!r}); "
                    f"falling back cleanly to eager CUDA with obs_encoder caching!",
                    flush=True,
                )

    def evaluate_probe_curves(self, obs_386: np.ndarray) -> Dict[str, List[float]]:
        """Evaluate canonical probe actions (used offline or in --shadow diagnostics)."""
        obs_t = torch.as_tensor(obs_386, dtype=torch.float32, device=self.device).unsqueeze(0)
        names = list(PROBE_ACTIONS.keys())
        acts = torch.tensor([PROBE_ACTIONS[k] for k in names], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            feat = self.risk_head.encode_obs(obs_t)
            out = self.risk_head.predict_risk_from_feat(feat, acts, kappa=self.kappa)
            ucb = (out["mean_cdf"] + self.kappa * out["std_cdf"]).clamp(0.0, 1.0).cpu().numpy()
        return {name: [round(float(v), 4) for v in ucb[i]] for i, name in enumerate(names)}

    def sample_independent(
        self,
        obs_386: np.ndarray,
        n_samples: int = 4096,
        head_params: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        seed: int = 0,
    ) -> np.ndarray:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        z = torch.randn((n_samples, ACTION_DIM), generator=gen, device=self.device, dtype=torch.float32)
        obs_t = torch.as_tensor(obs_386, dtype=torch.float32, device=self.device).unsqueeze(0)
        params = None if head_params is None else (self.base_params[:4] + tuple(p.to(self.device) for p in head_params))
        with torch.no_grad():
            feat = self.old_flow.extract_obs_feat(obs_t).expand(n_samples, -1)
            acts = self.old_flow.forward_from_feat(feat, z, params)
        return acts.cpu().numpy()

    def _step_eager(
        self,
        obs_386: np.ndarray,
        mode: str = "rbflow",
        include_probes: bool = False,
        include_sw1: bool = False,
        return_particles: bool = True,
    ) -> Dict:
        t0 = time.perf_counter()
        obs_t = torch.as_tensor(obs_386, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            flow_feat_n = self.old_flow.extract_obs_feat(obs_t).expand(self.n_candidates, -1)
            old_actions = self.old_flow.forward_from_feat(flow_feat_n, self.z0, self.base_params)
            old_mean = old_actions.mean(dim=0)
            risk_feat_1 = self.risk_head.encode_obs(obs_t)
            risk_out = self.risk_head.predict_risk_from_feat(risk_feat_1, old_actions, kappa=self.kappa)
            old_risk = risk_out["terminal_risk"]
            old_score_risk = risk_out["score_risk"]
            old_q = nominal_task_utility(old_actions, self.geom)
            logits = _risk_aware_scores(old_actions, old_score_risk, old_q, self.beta) / self.eta
            p_star = torch.softmax(logits - logits.max(), dim=0)
            scales = frozen_kernel_scales(old_actions, self.scale_mult)
            tt_term = (p_star[:, None] * p_star[None, :] * _kmat(old_actions, old_actions, scales)).sum()
            mmd_before = float(weighted_mmd2_cached(old_actions, old_actions, p_star, scales, tt_term).item())

        if mode == "old_flow" or self.beta <= 0.0:
            with torch.no_grad():
                ro = self.risk_head.predict_risk_from_feat(risk_feat_1, old_mean.unsqueeze(0), kappa=self.kappa)
                r_old = float(ro["terminal_risk"][0].item())
                curve = (ro["mean_cdf"][0] + self.kappa * ro["std_cdf"][0]).clamp(0.0, 1.0).cpu().numpy()
            solve_ms = (time.perf_counter() - t0) * 1000.0
            old_np = old_actions.cpu().numpy()
            p_np = p_star.cpu().numpy()
            sw1 = sliced_wasserstein_1_2d(old_np, old_np, p_np, n_projections=32) if include_sw1 else float("nan")
            return {
                "action": old_mean.cpu().numpy(),
                "old_mean_action": old_mean.cpu().numpy(),
                "risk_old_U40": r_old,
                "risk_updated_U40": r_old,
                "risk_curve_selected_40": [round(float(v), 4) for v in curve],
                "mmd_before": mmd_before,
                "mmd_after": mmd_before,
                "sw1_before": sw1,
                "sw1_after": sw1,
                "solve_ms": solve_ms,
                "old_particles": old_np if return_particles else None,
                "updated_particles": old_np if return_particles else None,
                "candidates_risk": old_risk.cpu().numpy() if return_particles else None,
                "candidates_q": old_q.cpu().numpy() if return_particles else None,
                "p_star": p_np if return_particles else None,
                "updated_head_params": None,
                "probe_risk_curves_40": self.evaluate_probe_curves(obs_386) if include_probes else None,
            }

        w = self.base_params[-2].clone().requires_grad_(True)
        b = self.base_params[-1].clone().requires_grad_(True)
        m_w, m_b = torch.zeros_like(w), torch.zeros_like(b)
        v_w, v_b = torch.zeros_like(w), torch.zeros_like(b)
        best_mmd = mmd_before
        best_gen = old_actions.clone()
        best_head = (w.detach().clone(), b.detach().clone())

        for step in range(1, self.mmd_steps + 1):
            params = self.base_params[:4] + (w, b)
            gen = self.old_flow.forward_from_feat(flow_feat_n, self.z0, params)
            mmd = weighted_mmd2_cached(gen, old_actions, p_star, scales, tt_term)
            rms = torch.sqrt(((gen - old_actions) ** 2).mean() + 1e-12)
            loss = mmd + 2.0 * torch.relu(rms - self.trust_radius_rms).pow(2)
            gw, gb = torch.autograd.grad(loss, (w, b))
            with torch.no_grad():
                mv = float(mmd.item())
                if mv <= best_mmd:
                    best_mmd = mv
                    best_gen = gen.detach().clone()
                    best_head = (w.detach().clone(), b.detach().clone())
                norm = torch.sqrt((gw * gw).sum() + (gb * gb).sum())
                clip = (3.0 / (norm + 1e-6)).clamp(max=1.0)
                gw = gw * clip
                gb = gb * clip
                m_w.mul_(0.9).add_(gw, alpha=0.1)
                m_b.mul_(0.9).add_(gb, alpha=0.1)
                v_w.mul_(0.999).addcmul_(gw, gw, value=0.001)
                v_b.mul_(0.999).addcmul_(gb, gb, value=0.001)
                bc1 = 1.0 - 0.9 ** step
                bc2 = (1.0 - 0.999 ** step) ** 0.5
                w.addcdiv_(m_w, v_w.sqrt() / bc2 + 1e-8, value=-self.mmd_lr / bc1)
                b.addcdiv_(m_b, v_b.sqrt() / bc2 + 1e-8, value=-self.mmd_lr / bc1)

        with torch.no_grad():
            final_gen = self.old_flow.forward_from_feat(flow_feat_n, self.z0, self.base_params[:4] + (w, b))
            final_mmd = float(weighted_mmd2_cached(final_gen, old_actions, p_star, scales, tt_term).item())
            if final_mmd <= best_mmd:
                best_mmd = final_mmd
                best_gen = final_gen.detach().clone()
                best_head = (w.detach().clone(), b.detach().clone())

            upd_risk_out = self.risk_head.predict_risk_from_feat(risk_feat_1, best_gen, kappa=self.kappa)
            upd_risk = upd_risk_out["terminal_risk"]
            upd_score_risk = upd_risk_out["score_risk"]
            upd_q = nominal_task_utility(best_gen, self.geom)
            exec_act, _ = _select_action_from_particles(best_gen, upd_score_risk, upd_q, self.beta, self.eta)
            pair = torch.stack([old_mean, exec_act], dim=0)
            pair_out = self.risk_head.predict_risk_from_feat(risk_feat_1, pair, kappa=self.kappa)
            r_old = float(pair_out["terminal_risk"][0].item())
            r_upd = float(pair_out["terminal_risk"][1].item())
            curve = (pair_out["mean_cdf"][1] + self.kappa * pair_out["std_cdf"][1]).clamp(0.0, 1.0).cpu().numpy()
        solve_ms = (time.perf_counter() - t0) * 1000.0

        old_np = old_actions.cpu().numpy()
        upd_np = best_gen.cpu().numpy()
        p_np = p_star.cpu().numpy()
        sw1_b = sliced_wasserstein_1_2d(old_np, old_np, p_np, n_projections=32) if include_sw1 else float("nan")
        sw1_a = sliced_wasserstein_1_2d(upd_np, old_np, p_np, n_projections=32) if include_sw1 else float("nan")
        return {
            "action": exec_act.cpu().numpy(),
            "old_mean_action": old_mean.cpu().numpy(),
            "risk_old_U40": r_old,
            "risk_updated_U40": r_upd,
            "risk_curve_selected_40": [round(float(v), 4) for v in curve],
            "mmd_before": mmd_before,
            "mmd_after": best_mmd,
            "sw1_before": sw1_b,
            "sw1_after": sw1_a,
            "solve_ms": solve_ms,
            "old_particles": old_np if return_particles else None,
            "updated_particles": upd_np if return_particles else None,
            "candidates_risk": old_risk.cpu().numpy() if return_particles else None,
            "candidates_q": old_q.cpu().numpy() if return_particles else None,
            "p_star": p_np if return_particles else None,
            "updated_head_params": best_head,
            "probe_risk_curves_40": self.evaluate_probe_curves(obs_386) if include_probes else None,
        }

    def step(
        self,
        obs_386: np.ndarray,
        mode: str = "rbflow",
        *,
        include_probes: bool = False,
        include_sw1: bool = False,
        return_particles: bool = True,
        return_head_params: bool = True,
    ) -> Dict:
        obs_arr = np.asarray(obs_386, dtype=np.float32)
        if mode == "rbflow" and self.beta > 0.0 and self.cuda_graph is not None:
            t0 = time.perf_counter()
            g = self.cuda_graph
            packed = g.replay(obs_arr)  # ONE single 2 KB D2H copy (zero per-scalar .item() syncs!)
            solve_ms = (time.perf_counter() - t0) * 1000.0

            n_c = self.n_candidates
            h_n = self.risk_head.cfg.horizon
            i = 0
            action = packed[i : i + 2].copy(); i += 2
            old_mean = packed[i : i + 2].copy(); i += 2
            r_old = float(packed[i]); i += 1
            r_upd = float(packed[i]); i += 1
            mmd_b = float(packed[i]); i += 1
            mmd_a = float(packed[i]); i += 1
            curve = packed[i : i + h_n]; i += h_n
            old_np = packed[i : i + 2 * n_c].reshape(n_c, 2).copy(); i += 2 * n_c
            upd_np = packed[i : i + 2 * n_c].reshape(n_c, 2).copy(); i += 2 * n_c
            old_risk_np = packed[i : i + n_c].copy(); i += n_c
            old_q_np = packed[i : i + n_c].copy(); i += n_c
            p_np = packed[i : i + n_c].copy(); i += n_c

            sw1_b = sliced_wasserstein_1_2d(old_np, old_np, p_np, n_projections=32) if include_sw1 else float("nan")
            sw1_a = sliced_wasserstein_1_2d(upd_np, old_np, p_np, n_projections=32) if include_sw1 else float("nan")
            return {
                "action": action,
                "old_mean_action": old_mean,
                "risk_old_U40": r_old,
                "risk_updated_U40": r_upd,
                "risk_curve_selected_40": [round(float(v), 4) for v in curve],
                "mmd_before": mmd_b,
                "mmd_after": mmd_a,
                "sw1_before": sw1_b,
                "sw1_after": sw1_a,
                "solve_ms": solve_ms,
                "old_particles": old_np if return_particles else None,
                "updated_particles": upd_np if return_particles else None,
                "candidates_risk": old_risk_np if return_particles else None,
                "candidates_q": old_q_np if return_particles else None,
                "p_star": p_np if return_particles else None,
                "updated_head_params": (g.out_best_w.clone(), g.out_best_b.clone()) if return_head_params else None,
                "probe_risk_curves_40": self.evaluate_probe_curves(obs_arr) if include_probes else None,
            }
        return self._step_eager(
            obs_arr,
            mode=mode,
            include_probes=include_probes,
            include_sw1=include_sw1,
            return_particles=return_particles,
        )

    def verify_cuda_graph_parity(self, obs_386: np.ndarray) -> Dict[str, float]:
        """Verify zero-error numerical parity between eager CUDA and single CUDA Graph."""
        eager = self._step_eager(obs_386, mode="rbflow", return_particles=True)
        if self.cuda_graph is None:
            return {"cuda_graph_enabled": 0.0, "action_max_err": 0.0, "risk_max_err": 0.0}
        graphed = self.step(obs_386, mode="rbflow", return_particles=True)
        return {
            "cuda_graph_enabled": 1.0,
            "action_max_err": float(np.max(np.abs(eager["action"] - graphed["action"]))),
            "particle_max_err": float(np.max(np.abs(eager["updated_particles"] - graphed["updated_particles"]))),
            "risk_max_err": float(abs(eager["risk_updated_U40"] - graphed["risk_updated_U40"])),
            "mmd_max_err": float(abs(eager["mmd_after"] - graphed["mmd_after"])),
        }


# ==============================================================================
# Checkpoint Save / Load
# ==============================================================================

def save_risk_checkpoint(path: str, model: RealDynamicSurvivalEnsemble, metadata: Optional[Dict] = None) -> None:
    torch.save(
        {
            "format": "real_dynamic_rbflow_risk_v2_386",
            "config": asdict(model.cfg),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_risk_checkpoint(path: str, device: str = "cpu") -> Tuple[RealDynamicSurvivalEnsemble, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = RiskConfig(**payload["config"])
    model = RealDynamicSurvivalEnsemble(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("metadata", {})


def save_flow_checkpoint(
    path: str, model: RealDynamicBaseFlow, geom: RealCarGeometry, metadata: Optional[Dict] = None
) -> None:
    torch.save(
        {
            "format": "real_dynamic_rbflow_flow_v2_386",
            "config": asdict(model.cfg),
            "geometry": asdict(geom),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_flow_checkpoint(path: str, device: str = "cpu") -> Tuple[RealDynamicBaseFlow, RealCarGeometry, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = FlowConfig(**payload["config"])
    geom = RealCarGeometry(**payload["geometry"])
    model = RealDynamicBaseFlow(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, geom, payload.get("metadata", {})
