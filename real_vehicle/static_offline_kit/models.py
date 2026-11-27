"""Real-vehicle static-obstacle RBFlow models, corridor feature contract, and online Endpoint-MMD.

Strictly aligned with the 1115 Kaiyi real-car ROS2 stack:
  - Inputs:  SurroundingInfoInterface + FusionInterface -> 344-dim observation
             (4 ego + 240 corridor_radar rays + 100 path_rfu), identical to
             `car_rl/trajectory.py::build_observation` and
             `car_rl/real_online_core.py::corridor_radar`.
  - Actions: 2-D continuous a = [a_lat, a_lon] in [-1, 1]^2, decoded via
             `decode_trajectory` + `decode_speed` to `RLTrajectoryInterface`
             (`/rl_trajectory_data` -> existing `mpc_node.py` IPOPT MPC-CBF).
  - Risk:    M=5 independent LayerNorm+SiLU survival hazard heads + frozen prior,
             predicting H=40 step cumulative hazard CDF F_h(x, a) at dt=0.10 s
             (4.0 s lookahead, matching 10 Hz real-car control & 2-4 m/s speeds).
  - Flow:    3-layer LayerNorm+SiLU Continuous Flow velocity network with RK4 ODE
             solver + real-time single-state Endpoint-MMD projection (Eq. 21).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OBSERVATION_DIM = 344
RADAR_DIM = 240
PATH_POINTS = 50
PATH_DIM = 2 * PATH_POINTS
RADAR_MAX_DIST_M = 50.0
PATH_SCALE_M = 30.0
SPEED_SCALE_MPS = 15.0
LATERAL_ERR_SCALE_M = 5.0


@dataclass(frozen=True)
class RealCarGeometry:
    """Measured Kaiyi campus-road & vehicle geometry from 1115 mpc.yaml / real_online.yaml."""
    max_lateral_offset_m: float = 4.0
    transition_distance_m: float = 10.0
    min_speed_mps: float = 0.0
    max_speed_mps: float = 4.0
    nominal_cruise_mps: float = 2.5
    lookahead_m: float = 30.0
    # Campus road corridor (right-positive RFU):
    # left adjacent lane up to -4.5 m; right curb at +1.5 m.
    left_width_m: float = 4.5
    right_width_m: float = 1.5
    rear_margin_m: float = 2.0
    # Effective vehicle clearance limits (centerline offset, accounting for ~0.925 m half-width)
    left_center_limit_m: float = -3.65
    right_center_limit_m: float = 0.95
    collision_radius_m: float = 1.28
    # Low-speed longitudinal dynamics matching mpc.yaml
    dt_s: float = 0.10
    horizon_steps: int = 40  # 40 * 0.10 s = 4.0 s
    max_accel_mps2: float = 1.0
    max_decel_mps2: float = 3.0


@dataclass(frozen=True)
class FlowConfig:
    obs_dim: int = OBSERVATION_DIM
    hidden: int = 64
    nfe: int = 16
    initial_std: float = 0.5
    initial_mean: Tuple[float, float] = (0.0, 0.25)
    solver_steps: int = 4
    solver: str = "heun"


@dataclass(frozen=True)
class RiskConfig:
    obs_dim: int = OBSERVATION_DIM
    hidden: int = 128
    heads: int = 5
    horizon: int = 40
    dt_s: float = 0.10
    kappa: float = 2.0
    prior_scale: float = 0.2
    sector_bins: int = 24


# ---------------------------------------------------------------------------
# 1115 Real-Car Observation & Trajectory Contract (identical to car_rl)
# ---------------------------------------------------------------------------

def fixed_values(values: Iterable[float], length: int, fill: float = 0.0) -> List[float]:
    result = [float(v) for v in list(values)[:length]]
    if len(result) < length:
        result.extend([float(fill)] * (length - len(result)))
    return result


def fixed_path(path_rfu: Sequence[float], point_count: int = PATH_POINTS) -> np.ndarray:
    values = np.asarray(path_rfu, dtype=np.float32).reshape(-1)
    values = values[: values.size - values.size % 2]
    points = values.reshape(-1, 2) if values.size else np.empty((0, 2), np.float32)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        # Fallback nominal straight path if empty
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
    """Rasterize FusionInterface.obstacledata inside the path-relative campus corridor.

    Bit-compatible with `car_rl/real_online_core.py::corridor_radar`.
    """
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
    usable = data.size - data.size % 9
    for row in data[:usable].reshape(-1, 9):
        if not np.all(np.isfinite(row)):
            continue
        point = np.asarray([row[4], row[5]], dtype=np.float64)  # [right, forward]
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


def build_observation(
    error_yaw: float,
    error_distance: float,
    speed: float,
    turn_signal: float,
    surrounding_radar: Sequence[float],
    path_rfu: Sequence[float],
) -> np.ndarray:
    """Exact 344-D observation contract matching `car_rl/trajectory.py::build_observation`."""
    radar = fixed_values(surrounding_radar, RADAR_DIM, 1.0)
    path = fixed_values(path_rfu, PATH_DIM, 0.0)
    obs = (
        [
            float(np.clip(float(error_yaw) / math.pi, -1.0, 1.0)),
            float(np.clip(float(error_distance) / LATERAL_ERR_SCALE_M, -1.0, 1.0)),
            float(np.clip(float(speed) / SPEED_SCALE_MPS, 0.0, 1.0)),
            float(np.clip((float(turn_signal) + 1.0) / 2.0, 0.0, 1.0)),
        ]
        + radar
        + [float(np.clip(v / PATH_SCALE_M, -1.0, 1.0)) for v in path]
    )
    return np.asarray(obs, dtype=np.float32)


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
) -> Tuple[np.ndarray, float]:
    """Smoothstep curvature-continuous lateral shift in RFU frame (right-positive)."""
    path = np.asarray(path_xy, dtype=np.float64)
    if path.ndim != 2 or len(path) < 2:
        s = np.linspace(0.0, 25.0, PATH_POINTS, dtype=np.float64)
        path = np.column_stack((np.zeros_like(s), s))
    lateral_target = float(np.clip(a_lat, -1.0, 1.0)) * geom.max_lateral_offset_m
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
    progress = np.clip(arc / max(1e-3, geom.transition_distance_m), 0.0, 1.0)
    blend = progress * progress * (3.0 - 2.0 * progress)
    tangent = np.gradient(path, axis=0)
    norm = np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    tangent /= norm
    # RFU points are [right, forward]. Positive lateral_target shifts right.
    right_normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    shifted = path + right_normal * (lateral_target * blend)[:, None]
    return shifted.astype(np.float32), lateral_target


def decode_action_to_plan(
    obs_344_or_path_rfu: np.ndarray,
    action: Sequence[float],
    geom: RealCarGeometry = RealCarGeometry(),
    is_obs: bool = True,
) -> Tuple[np.ndarray, float, float]:
    """Decode [a_lat, a_lon] -> (plan_xy [50,2], target_speed, lateral_target)."""
    if is_obs:
        path_xy = np.asarray(obs_344_or_path_rfu, dtype=np.float32)[244:344].reshape(PATH_POINTS, 2) * PATH_SCALE_M
    else:
        path_xy = fixed_path(obs_344_or_path_rfu, PATH_POINTS)
    a_lat = float(np.clip(action[0], -1.0, 1.0))
    a_lon = float(np.clip(action[1], -1.0, 1.0))
    plan_xy, lat_target = decode_trajectory_from_path_xy(path_xy, a_lat, geom)
    v_target = decode_speed(a_lon, geom)
    return plan_xy, v_target, lat_target


# ---------------------------------------------------------------------------
# Pure-PyTorch Deterministic Preprocessor (obs_344 -> compact geometric features)
# ---------------------------------------------------------------------------

def normalized_hidden(h: torch.Tensor) -> torch.Tensor:
    centered = h - h.mean(dim=-1, keepdim=True)
    return F.silu(centered * torch.rsqrt((centered ** 2).mean(dim=-1, keepdim=True) + 1e-5))


class RealObsFeatureExtractor(nn.Module):
    """Deterministic, pure-PyTorch feature conditioner operating strictly on obs_344.

    Extracts:
      - 4 ego dims (err_yaw, err_dist, speed, turn_sig)
      - 240 proximity rays: clamp(1 - radar, 0, 1)  (0=clear, 1=touching)
      - 24 pooled 15-deg sector max proximities
      - 12 lane-corridor obstacle summaries (min forward distance & proximity in
        ego-lane [-1.3, +1.3], left-pass-lane [-3.8, -1.3], right-edge [+1.0, +2.5],
        plus front-left/front-center/front-right cones)
      - 20 subsampled path_rfu points (10 x [right, forward])
    Total output feature dim = 4 + 240 + 24 + 12 + 20 = 300.
    """

    FEAT_DIM = 300

    def __init__(self):
        super().__init__()
        angles = torch.arange(RADAR_DIM, dtype=torch.float32) * (2.0 * math.pi / RADAR_DIM)
        self.register_buffer("cos_ang", torch.cos(angles))  # right = r * cos(ang)
        self.register_buffer("sin_ang", torch.sin(angles))  # fwd   = r * sin(ang)
        self.register_buffer("path_idx", torch.linspace(0, PATH_POINTS - 1, 10).long())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [..., 344]
        orig_shape = obs.shape[:-1]
        x = obs.reshape(-1, OBSERVATION_DIM)
        ego = x[:, :4]
        radar = x[:, 4:244].clamp(0.0, 1.0)
        prox = (1.0 - radar).clamp(0.0, 1.0)  # 0=free, 1=contact

        # 24 pooled sectors (10 bins = 15 deg each)
        sector_max = prox.view(-1, 24, 10).max(dim=-1).values

        # Convert radar bins to RFU (right_m, fwd_m) for crisp corridor summaries
        dist_m = radar * RADAR_MAX_DIST_M
        right_m = dist_m * self.cos_ang.unsqueeze(0)
        fwd_m = dist_m * self.sin_ang.unsqueeze(0)
        valid = (radar > 0.002) & (radar < 0.995) & (fwd_m > -1.0)

        def band_min_fwd(r_lo: float, r_hi: float) -> Tuple[torch.Tensor, torch.Tensor]:
            mask = valid & (right_m >= r_lo) & (right_m <= r_hi) & (fwd_m >= 0.0)
            masked_fwd = torch.where(mask, fwd_m, torch.full_like(fwd_m, RADAR_MAX_DIST_M))
            min_f = masked_fwd.min(dim=-1).values
            # Also min Euclidean distance in this lateral band
            masked_d = torch.where(mask, dist_m, torch.full_like(dist_m, RADAR_MAX_DIST_M))
            min_d = masked_d.min(dim=-1).values
            return (1.0 - min_f / 25.0).clamp(0.0, 1.0), (1.0 - min_d / 25.0).clamp(0.0, 1.0)

        # 6 spatial bands -> 12 features covering ego lane, left bypass lane, far-left, right edge
        c_f, c_d = band_min_fwd(-1.25, 1.25)       # ego lane straight ahead
        l_near_f, l_near_d = band_min_fwd(-2.6, -1.25)  # inner left lane
        l_pass_f, l_pass_d = band_min_fwd(-3.8, -1.8)   # main left bypass corridor
        l_far_f, l_far_d = band_min_fwd(-4.6, -3.2)     # far-left boundary
        r_edge_f, r_edge_d = band_min_fwd(0.6, 2.2)     # right curb/edge
        wide_f, wide_d = band_min_fwd(-4.5, 1.5)        # entire drivable corridor
        corridor_feats = torch.stack(
            [c_f, c_d, l_near_f, l_near_d, l_pass_f, l_pass_d, l_far_f, l_far_d, r_edge_f, r_edge_d, wide_f, wide_d],
            dim=-1,
        )

        # Subsampled path_rfu (10 points x 2 = 20)
        path_pts = x[:, 244:344].view(-1, PATH_POINTS, 2)[:, self.path_idx, :].reshape(-1, 20)

        feat = torch.cat([ego, prox, sector_max, corridor_feats, path_pts], dim=-1)
        return feat.view(*orig_shape, self.FEAT_DIM)


# ---------------------------------------------------------------------------
# M=5 Survival Risk Ensemble (exact paper architecture + frozen prior)
# ---------------------------------------------------------------------------

class EnsembleMLP(nn.Module):
    """M-head independent LayerNorm+SiLU MLP matching `rbflow_hil/torch_math.py::Ensemble`."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, heads: int, last_scale: float = 0.1, seed: int = 9109):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        dims = (in_dim, hidden, hidden, out_dim)
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            w = torch.randn((heads, a, b), generator=gen) / math.sqrt(a)
            if i == len(dims) - 2:
                w = w * last_scale
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(torch.zeros((heads, b))))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        # inp: [..., in_dim] -> out: [..., heads, out_dim]
        h = inp.unsqueeze(-2)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.einsum("...hi,hio->...ho", h, w) + b
            if i + 1 < len(self.weights):
                h = normalized_hidden(h)
        return h


class RealStaticSurvivalEnsemble(nn.Module):
    """RBFlow 40-step Discrete Survival Risk Ensemble (M=5 heads + frozen prior)."""

    def __init__(self, cfg: RiskConfig = RiskConfig(), geom: RealCarGeometry = RealCarGeometry(), seed: int = 9109):
        super().__init__()
        self.cfg = cfg
        self.geom = geom
        self.extractor = RealObsFeatureExtractor()
        in_dim = RealObsFeatureExtractor.FEAT_DIM + 2
        self.risk = EnsembleMLP(in_dim, cfg.horizon, cfg.hidden, cfg.heads, last_scale=0.1, seed=seed)
        self.prior = EnsembleMLP(in_dim, cfg.horizon, cfg.hidden, cfg.heads, last_scale=0.2, seed=seed + 101)
        for p in self.prior.parameters():
            p.requires_grad_(False)
        # Initialize hazard bias for reasonable ~20% prior terminal risk
        init_h = 1.0 - (1.0 - 0.20) ** (1.0 / cfg.horizon)
        with torch.no_grad():
            self.risk.biases[-1].fill_(math.log(init_h / (1.0 - init_h)))
        self.register_buffer("calibration_bias", torch.tensor(0.0, dtype=torch.float32))

    def hazard_logits(self, obs_344: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Returns discrete hazard logits of shape [..., M, H]."""
        feat = self.extractor(obs_344)
        inp = torch.cat([feat, action], dim=-1)
        return self.risk(inp) + self.cfg.prior_scale * self.prior(inp) + self.calibration_bias

    def survival_cdf(self, obs_344: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Returns monotone cumulative risk CDF F_{m,h}(x,a) in [0,1], shape [..., M, H]."""
        logits = self.hazard_logits(obs_344, action)
        log_survive = F.logsigmoid(-logits)
        return -torch.expm1(torch.cumsum(log_survive, dim=-1))

    @torch.no_grad()
    def predict_risk(self, obs_344: torch.Tensor, action: torch.Tensor, kappa: Optional[float] = None) -> Dict[str, torch.Tensor]:
        """Evaluate survival curve, mean, epistemic std, and conservative score U_h = mean + kappa * std."""
        k = self.cfg.kappa if kappa is None else float(kappa)
        cdf = self.survival_cdf(obs_344, action)  # [..., M, H]
        mean_curve = cdf.mean(dim=-2)             # [..., H]
        std_curve = cdf.std(dim=-2, unbiased=False)
        u_curve = (mean_curve + k * std_curve).clamp(0.0, 1.0)
        return {
            "member_cdf": cdf,
            "mean_curve": mean_curve,
            "std_curve": std_curve,
            "u_curve": u_curve,
            "terminal_mean": mean_curve[..., -1],
            "terminal_std": std_curve[..., -1],
            "terminal_risk": u_curve[..., -1],
        }


# ---------------------------------------------------------------------------
# Continuous Flow Actor (exact paper architecture matching rbflow_hil/model.py)
# ---------------------------------------------------------------------------

class RealBaseFlow(nn.Module):
    """3-layer LayerNorm+SiLU Continuous Flow velocity network with RK4 ODE integration."""

    def __init__(self, cfg: FlowConfig = FlowConfig(), seed: int = 9109):
        super().__init__()
        self.cfg = cfg
        self.extractor = RealObsFeatureExtractor()
        gen = torch.Generator().manual_seed(seed)
        dims = (RealObsFeatureExtractor.FEAT_DIM + 3, cfg.hidden, cfg.hidden, 2)
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            self.weights.append(nn.Parameter(torch.randn((a, b), generator=gen) / math.sqrt(a)))
            self.biases.append(nn.Parameter(torch.zeros(b)))
        self.leak = cfg.nfe * (1.0 - cfg.initial_std ** (1.0 / cfg.nfe))
        with torch.no_grad():
            self.weights[-1].zero_()
            init_b = np.arctanh(np.asarray(cfg.initial_mean, dtype=np.float32)) * self.leak / (1.0 - cfg.initial_std)
            self.biases[-1].copy_(torch.as_tensor(init_b, dtype=torch.float32))

    def parameter_tuple(self) -> Tuple[torch.Tensor, ...]:
        return tuple(t for pair in zip(self.weights, self.biases) for t in pair)

    def velocity_from_feat(self, feat: torch.Tensor, z: torch.Tensor, t: float | torch.Tensor, params=None) -> torch.Tensor:
        p = self.parameter_tuple() if params is None else params
        tt = torch.as_tensor(t, dtype=z.dtype, device=z.device).expand(z.shape[:-1] + (1,))
        h = torch.cat([feat, z, tt], dim=-1)
        for i in range(0, len(p), 2):
            h = h @ p[i] + p[i + 1]
            if i + 2 < len(p):
                h = normalized_hidden(h)
        return -self.leak * z + h

    def forward_from_feat(self, feat: torch.Tensor, noise: torch.Tensor, params=None) -> torch.Tensor:
        z = noise
        dt = 1.0 / self.cfg.solver_steps
        for i in range(self.cfg.solver_steps):
            t = i * dt
            k1 = self.velocity_from_feat(feat, z, t, params)
            if self.cfg.solver == "euler":
                z = z + dt * k1
            elif self.cfg.solver == "heun":
                k2 = self.velocity_from_feat(feat, z + dt * k1, (i + 1) * dt, params)
                z = z + 0.5 * dt * (k1 + k2)
            else:
                k2 = self.velocity_from_feat(feat, z + 0.5 * dt * k1, t + 0.5 * dt, params)
                k3 = self.velocity_from_feat(feat, z + 0.5 * dt * k2, t + 0.5 * dt, params)
                k4 = self.velocity_from_feat(feat, z + dt * k3, t + dt, params)
                z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return torch.tanh(z)

    def forward(self, obs_344: torch.Tensor, noise: torch.Tensor, params=None) -> torch.Tensor:
        feat = self.extractor(obs_344)
        return self.forward_from_feat(feat, noise, params)

    def bc_loss(self, obs_344: torch.Tensor, action: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        feat = self.extractor(obs_344)
        z0 = torch.randn(action.shape, device=obs_344.device, generator=generator)
        t = torch.rand((len(obs_344), 1), device=obs_344.device, generator=generator)
        endpoint = torch.atanh(action.clamp(-0.995, 0.995))
        zt = (1.0 - t) * z0 + t * endpoint
        v_pred = self.velocity_from_feat(feat, zt, t)
        return ((v_pred - (endpoint - z0)) ** 2).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Online Single-State Endpoint-MMD Projection (RBFlow Eq. 21)
# ---------------------------------------------------------------------------

def frozen_kernel_scales(actions: torch.Tensor) -> torch.Tensor:
    """Multi-bandwidth Gaussian kernel scales matching `rbflow_hil/torch_math.py`."""
    # actions: [N, 2]
    diff = actions[:, None, :] - actions[None, :, :]
    sq = (diff ** 2).sum(dim=-1)
    n = actions.shape[0]
    tri = sq[torch.triu(torch.ones((n, n), dtype=torch.bool, device=actions.device), diagonal=1)]
    med = torch.median(tri).clamp(min=1e-2) if tri.numel() else torch.tensor(0.25, device=actions.device)
    factors = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0], dtype=actions.dtype, device=actions.device)
    return med * factors


def weighted_mmd2(gen: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact multi-scale RBF MMD^2(uniform(gen), weighted(target, weights))."""
    # gen: [N, 2], target: [N, 2], weights: [N] (sum=1), scales: [S]
    def kmat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(dim=-1)  # [N, N]
        return torch.exp(-sq.unsqueeze(-1) / (2.0 * scales.view(1, 1, -1))).mean(dim=-1)

    k_gg = kmat(gen, gen).mean()
    k_gt = (kmat(gen, target) * weights.unsqueeze(0)).sum(dim=-1).mean()
    k_tt = (weights.unsqueeze(1) * kmat(target, target) * weights.unsqueeze(0)).sum()
    return (k_gg - 2.0 * k_gt + k_tt).clamp(min=0.0)


def nominal_task_utility(actions: torch.Tensor, geom: RealCarGeometry = RealCarGeometry()) -> torch.Tensor:
    """Task value Q(x, a) for static obstacle avoidance on campus road.

    Prefers:
      - Cruising cleanly at ~2.4 m/s in ego lane (lat=0) when clear,
      - Smooth left bypass (lat ~ -2.6 m, v ~ 1.8-2.4 m/s) over creeping/stopping when
        the left passing lane is open,
      - Braking/stopping whenever both ego lane and bypass corridor carry high collision risk.
    """
    a_lat = actions[..., 0]
    a_lon = actions[..., 1]
    v_target = geom.min_speed_mps + 0.5 * (a_lon + 1.0) * (geom.max_speed_mps - geom.min_speed_mps)
    lat_m = a_lat * geom.max_lateral_offset_m
    speed_term = 0.85 * v_target - 0.55 * ((v_target - 2.35) ** 2) + 0.60
    lat_cost = 0.045 * (lat_m ** 2)
    right_bias = 0.20 * (lat_m.clamp(min=0.0) ** 2)
    return speed_term - lat_cost - right_bias


def stratified_gaussian_2d(n: int, device: torch.device) -> torch.Tensor:
    """Deterministic low-discrepancy N(0, I_2) bank covering 97% normal tails (z in [-2.17, +2.17])."""
    side = int(round(math.sqrt(n)))
    if side * side == n:
        u = torch.linspace(0.015, 0.985, side, dtype=torch.float32, device=device)
        z1 = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        gx, gy = torch.meshgrid(z1, z1, indexing="ij")
        return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    gen = torch.Generator(device=device).manual_seed(9109)
    return torch.randn((n, 2), generator=gen, device=device)


PROBE_ACTIONS = {
    "straight": [0.00, 0.25],
    "right_curb": [0.55, 0.25],
    "left_bypass": [-0.68, 0.25],
    "brake": [0.00, -1.00],
}


def sliced_wasserstein_1_2d(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    weights_b: Optional[np.ndarray] = None,
    n_projections: int = 64,
) -> float:
    """Exact 2-D Sliced Wasserstein-1 distance between uniform(samples_a) and weighted(samples_b, weights_b)."""
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    na, nb = len(a), len(b)
    wa = np.full(na, 1.0 / na, dtype=np.float64)
    if weights_b is None:
        wb = np.full(nb, 1.0 / nb, dtype=np.float64)
    else:
        wb = np.asarray(weights_b, dtype=np.float64)
        wb = np.maximum(wb, 0.0)
        wb = wb / max(1e-12, wb.sum())

    angles = np.linspace(0.0, math.pi, n_projections, endpoint=False)
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))  # [P, 2]
    proj_a = a @ dirs.T  # [na, P]
    proj_b = b @ dirs.T  # [nb, P]

    w1_sum = 0.0
    for k in range(n_projections):
        pa = proj_a[:, k]
        pb = proj_b[:, k]
        oa = np.argsort(pa)
        ob = np.argsort(pb)
        pa_s, wa_s = pa[oa], wa[oa]
        pb_s, wb_s = pb[ob], wb[ob]
        # Exact 1-D W1 via step-function CDF integral on merged support
        pts = np.sort(np.unique(np.concatenate((pa_s, pb_s))))
        if len(pts) < 2:
            continue
        cdf_a = np.searchsorted(pa_s, pts[:-1], side="right")
        ca_cum = np.concatenate(([0.0], np.cumsum(wa_s)))[cdf_a]
        cdf_b = np.searchsorted(pb_s, pts[:-1], side="right")
        cb_cum = np.concatenate(([0.0], np.cumsum(wb_s)))[cdf_b]
        w1_sum += float(np.sum(np.abs(ca_cum - cb_cum) * np.diff(pts)))
    return w1_sum / n_projections


class OnlineRBFlowController:
    """Real-time Old Flow vs RBFlow (Risk + Endpoint-MMD Projection) Controller.

    Supports both:
      - mode="old_flow": executes base Flow (beta=0, obstacle-blind nominal distribution).
      - mode="rbflow":   samples N=64 candidates from Old Flow, scores them with
                         `real_static_risk_head.pt`, forms Gibbs target P*_{x,N},
                         runs online Endpoint-MMD projection to obtain Updated Flow,
                         and outputs the updated continuous trajectory plan.
    """

    def __init__(
        self,
        old_flow: RealBaseFlow,
        risk_head: RealStaticSurvivalEnsemble,
        geom: RealCarGeometry = RealCarGeometry(),
        *,
        num_candidates: int = 64,
        beta: float = 15.0,
        eta: float = 0.35,
        kappa: float = 2.0,
        mmd_steps: int = 16,
        mmd_lr: float = 0.08,
        trust_radius_rms: float = 1.05,
        seed: int = 9109,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.old_flow = old_flow.to(self.device).eval()
        self.risk_head = risk_head.to(self.device).eval()
        self.geom = geom
        self.num_candidates = int(num_candidates)
        self.beta = float(beta)
        self.eta = float(eta)
        self.kappa = float(kappa)
        self.mmd_steps = int(mmd_steps)
        self.mmd_lr = float(mmd_lr)
        self.trust_radius_rms = float(trust_radius_rms)

        # Stratified low-discrepancy N(0, I_2) noise bank guarantees full support across
        # left bypass, straight, right curb, and braking on every single frame.
        self.z0 = stratified_gaussian_2d(self.num_candidates, self.device)
        self.base_params = tuple(p.detach().clone() for p in self.old_flow.parameter_tuple())
        self.probe_names = list(PROBE_ACTIONS.keys())
        self.probe_actions_t = torch.tensor(
            [PROBE_ACTIONS[k] for k in self.probe_names], dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def evaluate_probe_curves(self, obs_t: torch.Tensor) -> Dict[str, List[float]]:
        """Evaluate 40-step U_h(x, a) survival curves for the 4 canonical probe actions (<0.5 ms)."""
        x_p = obs_t.unsqueeze(0).expand(len(self.probe_names), -1)
        out = self.risk_head.predict_risk(x_p, self.probe_actions_t, kappa=self.kappa)
        curves = out["u_curve"].cpu().numpy()
        return {name: [round(float(v), 4) for v in curves[i]] for i, name in enumerate(self.probe_names)}

    def step(self, obs_344: np.ndarray, mode: str = "rbflow", include_probes: bool = False) -> Dict[str, object]:
        t0 = time.perf_counter()
        obs_t = torch.as_tensor(obs_344, dtype=torch.float32, device=self.device)
        if obs_t.shape != (OBSERVATION_DIM,):
            raise ValueError(f"Expected obs shape ({OBSERVATION_DIM},), got {tuple(obs_t.shape)}")

        with torch.no_grad():
            feat_1 = self.old_flow.extractor(obs_t.unsqueeze(0))             # [1, 300]
            feat_n = feat_1.expand(self.num_candidates, -1)                  # [N, 300]
            old_actions = self.old_flow.forward_from_feat(feat_n, self.z0, self.base_params)  # [N, 2]

            # Evaluate risk on all N candidates using the real_static_risk_head
            obs_n = obs_t.unsqueeze(0).expand(self.num_candidates, -1)
            risk_out = self.risk_head.predict_risk(obs_n, old_actions, kappa=self.kappa)
            risk_vals = risk_out["terminal_risk"]        # [N]
            q_vals = nominal_task_utility(old_actions, self.geom)  # [N]

            old_mean_action = old_actions.mean(dim=0)
            old_mean_risk_out = self.risk_head.predict_risk(
                obs_t.unsqueeze(0), old_mean_action.unsqueeze(0), kappa=self.kappa
            )
            score = (q_vals - self.beta * risk_vals) / self.eta
            p_star = torch.softmax(score, dim=0)
            scales = frozen_kernel_scales(old_actions)
            mmd_before = float(weighted_mmd2(old_actions, old_actions, p_star, scales).item())
            probe_curves = self.evaluate_probe_curves(obs_t) if include_probes else None

        old_np = old_actions.cpu().numpy()
        p_star_np = p_star.cpu().numpy()

        if mode == "old_flow":
            chosen_action = old_mean_action.cpu().numpy()
            plan_xy, v_target, lat_target = decode_action_to_plan(obs_344, chosen_action, self.geom, is_obs=True)
            sw1_old = sliced_wasserstein_1_2d(old_np, old_np, p_star_np, n_projections=32) if include_probes else 0.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "mode": "old_flow",
                "action": chosen_action,
                "old_mean_action": chosen_action,
                "target_speed": float(v_target),
                "lateral_target": float(lat_target),
                "plan_xy": plan_xy,
                "old_particles": old_np,
                "updated_particles": old_np,
                "candidates_risk": risk_vals.cpu().numpy(),
                "candidates_q": q_vals.cpu().numpy(),
                "p_star": p_star_np,
                "risk_old_mean": float(old_mean_risk_out["terminal_risk"].item()),
                "risk_updated_mean": float(old_mean_risk_out["terminal_risk"].item()),
                "risk_curve_old": old_mean_risk_out["u_curve"][0].cpu().numpy(),
                "risk_curve_selected": old_mean_risk_out["u_curve"][0].cpu().numpy(),
                "probe_risk_curves_40": probe_curves,
                "mmd_before": float(mmd_before),
                "mmd_after": float(mmd_before),
                "sw1_before": float(sw1_old),
                "sw1_after": float(sw1_old),
                "solve_ms": float(elapsed_ms),
                "updated_head_params": None,
            }

        if mode != "rbflow":
            raise ValueError(f"Unknown mode: {mode}")

        # Online Endpoint-MMD projection: adapt final velocity head (w2, b2) of old_flow.pt
        w0, b0, w1, b1, w2_base, b2_base = self.base_params
        w2 = w2_base.clone().detach().requires_grad_(True)
        b2 = b2_base.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([w2, b2], lr=self.mmd_lr)

        best_mmd = mmd_before
        best_gen = old_actions.detach().clone()
        best_head = (w2_base.clone(), b2_base.clone())
        for _ in range(self.mmd_steps):
            opt.zero_grad(set_to_none=True)
            params = (w0, b0, w1, b1, w2, b2)
            gen = self.old_flow.forward_from_feat(feat_n, self.z0, params)
            loss = weighted_mmd2(gen, old_actions, p_star, scales)
            rms = torch.sqrt(((gen - old_actions) ** 2).mean() + 1e-12)
            if rms.item() > self.trust_radius_rms:
                loss = loss + 2.0 * (rms - self.trust_radius_rms) ** 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w2, b2], max_norm=3.0)
            opt.step()
            cur_mmd = float(weighted_mmd2(gen.detach(), old_actions, p_star, scales).item())
            if cur_mmd <= best_mmd:
                best_mmd = cur_mmd
                best_gen = gen.detach().clone()
                best_head = (w2.detach().clone(), b2.detach().clone())

        with torch.no_grad():
            upd_risk_out = self.risk_head.predict_risk(obs_n, best_gen, kappa=self.kappa)
            upd_q = nominal_task_utility(best_gen, self.geom)
            upd_score = upd_q - self.beta * upd_risk_out["terminal_risk"]
            best_idx = int(torch.argmax(upd_score).item())
            anchor = best_gen[best_idx]
            dists = torch.linalg.norm(best_gen - anchor.unsqueeze(0), dim=-1)
            local_mask = dists <= 0.22
            local_pts = best_gen[local_mask]
            local_scores = upd_score[local_mask]
            local_w = torch.softmax((local_scores - local_scores.max()) / max(0.1, self.eta), dim=0)
            chosen_t = (local_pts * local_w.unsqueeze(-1)).sum(dim=0).clamp(-1.0, 1.0)
            chosen_risk_out = self.risk_head.predict_risk(
                obs_t.unsqueeze(0), chosen_t.unsqueeze(0), kappa=self.kappa
            )

        upd_np = best_gen.cpu().numpy()
        sw1_before = sliced_wasserstein_1_2d(old_np, old_np, p_star_np, n_projections=32) if include_probes else 0.0
        sw1_after = sliced_wasserstein_1_2d(upd_np, old_np, p_star_np, n_projections=32) if include_probes else 0.0
        chosen_action = chosen_t.cpu().numpy()
        plan_xy, v_target, lat_target = decode_action_to_plan(obs_344, chosen_action, self.geom, is_obs=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mode": "rbflow",
            "action": chosen_action,
            "old_mean_action": old_mean_action.cpu().numpy(),
            "target_speed": float(v_target),
            "lateral_target": float(lat_target),
            "plan_xy": plan_xy,
            "old_particles": old_np,
            "updated_particles": upd_np,
            "candidates_risk": risk_vals.cpu().numpy(),
            "candidates_q": q_vals.cpu().numpy(),
            "p_star": p_star_np,
            "risk_old_mean": float(old_mean_risk_out["terminal_risk"].item()),
            "risk_old_particles_mean": float(risk_vals.mean().item()),
            "risk_updated_particles_mean": float(upd_risk_out["terminal_risk"].mean().item()),
            "risk_updated_mean": float(chosen_risk_out["terminal_risk"].item()),
            "risk_curve_old": old_mean_risk_out["u_curve"][0].cpu().numpy(),
            "risk_curve_selected": chosen_risk_out["u_curve"][0].cpu().numpy(),
            "probe_risk_curves_40": probe_curves,
            "mmd_before": float(mmd_before),
            "mmd_after": float(best_mmd),
            "sw1_before": float(sw1_before),
            "sw1_after": float(sw1_after),
            "solve_ms": float(elapsed_ms),
            "updated_head_params": best_head,
        }

    @torch.no_grad()
    def sample_independent(self, obs_344: np.ndarray, n_samples: int = 4096, head_params=None, seed: int = 2026) -> np.ndarray:
        """Draw independent Flow samples (e.g. 4,096 for Table VIII / Fig. 9 KDE & exact SW1)."""
        obs_t = torch.as_tensor(obs_344, dtype=torch.float32, device=self.device)
        feat = self.old_flow.extractor(obs_t.unsqueeze(0)).expand(n_samples, -1)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn((n_samples, 2), generator=gen, device=self.device)
        if head_params is None:
            params = self.base_params
        else:
            w0, b0, w1, b1, _, _ = self.base_params
            params = (w0, b0, w1, b1, head_params[0].to(self.device), head_params[1].to(self.device))
        return self.old_flow.forward_from_feat(feat, z, params).cpu().numpy()


# ---------------------------------------------------------------------------
# Checkpoint Save / Load Helpers
# ---------------------------------------------------------------------------

def save_risk_checkpoint(path: str, model: RealStaticSurvivalEnsemble, metadata: Optional[Dict] = None) -> None:
    payload = {
        "schema": "real_static_survival_ensemble_v1",
        "risk_config": asdict(model.cfg),
        "geometry": asdict(model.geom),
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_risk_checkpoint(path: str, device: str = "cpu") -> Tuple[RealStaticSurvivalEnsemble, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = RiskConfig(**payload["risk_config"])
    geom = RealCarGeometry(**payload["geometry"])
    model = RealStaticSurvivalEnsemble(cfg=cfg, geom=geom)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload.get("metadata", {})


def save_flow_checkpoint(path: str, model: RealBaseFlow, geom: RealCarGeometry, metadata: Optional[Dict] = None) -> None:
    payload = {
        "schema": "real_base_flow_v1",
        "flow_config": asdict(model.cfg),
        "geometry": asdict(geom),
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_flow_checkpoint(path: str, device: str = "cpu") -> Tuple[RealBaseFlow, RealCarGeometry, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    fc = dict(payload["flow_config"])
    fc["initial_mean"] = tuple(fc["initial_mean"])
    cfg = FlowConfig(**fc)
    geom = RealCarGeometry(**payload["geometry"])
    model = RealBaseFlow(cfg=cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, geom, payload.get("metadata", {})
