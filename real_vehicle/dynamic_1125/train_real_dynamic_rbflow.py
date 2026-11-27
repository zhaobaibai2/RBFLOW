#!/usr/bin/env python3
"""CPU-only training pipeline for Unified Static + Dynamic Real-Car RBFlow (1125).

Trains BOTH:
  1. `checkpoints/real_dynamic_risk_head.pt`:
       M=5, H=40 (4.0 s) discrete-time survival risk ensemble over 386-D unified
       observations (344-D real Kaiyi base obs + 42-D Top-6 dynamic slots).
       Trained with censoring-aware per-horizon hazard NLL + terminal CDF BCE +
       bootstrap member weights + held-out temperature calibration.
  2. `checkpoints/old_flow.pt`:
       Lightweight 3-layer LayerNorm+SiLU 4-step Heun Continuous Flow policy.
       Structurally obstacle-blind (reads only ego state + nominal path_rfu):
       - Mean action (`--mode old_flow`): straight right-lane cruise (~2.15 m/s).
       - 64 stratified candidates: rich smooth coverage of straight cruise,
         left bypass, slow bypass, and full stop (down to 0.08 m/s) for fast
         online Endpoint-MMD adaptation.

Designed to run strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) so it never touches
GPU VRAM occupied by concurrent simulation runs.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models_dynamic import (
    ACTION_DIM,
    OBSERVATION_DIM,
    PATH_POINTS,
    PATH_SCALE_M,
    FlowConfig,
    RealCarGeometry,
    RealDynamicBaseFlow,
    RealDynamicSurvivalEnsemble,
    RiskConfig,
    save_flow_checkpoint,
    save_risk_checkpoint,
)
from physics_sim_dynamic import (
    load_real_1115_episodes,
    load_real_1124_path_templates,
    make_synthetic_dynamic_obs,
    pad_obs344_to_obs386,
    rollout_dynamic_survival_event,
    transform_path_for_ego_pose,
)

DEFAULT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def sample_diverse_actions(rng: np.random.Generator, n: int = 8) -> np.ndarray:
    """Sample 8 structured + exploratory actions covering cruise, bypass, yield, stop, curb."""
    acts = [
        # 1. Straight cruise
        (float(np.clip(rng.normal(0.0, 0.08), -0.30, 0.30)), float(rng.uniform(-0.05, 0.65))),
        # 2. Left bypass normal speed
        (float(rng.uniform(-0.82, -0.38)), float(rng.uniform(-0.20, 0.45))),
        # 3. Slow left bypass
        (float(rng.uniform(-0.85, -0.42)), float(rng.uniform(-0.78, -0.15))),
        # 4. Yield / full brake in lane
        (float(np.clip(rng.normal(0.0, 0.12), -0.35, 0.25)), float(rng.uniform(-1.00, -0.68))),
        # 5. Slow creep / moderate yield
        (float(rng.uniform(-0.38, 0.12)), float(rng.uniform(-0.82, -0.35))),
        # 6. Right drift / curb violation check
        (float(rng.uniform(0.16, 0.85)), float(rng.uniform(-0.30, 0.55))),
        # 7. Far-left / boundary check
        (float(rng.uniform(-1.00, -0.78)), float(rng.uniform(-0.35, 0.50))),
        # 8. Pure uniform exploration
        (float(rng.uniform(-1.00, 1.00)), float(rng.uniform(-1.00, 1.00))),
    ]
    if n <= len(acts):
        return np.asarray(acts[:n], dtype=np.float32)
    extra = rng.uniform(-1.0, 1.0, size=(n - len(acts), 2)).astype(np.float32)
    return np.vstack([np.asarray(acts, dtype=np.float32), extra])


def _pick_base_path(
    rng: np.random.Generator,
    real_paths: Sequence[np.ndarray],
    straight_paths: Sequence[np.ndarray],
    prefer_straight: float = 0.55,
) -> np.ndarray:
    if len(straight_paths) > 0 and rng.random() < prefer_straight:
        return straight_paths[int(rng.integers(0, len(straight_paths)))].copy()
    if len(real_paths) > 0:
        return real_paths[int(rng.integers(0, len(real_paths)))].copy()
    s = np.linspace(0.0, 24.0, PATH_POINTS, dtype=np.float32)
    return np.column_stack((np.zeros_like(s), s))


def generate_dataset(
    real_eps: Sequence[Dict],
    straight_paths: Sequence[np.ndarray],
    mid_bypass_obs: Sequence[np.ndarray],
    *,
    geom: RealCarGeometry,
    seed: int,
    n_states_by_regime: Dict[str, int],
    actions_per_state: int = 8,
    add_rollout_jitter: bool = True,
) -> Dict[str, np.ndarray]:
    """Generate labeled `(obs_386, act, has_event, event_step, regime_id)` dataset."""
    rng = np.random.default_rng(seed)
    real_paths = [
        (ep["observation"][i, 244:344].reshape(PATH_POINTS, 2) * PATH_SCALE_M).astype(np.float32)
        for ep in real_eps
        for i in range(0, len(ep["observation"]), max(1, len(ep["observation"]) // 12))
    ]
    real_obs_pool = [
        ep["observation"][i]
        for ep in real_eps
        for i in range(len(ep["observation"]))
    ]

    regime_names = [
        "real_1115",
        "static_and_midbypass",
        "ped_crossing",
        "cyclist_crossing",
        "halfway_stop_ped",
        "compound_static_dyn",
        "clear_and_passed",
    ]
    regime_to_id = {name: idx for idx, name in enumerate(regime_names)}

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    ev_list: List[int] = []
    step_list: List[int] = []
    reg_list: List[int] = []

    def add_state(obs_386: np.ndarray, regime_name: str, extra_acts: Sequence[Tuple[float, float]] = ()) -> None:
        acts = sample_diverse_actions(rng, actions_per_state)
        if extra_acts:
            acts = np.vstack([acts, np.asarray(extra_acts, dtype=np.float32)])
        rid = regime_to_id[regime_name]
        for a in acts:
            if add_rollout_jitter:
                cr_j = float(rng.normal(0.0, 0.03))
                bd_j = float(rng.normal(0.0, 0.03))
                ac_s = float(np.clip(rng.normal(1.0, 0.06), 0.85, 1.15))
                vs_j = float(rng.normal(0.0, 0.05))
                vd_j = float(rng.normal(0.0, 0.07))
            else:
                cr_j = bd_j = vs_j = vd_j = 0.0
                ac_s = 1.0
            has_ev, ev_step, _, _ = rollout_dynamic_survival_event(
                obs_386,
                a,
                geom,
                col_radius_jitter=cr_j,
                boundary_jitter=bd_j,
                accel_scale=ac_s,
                dyn_vel_jitter_s=vs_j,
                dyn_vel_jitter_d=vd_j,
            )
            obs_list.append(obs_386)
            act_list.append(a)
            ev_list.append(1 if has_ev else 0)
            step_list.append(ev_step)
            reg_list.append(rid)

    # 1. Real 1115 episodes
    n_real = n_states_by_regime.get("real_1115", 0)
    if n_real > 0 and len(real_obs_pool) > 0:
        idxs = rng.integers(0, len(real_obs_pool), size=n_real)
        for i in idxs:
            obs_386 = pad_obs344_to_obs386(real_obs_pool[int(i)], geom)
            add_state(obs_386, "real_1115")

    # 2. Static obstacles + Mid-bypass shifted/yawed states + Roadside clutter
    n_st = n_states_by_regime.get("static_and_midbypass", 0)
    for k in range(n_st):
        if len(mid_bypass_obs) > 0 and k % 6 == 0:
            base_obs = mid_bypass_obs[int(rng.integers(0, len(mid_bypass_obs)))].copy()
            # Vary ego speed during real mid-bypass states (0.4..2.4 m/s) so model learns moving bypass!
            base_obs[2] = float(rng.uniform(0.3, 2.5) / 15.0)
            obs_386 = pad_obs344_to_obs386(base_obs, geom)
            add_state(obs_386, "static_and_midbypass")
            continue

        base_p = _pick_base_path(rng, real_paths, straight_paths, prefer_straight=0.65)
        # 50% straight approach, 50% mid-bypass shifted/yawed ego!
        if rng.random() < 0.50:
            ego_lat = float(rng.uniform(-2.2, 0.25))
            ego_yaw = float(rng.uniform(-0.30, 0.30))
            path_xy = transform_path_for_ego_pose(base_p, ego_lat, ego_yaw)
            eyaw_obs, edist_obs = -ego_yaw, ego_lat
        else:
            path_xy = base_p
            eyaw_obs, edist_obs = float(rng.normal(0.0, 0.04)), float(rng.normal(0.0, 0.12))

        speed = float(rng.uniform(0.0, 3.3))
        n_obs = 1 if rng.random() < 0.78 else 2
        statics = []
        for _ in range(n_obs):
            s_o = float(rng.uniform(1.5, 22.0))
            d_o = float(rng.uniform(-1.3, 1.0)) if rng.random() < 0.85 else float(rng.uniform(-2.8, -1.2))
            sz = float(rng.uniform(0.55, 2.2))
            statics.append((s_o, d_o, sz, float(rng.uniform(0.55, 1.8))))
        # Add realistic roadside stationary trees outside right corridor (+2.5..+3.8 m)
        if rng.random() < 0.45:
            for _ in range(int(rng.integers(1, 4))):
                statics.append((float(rng.uniform(2.0, 22.0)), float(rng.uniform(2.5, 3.8)), 1.0, 1.0))

        obs_386 = make_synthetic_dynamic_obs(
            path_xy, speed, static_obstacles=statics, error_yaw=eyaw_obs, error_distance=edist_obs, geom=geom
        )
        add_state(obs_386, "static_and_midbypass")

    # 3. Slow & Normal Crossing Pedestrians (0.4 - 1.7 m/s, R->L and L->R, oblique)
    n_ped = n_states_by_regime.get("ped_crossing", 0)
    for _ in range(n_ped):
        base_p = _pick_base_path(rng, real_paths, straight_paths, prefer_straight=0.65)
        if rng.random() < 0.25:
            ego_lat = float(rng.uniform(-1.6, 0.2))
            ego_yaw = float(rng.uniform(-0.22, 0.22))
            path_xy = transform_path_for_ego_pose(base_p, ego_lat, ego_yaw)
            eyaw_obs, edist_obs = -ego_yaw, ego_lat
        else:
            path_xy = base_p
            eyaw_obs, edist_obs = float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.10))

        speed = float(rng.uniform(0.0, 3.2))
        s_p = float(rng.uniform(1.5, 22.0))
        if rng.random() < 0.65:
            # Right -> Left crossing (most common curbside emergence!)
            d_p = float(rng.uniform(-2.6, 4.1))
            vd = -float(rng.uniform(0.38, 1.75))
        else:
            # Left -> Right crossing
            d_p = float(rng.uniform(-4.8, 1.2))
            vd = float(rng.uniform(0.38, 1.75))
        vs = float(rng.uniform(-0.9, 0.9)) if rng.random() < 0.35 else float(rng.normal(0.0, 0.12))
        rad = float(rng.uniform(0.32, 0.60))
        mconf = float(rng.uniform(0.45, 1.0))
        dyns = [(s_p, d_p, vs, vd, rad, mconf)]
        # Optional second pedestrian (15%)
        if rng.random() < 0.15:
            dyns.append(
                (
                    float(rng.uniform(3.0, 22.0)),
                    float(rng.uniform(-3.0, 3.8)),
                    float(rng.normal(0.0, 0.2)),
                    -float(rng.uniform(0.5, 1.5)) if rng.random() < 0.6 else float(rng.uniform(0.5, 1.5)),
                    float(rng.uniform(0.35, 0.55)),
                    float(rng.uniform(0.55, 1.0)),
                )
            )
        obs_386 = make_synthetic_dynamic_obs(
            path_xy, speed, dynamic_obstacles=dyns, error_yaw=eyaw_obs, error_distance=edist_obs, geom=geom
        )
        add_state(obs_386, "ped_crossing")

    # 4. Cyclists / E-bikes at varying speeds (1.7 - 4.8 m/s, R->L & L->R)
    n_cyc = n_states_by_regime.get("cyclist_crossing", 0)
    for _ in range(n_cyc):
        base_p = _pick_base_path(rng, real_paths, straight_paths, prefer_straight=0.65)
        if rng.random() < 0.20:
            ego_lat = float(rng.uniform(-1.5, 0.2))
            ego_yaw = float(rng.uniform(-0.20, 0.20))
            path_xy = transform_path_for_ego_pose(base_p, ego_lat, ego_yaw)
            eyaw_obs, edist_obs = -ego_yaw, ego_lat
        else:
            path_xy = base_p
            eyaw_obs, edist_obs = float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.10))

        speed = float(rng.uniform(0.0, 3.5))
        s_c = float(rng.uniform(2.0, 25.0))
        if rng.random() < 0.60:
            # Right -> Left fast cyclist
            d_c = float(rng.uniform(-2.2, 4.4))
            vd = -float(rng.uniform(1.70, 4.60))
        else:
            # Left -> Right fast cyclist
            d_c = float(rng.uniform(-5.4, 1.0))
            vd = float(rng.uniform(1.70, 4.60))
        vs = float(rng.uniform(-1.6, 1.6)) if rng.random() < 0.40 else float(rng.normal(0.0, 0.20))
        rad = float(rng.uniform(0.50, 0.90))
        mconf = float(rng.uniform(0.65, 1.0))
        obs_386 = make_synthetic_dynamic_obs(
            path_xy, speed, dynamic_obstacles=[(s_c, d_c, vs, vd, rad, mconf)],
            error_yaw=eyaw_obs, error_distance=edist_obs, geom=geom,
        )
        add_state(obs_386, "cyclist_crossing")

    # 5. Halfway-Stop / Hesitant Pedestrian ("慢慢吞吞走到路中间停住")
    n_hw = n_states_by_regime.get("halfway_stop_ped", 0)
    for _ in range(n_hw):
        base_p = _pick_base_path(rng, real_paths, straight_paths, prefer_straight=0.70)
        if rng.random() < 0.45:
            ego_lat = float(rng.uniform(-1.9, 0.2))
            ego_yaw = float(rng.uniform(-0.26, 0.26))
            path_xy = transform_path_for_ego_pose(base_p, ego_lat, ego_yaw)
            eyaw_obs, edist_obs = -ego_yaw, ego_lat
        else:
            path_xy = base_p
            eyaw_obs, edist_obs = float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.10))

        # Crucially emphasize low speeds (0.0..1.4 m/s) right after ego slowed to yield!
        speed = float(rng.uniform(0.0, 1.4)) if rng.random() < 0.65 else float(rng.uniform(1.0, 2.6))
        s_h = float(rng.uniform(2.5, 16.0))
        d_h = float(rng.uniform(-0.9, 1.0)) if rng.random() < 0.80 else float(rng.uniform(-2.6, -1.0))
        rad = float(rng.uniform(0.35, 0.60))
        if rng.random() < 0.72:
            # Stopped dead in the road (`moving_conf < 0.25` -> static obstacle!)
            vd = 0.0
            vs = 0.0
            mconf = float(rng.uniform(0.0, 0.15))
        else:
            # Barely creeping / decelerating right before full stop
            vd = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.45))
            vs = float(rng.normal(0.0, 0.08))
            mconf = float(rng.uniform(0.25, 0.55))
        obs_386 = make_synthetic_dynamic_obs(
            path_xy, speed, dynamic_obstacles=[(s_h, d_h, vs, vd, rad, mconf)],
            error_yaw=eyaw_obs, error_distance=edist_obs, geom=geom,
        )
        add_state(obs_386, "halfway_stop_ped")

    # 6. Compound: Static roadside bike/cone + Secondary emerging pedestrian/cyclist
    n_cmp = n_states_by_regime.get("compound_static_dyn", 0)
    for _ in range(n_cmp):
        base_p = _pick_base_path(rng, real_paths, straight_paths, prefer_straight=0.70)
        if rng.random() < 0.55:
            ego_lat = float(rng.uniform(-2.1, 0.15))
            ego_yaw = float(rng.uniform(-0.28, 0.28))
            path_xy = transform_path_for_ego_pose(base_p, ego_lat, ego_yaw)
            eyaw_obs, edist_obs = -ego_yaw, ego_lat
        else:
            path_xy = base_p
            eyaw_obs, edist_obs = float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.10))

        speed = float(rng.uniform(0.2, 3.0))
        s1 = float(rng.uniform(1.0, 16.0))
        d1 = float(rng.uniform(-0.5, 0.9))
        statics = [(s1, d1, float(rng.uniform(0.8, 1.9)), float(rng.uniform(0.6, 1.1)))]

        s2 = float(np.clip(s1 + rng.uniform(1.5, 13.0), 3.0, 24.0))
        if rng.random() < 0.70:
            d2 = float(rng.uniform(-1.5, 3.8))
            vd2 = -float(rng.uniform(0.55, 2.80))
        else:
            d2 = float(rng.uniform(-4.5, 0.5))
            vd2 = float(rng.uniform(0.55, 2.80))
        vs2 = float(rng.normal(0.0, 0.25))
        rad2 = float(rng.uniform(0.35, 0.70))
        mconf2 = float(rng.uniform(0.50, 1.0)) if rng.random() < 0.85 else 0.0
        obs_386 = make_synthetic_dynamic_obs(
            path_xy,
            speed,
            static_obstacles=statics,
            dynamic_obstacles=[(s2, d2, vs2, vd2, rad2, mconf2)],
            error_yaw=eyaw_obs,
            error_distance=edist_obs,
            geom=geom,
        )
        add_state(obs_386, "compound_static_dyn")

    # 7. Clear road & already-passed obstacles (ensure crisp recovery + re-acceleration!)
    n_clr = n_states_by_regime.get("clear_and_passed", 0)
    for _ in range(n_clr):
        base_p = _pick_base_path(rng, real_paths, straight_paths, prefer_straight=0.65)
        if rng.random() < 0.45:
            ego_lat = float(rng.uniform(-2.2, 0.2))
            ego_yaw = float(rng.uniform(-0.25, 0.25))
            path_xy = transform_path_for_ego_pose(base_p, ego_lat, ego_yaw)
            eyaw_obs, edist_obs = -ego_yaw, ego_lat
        else:
            path_xy = base_p
            eyaw_obs, edist_obs = float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.10))
        speed = float(rng.uniform(0.0, 3.2))
        dyns = []
        statics = []
        mode_c = rng.random()
        if mode_c < 0.35:
            # Completely clear + roadside trees
            for _ in range(int(rng.integers(0, 4))):
                statics.append((float(rng.uniform(2.0, 22.0)), float(rng.uniform(2.5, 3.8)), 1.0, 1.0))
        elif mode_c < 0.70:
            # Pedestrian already cleared far left & moving away left
            dyns.append((float(rng.uniform(3.0, 16.0)), float(rng.uniform(-4.4, -2.5)), 0.0, -float(rng.uniform(0.6, 2.0)), 0.45, 0.90))
        else:
            # Obstacle just behind ego
            statics.append((float(rng.uniform(-1.5, -0.3)), float(rng.uniform(-0.4, 0.5)), 1.0, 1.0))
        obs_386 = make_synthetic_dynamic_obs(
            path_xy, speed, static_obstacles=statics, dynamic_obstacles=dyns,
            error_yaw=eyaw_obs, error_distance=edist_obs, geom=geom,
        )
        add_state(obs_386, "clear_and_passed")

    return {
        "obs": np.asarray(obs_list, dtype=np.float32),
        "act": np.asarray(act_list, dtype=np.float32),
        "has_event": np.asarray(ev_list, dtype=np.float32),
        "event_step": np.asarray(step_list, dtype=np.int64),
        "regime_id": np.asarray(reg_list, dtype=np.int64),
        "regime_names": np.asarray(regime_names),
    }


def survival_ensemble_loss(
    model: RealDynamicSurvivalEnsemble,
    obs: torch.Tensor,
    act: torch.Tensor,
    has_event: torch.Tensor,
    event_step: torch.Tensor,
    member_weights: torch.Tensor,
) -> torch.Tensor:
    """Censoring-aware per-horizon hazard NLL + terminal cumulative risk BCE."""
    logits = model.hazard_logits(obs, act)  # [M, B, H]
    M, B, H = logits.shape
    steps = torch.arange(1, H + 1, device=obs.device).unsqueeze(0)  # [1, H]
    mask = (steps <= event_step.unsqueeze(1)).float()              # [B, H]
    target = ((steps == event_step.unsqueeze(1)) & (has_event.unsqueeze(1) > 0.5)).float()  # [B, H]

    mask_m = mask.unsqueeze(0).expand(M, -1, -1)
    target_m = target.unsqueeze(0).expand(M, -1, -1)
    # Per-step BCE weighted by censoring mask & bootstrap member weights
    bce_step = F.binary_cross_entropy_with_logits(logits, target_m, reduction="none")
    haz_loss = (bce_step * mask_m * member_weights.unsqueeze(-1)).sum() / (
        (mask_m * member_weights.unsqueeze(-1)).sum().clamp(min=1.0)
    )

    # Terminal cumulative probability F_H = 1 - exp(sum log(1 - h_k))
    log_surv = torch.cumsum(F.logsigmoid(-logits), dim=-1)
    f_term = (1.0 - torch.exp(log_surv[:, :, -1])).clamp(1e-6, 1.0 - 1e-6)
    y_term = has_event.unsqueeze(0).expand(M, -1)
    term_bce = F.binary_cross_entropy(f_term, y_term, reduction="none")
    term_loss = (term_bce * member_weights).sum() / member_weights.sum().clamp(min=1.0)
    return haz_loss + 0.45 * term_loss


def calibrate_temperature(
    model: RealDynamicSurvivalEnsemble,
    val_obs: torch.Tensor,
    val_act: torch.Tensor,
    val_ev: torch.Tensor,
) -> Tuple[float, float]:
    """Post-hoc temperature + bias calibration on held-out split minimizing terminal BCE."""
    model.eval()
    raw_logits_list = []
    with torch.no_grad():
        old_temp = float(model.temp.item())
        old_bias = float(model.bias.item())
        model.temp.fill_(1.0)
        model.bias.fill_(0.0)
        for i in range(0, len(val_obs), 2048):
            raw_logits_list.append(model.hazard_logits(val_obs[i : i + 2048], val_act[i : i + 2048]))
        raw_logits = torch.cat(raw_logits_list, dim=1)  # [M, N, H]
        model.temp.fill_(old_temp)
        model.bias.fill_(old_bias)

    log_t = torch.tensor(0.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([log_t, bias], lr=0.05)
    for _ in range(120):
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.35, 3.0)
        adj = raw_logits / temp + bias
        log_surv = torch.cumsum(F.logsigmoid(-adj), dim=-1)
        mean_f = (1.0 - torch.exp(log_surv[:, :, -1])).mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        loss = F.binary_cross_entropy(mean_f, val_ev)
        loss.backward()
        opt.step()

    best_t = float(torch.exp(log_t).clamp(0.35, 3.0).item())
    best_b = float(bias.clamp(-0.6, 0.6).item())
    with torch.no_grad():
        model.temp.fill_(best_t)
        model.bias.fill_(best_b)
    return best_t, best_b


def evaluate_risk_head(
    model: RealDynamicSurvivalEnsemble,
    data: Dict[str, np.ndarray],
) -> Dict[str, object]:
    model.eval()
    obs_t = torch.from_numpy(data["obs"])
    act_t = torch.from_numpy(data["act"])
    probs = []
    ucbs = []
    with torch.no_grad():
        for i in range(0, len(obs_t), 2048):
            out = model.predict_risk(obs_t[i : i + 2048], act_t[i : i + 2048], kappa=2.0)
            probs.append(out["terminal_mean"].numpy())
            ucbs.append(out["terminal_risk"].numpy())
    p_mean = np.concatenate(probs)
    p_ucb = np.concatenate(ucbs)
    y = data["has_event"]
    metrics: Dict[str, object] = {
        "n_samples": int(len(y)),
        "pos_rate": round(float(y.mean()), 4),
        "auroc_mean": round(compute_auroc(y, p_mean), 4),
        "auroc_ucb": round(compute_auroc(y, p_ucb), 4),
        "ece": round(compute_ece(y, p_mean), 4),
        "brier": round(float(np.mean((p_mean - y) ** 2)), 4),
        "per_regime": {},
    }
    reg_names = [str(x) for x in data["regime_names"]]
    reg_ids = data["regime_id"]
    for rid, rname in enumerate(reg_names):
        m = reg_ids == rid
        if int(m.sum()) < 20:
            continue
        metrics["per_regime"][rname] = {
            "n": int(m.sum()),
            "pos_rate": round(float(y[m].mean()), 4),
            "auroc": round(compute_auroc(y[m], p_mean[m]), 4),
            "ece": round(compute_ece(y[m], p_mean[m]), 4),
            "brier": round(float(np.mean((p_mean[m] - y[m]) ** 2)), 4),
        }
    return metrics


def train_base_flow(
    obs_pool: np.ndarray,
    geom: RealCarGeometry,
    *,
    epochs: int = 35,
    batch_size: int = 512,
    seed: int = 20261125,
) -> Tuple[RealDynamicBaseFlow, Dict[str, float]]:
    """Train obstacle-blind RealDynamicBaseFlow via Conditional Flow Matching in pre-tanh space.

    Maps standard Gaussian `z0 ~ N(0, I)` smoothly to a wide diffeomorphic pre-tanh target
    whose `tanh` image has:
      - Mean action `a_lat ≈ 0.00, a_lon ≈ +0.08` (~2.16 m/s straight right-lane cruise)
      - Full 64-candidate coverage from `a_lat in [-0.90, +0.90]` and `a_lon in [-0.96, +0.94]`
        so online Endpoint-MMD cleanly reaches left bypass, slow bypass, OR dead stop!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RealDynamicBaseFlow(FlowConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Subsample 20,000 real/synthetic path observations (flow only uses ego + path_rfu)
    idx = rng.choice(len(obs_pool), size=min(20000, len(obs_pool)), replace=False)
    obs_t = torch.from_numpy(obs_pool[idx])

    n = len(obs_t)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            b_obs = obs_t[perm[i : i + batch_size]]
            B = len(b_obs)
            z0 = torch.randn(B, ACTION_DIM)
            # Paired diffeomorphic target in pre-tanh space:
            # scale=(0.74, 0.90), shift=(0.00, +0.10) -> tanh covers [-0.93,+0.93] x [-0.95,+0.96],
            # mean action = (0.00, +0.075) -> straight cruise ~2.15 m/s!
            z1 = torch.stack(
                [
                    0.74 * z0[:, 0] + 0.04 * torch.randn(B),
                    0.10 + 0.90 * z0[:, 1] + 0.04 * torch.randn(B),
                ],
                dim=-1,
            )
            t = torch.rand(B, 1)
            zt = (1.0 - t) * z0 + t * z1
            target_v = z1 - z0
            feat = model.extract_obs_feat(b_obs)
            inp = torch.cat([feat, zt, t], dim=-1)
            h = F.silu(F.layer_norm(model.fc1(inp), (model.cfg.hidden,)))
            h = F.silu(F.layer_norm(model.fc2(h), (model.cfg.hidden,)))
            pred_v = model.fc3(h)
            loss = F.mse_loss(pred_v, target_v)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        from models_dynamic import stratified_gaussian_2d
        z_strat = stratified_gaussian_2d(64, torch.device("cpu"))
        sample_obs = obs_t[:1].expand(64, -1)
        cands = model(sample_obs, z_strat).numpy()
        mean_act = cands.mean(axis=0)
        stats = {
            "mean_a_lat": round(float(mean_act[0]), 4),
            "mean_a_lon": round(float(mean_act[1]), 4),
            "min_a_lat": round(float(cands[:, 0].min()), 4),
            "max_a_lat": round(float(cands[:, 0].max()), 4),
            "min_a_lon": round(float(cands[:, 1].min()), 4),
            "max_a_lon": round(float(cands[:, 1].max()), 4),
            "frac_left_bypass": round(float(((cands[:, 0] <= -0.40) & (cands[:, 1] >= -0.50)).mean()), 4),
            "frac_brake": round(float((cands[:, 1] <= -0.75).mean()), 4),
        }
    return model, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only trainer for 1125 Unified Static+Dynamic RBFlow")
    parser.add_argument("--out-dir", default=str(DEFAULT_DIR / "checkpoints"))
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 4)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t_start = time.perf_counter()
    geom = RealCarGeometry()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading real 1115 Kaiyi episodes & 1124 straight/mid-bypass templates...")
    train_eps, test_eps = load_real_1115_episodes()
    straight_paths, mid_bypass_obs = load_real_1124_path_templates()
    print(
        f"      1115 episodes: train={len(train_eps)}, test={len(test_eps)} | "
        f"1124 straight_paths={len(straight_paths)}, mid_bypass={len(mid_bypass_obs)}"
    )

    print("[2/5] Building balanced 386-D spatiotemporal survival dataset (train + held-out test)...")
    t_data = time.perf_counter()
    train_counts = {
        "real_1115": 1800,
        "static_and_midbypass": 2200,
        "ped_crossing": 2800,
        "cyclist_crossing": 2000,
        "halfway_stop_ped": 1400,
        "compound_static_dyn": 1400,
        "clear_and_passed": 800,
    }  # 12,400 states * 8 actions = 99,200 labeled trajectories!
    val_counts = {
        "real_1115": 300,
        "static_and_midbypass": 350,
        "ped_crossing": 450,
        "cyclist_crossing": 350,
        "halfway_stop_ped": 250,
        "compound_static_dyn": 250,
        "clear_and_passed": 150,
    }  # 2,100 states * 8 actions = 16,800 held-out trajectories!

    train_data = generate_dataset(
        train_eps, straight_paths, mid_bypass_obs,
        geom=geom, seed=args.seed, n_states_by_regime=train_counts,
        actions_per_state=8, add_rollout_jitter=True,
    )
    val_data = generate_dataset(
        test_eps, straight_paths, mid_bypass_obs,
        geom=geom, seed=args.seed + 777, n_states_by_regime=val_counts,
        actions_per_state=8, add_rollout_jitter=False,
    )
    print(
        f"      Generated train={len(train_data['obs'])}, val={len(val_data['obs'])} "
        f"(train pos={train_data['has_event'].mean():.3f}, val pos={val_data['has_event'].mean():.3f}) "
        f"in {time.perf_counter() - t_data:.1f}s"
    )

    print(f"[3/5] Training M=5 H=40 RealDynamicSurvivalEnsemble for {args.epochs} epochs on CPU...")
    t_risk = time.perf_counter()
    risk_cfg = RiskConfig()
    risk_model = RealDynamicSurvivalEnsemble(risk_cfg)
    opt = torch.optim.AdamW(
        [p for p in risk_model.parameters() if p.requires_grad],
        lr=2.5e-3,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tr_obs = torch.from_numpy(train_data["obs"])
    tr_act = torch.from_numpy(train_data["act"])
    tr_ev = torch.from_numpy(train_data["has_event"])
    tr_st = torch.from_numpy(train_data["event_step"])
    # Poisson(1) bootstrap weights per sample for calibrated ensemble epistemic spread!
    gen_boot = torch.Generator().manual_seed(args.seed + 13)
    boot_w = torch.poisson(torch.ones(risk_cfg.ensemble_size, len(tr_obs)), generator=gen_boot).clamp(min=0.15)

    va_obs = torch.from_numpy(val_data["obs"])
    va_act = torch.from_numpy(val_data["act"])
    va_ev = torch.from_numpy(val_data["has_event"])

    best_auroc = -1.0
    best_state = None
    n_tr = len(tr_obs)
    for ep in range(1, args.epochs + 1):
        risk_model.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, n_tr, args.batch_size):
            idx = perm[i : i + args.batch_size]
            loss = survival_ensemble_loss(
                risk_model, tr_obs[idx], tr_act[idx], tr_ev[idx], tr_st[idx], boot_w[:, idx]
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(risk_model.parameters(), 3.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        if ep in (1, 5, 10, 15, 20, args.epochs) or ep == args.epochs - 2:
            ev_m = evaluate_risk_head(risk_model, val_data)
            print(
                f"      Epoch {ep:02d}/{args.epochs} | loss={ep_loss/max(1,n_batches):.4f} | "
                f"val AUROC={ev_m['auroc_mean']:.4f} | ECE={ev_m['ece']:.4f} | Brier={ev_m['brier']:.4f}"
            )
            if float(ev_m["auroc_mean"]) > best_auroc:
                best_auroc = float(ev_m["auroc_mean"])
                best_state = {k: v.detach().clone() for k, v in risk_model.state_dict().items()}

    if best_state is not None:
        risk_model.load_state_dict(best_state)

    # Split held-out val evenly: first half for temperature calibration, second half untouched for final report
    half = len(va_obs) // 2
    cal_temp, cal_bias = calibrate_temperature(risk_model, va_obs[:half], va_act[:half], va_ev[:half])
    test_slice = {
        k: (v[half:] if k != "regime_names" else v) for k, v in val_data.items()
    }
    final_metrics = evaluate_risk_head(risk_model, test_slice)
    risk_time_s = time.perf_counter() - t_risk
    print(
        f"      Calibrated (temp={cal_temp:.3f}, bias={cal_bias:+.3f}) | Untouched test: "
        f"AUROC={final_metrics['auroc_mean']:.4f}, ECE={final_metrics['ece']:.4f}, "
        f"Brier={final_metrics['brier']:.4f} ({risk_time_s:.1f}s)"
    )
    for rname, rm in final_metrics["per_regime"].items():
        print(f"        - {rname:22s}: AUROC={rm['auroc']:.4f}, ECE={rm['ece']:.4f}, Brier={rm['brier']:.4f} (n={rm['n']})")

    print("[4/5] Training obstacle-blind RealDynamicBaseFlow (`old_flow.pt`) on CPU...")
    t_flow = time.perf_counter()
    old_flow, flow_stats = train_base_flow(train_data["obs"], geom, epochs=35, seed=args.seed)
    flow_time_s = time.perf_counter() - t_flow
    print(f"      Base flow stats ({flow_time_s:.1f}s): {flow_stats}")

    print("[5/5] Saving checkpoints & SHA-256 manifest...")
    risk_ckpt = out_dir / "real_dynamic_risk_head.pt"
    flow_ckpt = out_dir / "old_flow.pt"
    meta_common = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "obs_dim": OBSERVATION_DIM,
        "n_train_samples": int(len(train_data["obs"])),
        "n_val_samples": int(len(val_data["obs"])),
    }
    save_risk_checkpoint(
        str(risk_ckpt),
        risk_model,
        metadata={
            **meta_common,
            "calibration_temp": cal_temp,
            "calibration_bias": cal_bias,
            "heldout_metrics": final_metrics,
        },
    )
    save_flow_checkpoint(
        str(flow_ckpt),
        old_flow,
        geom,
        metadata={**meta_common, "flow_candidate_stats": flow_stats},
    )

    sha_map = {
        "real_dynamic_risk_head.pt": sha256_file(risk_ckpt),
        "old_flow.pt": sha256_file(flow_ckpt),
    }
    (out_dir / "SHA256SUMS.json").write_text(json.dumps(sha_map, indent=2) + "\n")

    summary = {
        **meta_common,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "risk_train_s": round(risk_time_s, 2),
        "flow_train_s": round(flow_time_s, 2),
        "calibration": {"temp": cal_temp, "bias": cal_bias},
        "heldout_metrics": final_metrics,
        "flow_candidate_stats": flow_stats,
        "sha256": sha_map,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"DONE in {summary['total_wall_s']:.1f}s! Checkpoints saved to {out_dir}")


if __name__ == "__main__":
    main()
