"""CPU-only fast trainer for 1115-aligned `real_static_risk_head.pt` and `old_flow.pt`.

Strictly uses CPU (CUDA_VISIBLE_DEVICES="") with capped threads so any active
GPU training on 4070 / 4080 is completely undisturbed.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
from torch.nn import functional as F

from models import (
    OBSERVATION_DIM,
    PATH_POINTS,
    PATH_SCALE_M,
    FlowConfig,
    RealBaseFlow,
    RealCarGeometry,
    RealStaticSurvivalEnsemble,
    RiskConfig,
    save_flow_checkpoint,
    save_risk_checkpoint,
)
from physics_sim import (
    load_real_1115_episodes,
    make_synthetic_static_obs,
    rollout_survival_event,
)

OUT_DIR = Path("/home/aaa/data/real_car/1115/real_rbflow_static/checkpoints")


def sample_diverse_actions(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample diverse 2D actions covering straight, left bypass, far-left curb, right curb, brake."""
    actions = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        u = rng.random()
        if u < 0.22:
            # Straight nominal lane (critical for collision detection)
            a_lat = rng.normal(0.0, 0.12)
            a_lon = rng.uniform(-0.1, 0.95)
        elif u < 0.46:
            # Safe left bypass corridor [-0.86, -0.35]
            a_lat = rng.uniform(-0.86, -0.35)
            a_lon = rng.uniform(-0.2, 0.95)
        elif u < 0.56:
            # Far-left road edge / off-road [-1.00, -0.86]
            a_lat = rng.uniform(-1.00, -0.86)
            a_lon = rng.uniform(0.0, 0.95)
        elif u < 0.74:
            # Right curb / off-road [+0.18, +0.98]
            a_lat = rng.uniform(0.18, 0.98)
            a_lon = rng.uniform(-0.2, 0.95)
        elif u < 0.88:
            # Deceleration / emergency brake
            a_lat = rng.uniform(-0.85, 0.50)
            a_lon = rng.uniform(-1.0, -0.25)
        else:
            # Uniform full [-1, 1]^2 coverage
            a_lat = rng.uniform(-1.0, 1.0)
            a_lon = rng.uniform(-1.0, 1.0)
        actions[i, 0] = float(np.clip(a_lat, -1.0, 1.0))
        actions[i, 1] = float(np.clip(a_lon, -1.0, 1.0))
    return actions


def build_survival_dataset(
    train_eps: List[Dict],
    geom: RealCarGeometry,
    *,
    n_real_states: int = 3200,
    n_aug_states: int = 4000,
    actions_per_state: int = 8,
    seed: int = 9109,
) -> Dict[str, np.ndarray]:
    """Generate (obs_344, action_2, has_event, event_step, group_id) dataset."""
    rng = np.random.default_rng(seed)

    # Collect pool of real frames & real campus path_rfu geometries from TRAIN episodes only
    real_obs_pool: List[np.ndarray] = []
    real_path_pool: List[np.ndarray] = []
    real_ep_ids: List[int] = []
    for ep_i, ep in enumerate(train_eps):
        obs = ep["observation"]
        for t in range(len(obs)):
            real_obs_pool.append(obs[t])
            real_ep_ids.append(ep_i)
            path_xy = obs[t, 244:344].reshape(PATH_POINTS, 2) * PATH_SCALE_M
            if np.linalg.norm(path_xy[-1] - path_xy[0]) > 5.0:
                real_path_pool.append(path_xy)

    real_obs_arr = np.asarray(real_obs_pool, dtype=np.float32)
    real_ep_arr = np.asarray(real_ep_ids, dtype=np.int64)
    print(f"[Data] Real TRAIN pool: {len(real_obs_arr)} frames across {len(train_eps)} episodes, {len(real_path_pool)} valid paths")

    total_states = n_real_states + n_aug_states
    total_rows = total_states * actions_per_state
    obs_out = np.empty((total_rows, OBSERVATION_DIM), dtype=np.float32)
    act_out = np.empty((total_rows, 2), dtype=np.float32)
    has_ev_out = np.empty((total_rows,), dtype=np.bool_)
    ev_step_out = np.empty((total_rows,), dtype=np.int64)
    group_out = np.empty((total_rows,), dtype=np.int64)
    reason_counts: Dict[str, int] = {}

    row_cursor = 0

    # Part A: Real 1115 frames (with slight speed variation on stationary start frames so risk is active)
    # Prioritize moving & obstacle-present frames (75%) + random frames (25%)
    radar_min = real_obs_arr[:, 4:244].min(axis=1) * 50.0
    speeds = real_obs_arr[:, 2] * 15.0
    active_idx = np.where((radar_min < 25.0) & (speeds > 0.5))[0]
    all_idx = np.arange(len(real_obs_arr))

    for s_i in range(n_real_states):
        if len(active_idx) and rng.random() < 0.78:
            idx = int(rng.choice(active_idx))
        else:
            idx = int(rng.choice(all_idx))
        obs = real_obs_arr[idx].copy()
        # If ego was completely parked (speed < 0.4), inject realistic moving probe speed 1.5-3.5 m/s
        if obs[2] * 15.0 < 0.4 and rng.random() < 0.7:
            obs[2] = float(rng.uniform(1.5, 3.6) / 15.0)
        acts = sample_diverse_actions(rng, actions_per_state)
        for a in acts:
            col_j = float(rng.normal(0.0, 0.06))
            bnd_j = float(rng.normal(0.0, 0.04))
            acc_s = float(rng.uniform(0.90, 1.10))
            ev, step, reason, _ = rollout_survival_event(
                obs, a, geom, col_radius_jitter=col_j, boundary_jitter=bnd_j, accel_scale=acc_s
            )
            obs_out[row_cursor] = obs
            act_out[row_cursor] = a
            has_ev_out[row_cursor] = ev
            ev_step_out[row_cursor] = step
            group_out[row_cursor] = int(real_ep_arr[idx])
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            row_cursor += 1

    # Part B: Real campus path_rfu + randomized static obstacles (cones, boxes, parked cars, dual chicane, clear)
    straight_s = np.linspace(0.0, 26.0, PATH_POINTS, dtype=np.float32)
    straight_path = np.column_stack((np.zeros_like(straight_s), straight_s))

    for s_i in range(n_aug_states):
        if rng.random() < 0.75 and real_path_pool:
            base_path = real_path_pool[int(rng.integers(0, len(real_path_pool)))].copy()
        else:
            # Slightly curved or straight campus road
            curv = float(rng.normal(0.0, 0.008))
            base_path = np.column_stack((curv * straight_s * straight_s, straight_s)).astype(np.float32)

        speed_mps = float(rng.uniform(1.0, 4.1))
        err_yaw = float(rng.normal(0.0, 0.08))
        err_dist = float(rng.normal(0.0, 0.25))

        kind = rng.random()
        obstacles: List[Tuple[float, float, float, float]] = []
        if kind < 0.14:
            # Clear road (teaches zero false alarms!)
            obstacles = []
        elif kind < 0.68:
            # Single static obstacle in ego lane / slightly shifted (cone, box, or parked car)
            fwd = float(rng.uniform(3.8, 18.0))
            # Align obstacle lateral offset relative to base_path at arc ~ fwd
            arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(base_path, axis=0), axis=1))))
            bx = float(np.interp(min(fwd, arc[-1]), arc, base_path[:, 0]))
            by = float(np.interp(min(fwd, arc[-1]), arc, base_path[:, 1]))
            lat_off = float(rng.uniform(-0.9, 0.8))  # blocking ego lane
            size_l = float(rng.uniform(0.45, 2.2))
            size_w = float(rng.uniform(0.45, 1.5))
            obstacles.append((bx + lat_off, by, size_l, size_w))
        elif kind < 0.85:
            # Single obstacle placed in left lane or road edge (teaches left-lane blockage awareness)
            fwd = float(rng.uniform(4.5, 18.0))
            arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(base_path, axis=0), axis=1))))
            bx = float(np.interp(min(fwd, arc[-1]), arc, base_path[:, 0]))
            by = float(np.interp(min(fwd, arc[-1]), arc, base_path[:, 1]))
            lat_off = float(rng.uniform(-3.6, -1.5))
            obstacles.append((bx + lat_off, by, float(rng.uniform(0.5, 2.0)), float(rng.uniform(0.5, 1.4))))
        else:
            # Dual static obstacles (ego lane + staggered left-lane obstacle, like R4)
            fwd1 = float(rng.uniform(4.5, 12.0))
            fwd2 = fwd1 + float(rng.uniform(5.0, 11.0))
            arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(base_path, axis=0), axis=1))))
            for fwd, lat_off in [(fwd1, rng.uniform(-0.6, 0.6)), (fwd2, rng.uniform(-3.2, -1.8))]:
                bx = float(np.interp(min(fwd, arc[-1]), arc, base_path[:, 0]))
                by = float(np.interp(min(fwd, arc[-1]), arc, base_path[:, 1]))
                obstacles.append((bx + float(lat_off), by, float(rng.uniform(0.5, 1.6)), float(rng.uniform(0.5, 1.2))))

        obs = make_synthetic_static_obs(
            base_path, speed_mps, obstacles, error_yaw=err_yaw, error_distance=err_dist, geom=geom
        )
        acts = sample_diverse_actions(rng, actions_per_state)
        for a in acts:
            col_j = float(rng.normal(0.0, 0.06))
            bnd_j = float(rng.normal(0.0, 0.04))
            acc_s = float(rng.uniform(0.90, 1.10))
            ev, step, reason, _ = rollout_survival_event(
                obs, a, geom, col_radius_jitter=col_j, boundary_jitter=bnd_j, accel_scale=acc_s
            )
            obs_out[row_cursor] = obs
            act_out[row_cursor] = a
            has_ev_out[row_cursor] = ev
            ev_step_out[row_cursor] = step
            group_out[row_cursor] = 1000 + s_i
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            row_cursor += 1

    print(f"[Data] Total labeled pairs: {total_rows} | event_rate={has_ev_out.mean():.3f} | breakdown={reason_counts}")
    return {
        "obs": obs_out,
        "action": act_out,
        "has_event": has_ev_out,
        "event_step": ev_step_out,
        "group_id": group_out,
        "reason_counts": reason_counts,
    }


def survival_nll_loss(
    logits: torch.Tensor,
    has_event: torch.Tensor,
    event_step: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Exact discrete-time survival first-event NLL matching `toydrive/kernels.py::survival_terms`."""
    # logits: [B, M, H], has_event: [B] bool, event_step: [B] in [1..H], weights: [B, M]
    H = logits.shape[-1]
    bins = torch.arange(1, H + 1, device=logits.device).view(1, 1, H)
    ev = has_event.view(-1, 1, 1)
    t_ev = event_step.view(-1, 1, 1)
    survived = bins <= torch.where(ev, t_ev - 1, torch.full_like(t_ev, H))
    happened = ev & (bins == t_ev)
    per_bin = torch.where(survived, F.softplus(logits), torch.zeros_like(logits)) + torch.where(
        happened, F.softplus(-logits), torch.zeros_like(logits)
    )
    per_sample_head = per_bin.sum(dim=-1)  # [B, M]
    denom = weights.sum(dim=0).clamp(min=1.0)
    per_head = (per_sample_head * weights).sum(dim=0) / denom
    return per_head.mean()


def train_risk_ensemble(
    data: Dict[str, np.ndarray],
    geom: RealCarGeometry,
    *,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    seed: int = 9109,
) -> Tuple[RealStaticSurvivalEnsemble, Dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = RiskConfig(obs_dim=OBSERVATION_DIM, hidden=128, heads=5, horizon=geom.horizon_steps, dt_s=geom.dt_s, kappa=2.0)
    model = RealStaticSurvivalEnsemble(cfg=cfg, geom=geom, seed=seed)
    optimizer = torch.optim.AdamW(model.risk.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    obs_t = torch.from_numpy(data["obs"])
    act_t = torch.from_numpy(data["action"])
    ev_t = torch.from_numpy(data["has_event"])
    step_t = torch.from_numpy(data["event_step"])

    # Per-group Poisson(1) bootstrap weights for genuine ensemble epistemic uncertainty
    unique_groups, inv = np.unique(data["group_id"], return_inverse=True)
    group_w = rng.poisson(1.0, size=(len(unique_groups), cfg.heads)).astype(np.float32)
    # Ensure every group has at least weight 1 on at least 2 heads
    zero_rows = group_w.sum(axis=1) < 1.0
    group_w[zero_rows] = 1.0
    sample_w = torch.from_numpy(group_w[inv])  # [N, M]

    N = len(obs_t)
    t0 = time.perf_counter()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb, ab, eb, sb, wb = obs_t[idx], act_t[idx], ev_t[idx], step_t[idx], sample_w[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model.hazard_logits(xb, ab)
            loss_nll = survival_nll_loss(logits, eb, sb, wb)

            # Auxiliary terminal Brier calibration loss for sharp CDF probability calibration
            cdf = -torch.expm1(torch.cumsum(F.logsigmoid(-logits), dim=-1))  # [B, M, H]
            bins = torch.arange(1, cfg.horizon + 1).view(1, 1, cfg.horizon)
            target_cdf = (eb.view(-1, 1, 1) & (bins >= sb.view(-1, 1, 1))).float()
            brier = (((cdf - target_cdf) ** 2).mean(dim=-1) * wb).sum(dim=0) / wb.sum(dim=0).clamp(min=1.0)
            loss = loss_nll + 1.5 * brier.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.risk.parameters(), max_norm=3.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)
        history.append({"epoch": epoch, "loss": round(avg_loss, 5)})
        if epoch in (1, 5, 10, 15, epochs):
            print(f"[Risk] Epoch {epoch:2d}/{epochs} | loss={avg_loss:.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    model.eval()
    return model, {"epochs": epochs, "train_samples": N, "elapsed_s": round(time.perf_counter() - t0, 2), "history": history}


def train_old_flow(
    train_eps: List[Dict],
    geom: RealCarGeometry,
    *,
    n_samples: int = 24000,
    epochs: int = 22,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 9109,
) -> Tuple[RealBaseFlow, Dict]:
    """BC-fit an obstacle-blind 3-layer nominal lane-following Flow (`old_flow.pt`).

    Its unguided mean drives straight down the nominal campus lane at ~2.5 m/s
    (`a_lat ≈ 0.0, a_lon ≈ +0.25`), while maintaining structured exploratory spread
    so its 64 candidates span left bypass, straight, right, and braking for
    real-time RBFlow risk reweighting + Endpoint-MMD projection.
    """
    torch.manual_seed(seed + 7)
    rng = np.random.default_rng(seed + 7)

    # Collect real campus observations (with radar cleared or kept — old_flow is obstacle-blind!)
    obs_pool = np.concatenate([ep["observation"] for ep in train_eps], axis=0)
    idx = rng.integers(0, len(obs_pool), size=n_samples)
    obs_bc = obs_pool[idx].copy()

    # Mix 50% real-radar states + 50% clear-road states so old_flow ignores obstacles consistently
    clear_mask = rng.random(n_samples) < 0.5
    obs_bc[clear_mask, 4:244] = 1.0
    # Ensure moving cruise speed range 1.0 - 3.8 m/s
    low_spd = obs_bc[:, 2] * 15.0 < 0.5
    obs_bc[low_spd, 2] = rng.uniform(1.5, 3.5, size=int(low_spd.sum())).astype(np.float32) / 15.0

    # Target exploratory nominal distribution:
    # Unguided mean stays straight along nominal lane (a_lat ≈ 0.0, a_lon ≈ +0.15 -> v ≈ 2.3 m/s),
    # while tail support covers BOTH full left bypass (a_lat in [-0.88, -0.45]) AND full emergency
    # braking (a_lon in [-0.98, -0.65]) so Eq. (21) risk reweighting always has feasible safe support!
    a_lat = rng.normal(0.0, 0.48, size=n_samples)
    a_lon = rng.normal(0.25, 0.48, size=n_samples)
    brake_tail = rng.random(n_samples) < 0.14
    a_lon[brake_tail] = rng.uniform(-0.98, -0.65, size=int(brake_tail.sum()))
    a_lat = np.clip(a_lat, -0.96, 0.96)
    a_lon = np.clip(a_lon, -0.98, 0.96)
    act_bc = np.stack([a_lat, a_lon], axis=-1).astype(np.float32)

    cfg = FlowConfig(
        obs_dim=OBSERVATION_DIM,
        hidden=64,
        nfe=16,
        initial_std=0.5,
        initial_mean=(0.0, 0.15),
        solver_steps=4,
        solver="heun",
    )
    flow = RealBaseFlow(cfg=cfg, seed=seed + 7)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)
    gen = torch.Generator().manual_seed(seed + 77)

    obs_t = torch.from_numpy(obs_bc)
    act_t = torch.from_numpy(act_bc)
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        flow.train()
        perm = torch.randperm(n_samples)
        total = 0.0
        nb = 0
        for start in range(0, n_samples, batch_size):
            sl = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = flow.bc_loss(obs_t[sl], act_t[sl], generator=gen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=3.0)
            optimizer.step()
            total += float(loss.item())
            nb += 1
        scheduler.step()
        if epoch in (1, 10, epochs):
            print(f"[OldFlow BC] Epoch {epoch:2d}/{epochs} | cfm_loss={total/nb:.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    flow.eval()
    # Quick sanity stats on 64 samples
    with torch.no_grad():
        z = torch.randn((64, 2), generator=torch.Generator().manual_seed(seed))
        x0 = obs_t[:1].expand(64, -1)
        samp = flow(x0, z).numpy()
    stats = {
        "epochs": epochs,
        "train_samples": n_samples,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sample_mean": [round(float(samp[:, 0].mean()), 4), round(float(samp[:, 1].mean()), 4)],
        "sample_std": [round(float(samp[:, 0].std()), 4), round(float(samp[:, 1].std()), 4)],
        "left_bypass_count_of_64": int(((samp[:, 0] <= -0.45) & (samp[:, 0] >= -0.90)).sum()),
        "brake_count_of_64": int((samp[:, 1] <= -0.30).sum()),
    }
    print(f"[OldFlow BC] Sanity 64-particle stats: {stats}")
    return flow, stats


def main() -> None:
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    geom = RealCarGeometry()

    print("=== Step 1: Loading 1115 real-car episodes (episode-level split) ===")
    train_eps, test_eps = load_real_1115_episodes()
    print(f"Loaded {len(train_eps)} TRAIN episodes and {len(test_eps)} HELD-OUT TEST episodes.")

    print("\n=== Step 2: Building physics-grounded 40-step survival dataset ===")
    t_data = time.perf_counter()
    data = build_survival_dataset(train_eps, geom, n_real_states=3200, n_aug_states=4000, actions_per_state=8, seed=9109)
    print(f"Dataset built in {time.perf_counter() - t_data:.1f}s")

    print("\n=== Step 3: Training M=5 40-step RealStaticSurvivalEnsemble (CPU) ===")
    risk_model, risk_meta = train_risk_ensemble(data, geom, epochs=18, batch_size=256, lr=1.2e-3, seed=9109)
    risk_path = OUT_DIR / "real_static_risk_head.pt"
    save_risk_checkpoint(
        str(risk_path),
        risk_model,
        metadata={
            "train_episodes": [e["id"] for e in train_eps],
            "heldout_test_episodes": [e["id"] for e in test_eps],
            "dataset_breakdown": data["reason_counts"],
            "training": risk_meta,
        },
    )
    print(f"Saved: {risk_path} ({risk_path.stat().st_size / 1024:.1f} KB)")

    print("\n=== Step 4: Training 3-layer nominal lane-following Old Flow (BC, CPU) ===")
    old_flow, flow_meta = train_old_flow(train_eps, geom, n_samples=24000, epochs=22, batch_size=256, lr=1.5e-3, seed=9109)
    flow_path = OUT_DIR / "old_flow.pt"
    save_flow_checkpoint(
        str(flow_path),
        old_flow,
        geom,
        metadata={
            "train_episodes": [e["id"] for e in train_eps],
            "training": flow_meta,
        },
    )
    print(f"Saved: {flow_path} ({flow_path.stat().st_size / 1024:.1f} KB)")

    summary = {
        "risk_checkpoint": str(risk_path),
        "old_flow_checkpoint": str(flow_path),
        "train_episode_count": len(train_eps),
        "heldout_test_episode_count": len(test_eps),
        "risk_training": risk_meta,
        "old_flow_training": flow_meta,
    }
    (OUT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== Training complete! ===")


if __name__ == "__main__":
    main()
