"""Shared deterministic utilities for III-B and III-C mechanism & risk evaluations.

All functions strictly enforce Iron Rule 3:
- Pure terminal survival readout (`risk_readout == "terminal"`, H=40, dt=0.05s, M=5)
- Single locked global `beta_star` from `configs/locked_global_beta.yaml`
- Zero `seed_risk_scale` or `terminal_plus_time` mixtures
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys
import numpy as np
from scipy.stats import wasserstein_distance

PAPER_FAMILIES = ("normal", "follow_brake", "cut_in", "yield_recover")
CONFLICT_FAMILIES = ("follow_brake", "cut_in", "yield_recover")


def verify_git_clean_and_sha(repo_root: Path) -> str:
    status = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain"], text=True
    ).strip()
    if status:
        raise RuntimeError(f"Dirty working tree in {repo_root}:\n{status}")
    return subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()


def load_locked_beta(repo_root: Path) -> float:
    p = repo_root / "configs/locked_global_beta.yaml"
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and s.startswith("beta_star:"):
            return float(s.split(":", 1)[1].strip())
    raise ValueError(f"beta_star not found in {p}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_tot = max(len(y_true), 1)
    ece = 0.0
    bins_out = []
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if idx == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mp = float(y_prob[mask].mean())
            mf = float(y_true[mask].mean())
            ece += (cnt / n_tot) * abs(mp - mf)
            bins_out.append({"bin": idx, "lo": float(lo), "hi": float(hi), "count": cnt, "mean_pred": mp, "emp_freq": mf})
        else:
            bins_out.append({"bin": idx, "lo": float(lo), "hi": float(hi), "count": 0, "mean_pred": None, "emp_freq": None})
    return float(ece), bins_out


def cluster_bootstrap_classification(
    y_true: np.ndarray,
    scores: np.ndarray,
    clusters: np.ndarray,
    is_prob: bool = False,
    n_boot: int = 500,
    seed: int = 20261124,
) -> dict:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(clusters)
    uniq_c, inv = np.unique(c, return_inverse=True)
    n_c = len(uniq_c)

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        auroc = float(roc_auc_score(y, s))
        auprc = float(average_precision_score(y, s))
    except ImportError:
        _ord = np.argsort(-s, kind="stable")
        _s_o, _y_o = s[_ord], y[_ord]
        _st = np.r_[0, np.flatnonzero(np.diff(_s_o) != 0) + 1]
        _pos = np.add.reduceat(_y_o, _st).astype(np.float64)
        _neg = np.add.reduceat(1 - _y_o, _st).astype(np.float64)
        _cp, _cn = np.cumsum(_pos), np.cumsum(_neg)
        _prec = np.divide(_cp, _cp + _cn, out=np.zeros_like(_cp), where=(_cp + _cn) > 0)
        auprc = float(np.sum(_pos * _prec) / _cp[-1])
        auroc = float(np.sum(_pos * (_cn[-1] - _cn + 0.5 * _neg)) / (_cp[-1] * _cn[-1]))
    res = {"auroc": auroc, "auprc": auprc}
    if is_prob:
        ece, bins = compute_ece(y, s, n_bins=10)
        brier = float(np.mean((s - y) ** 2))
        res["ece"] = ece
        res["brier"] = brier
        res["reliability_bins"] = bins

    order = np.argsort(-s, kind="stable")
    s_ord = s[order]
    y_ord = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s_ord) != 0) + 1]

    rng = np.random.default_rng(seed)
    boot_roc, boot_prc, boot_brier, boot_ece = [], [], [], []
    edges = np.linspace(0.0, 1.0, 11)
    bin_idx = np.clip(np.digitize(s, edges, right=False) - 1, 0, 9) if is_prob else None

    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c)
        w = mult[inv]
        w_ord = w[order]
        pos = np.add.reduceat(w_ord * y_ord, starts)
        neg = np.add.reduceat(w_ord * (1 - y_ord), starts)
        cp = np.cumsum(pos)
        cn = np.cumsum(neg)
        p_tot, n_tot = cp[-1], cn[-1]
        if p_tot > 0 and n_tot > 0:
            prec = np.divide(cp, cp + cn, out=np.zeros_like(cp, dtype=np.float64), where=(cp + cn) > 0)
            boot_prc.append(float(np.sum(pos * prec) / p_tot))
            boot_roc.append(float(np.sum(pos * (n_tot - cn + 0.5 * neg)) / (p_tot * n_tot)))
            if is_prob:
                w_sum = float(w.sum())
                boot_brier.append(float(np.sum(w * (s - y) ** 2) / w_sum))
                ece_b = 0.0
                for b in range(10):
                    mb = bin_idx == b
                    wb = float(w[mb].sum())
                    if wb > 0:
                        mp = float(np.sum(w[mb] * s[mb]) / wb)
                        mf = float(np.sum(w[mb] * y[mb]) / wb)
                        ece_b += (wb / w_sum) * abs(mp - mf)
                boot_ece.append(ece_b)

    res["auroc_ci"] = [float(np.percentile(boot_roc, 2.5)), float(np.percentile(boot_roc, 97.5))]
    res["auprc_ci"] = [float(np.percentile(boot_prc, 2.5)), float(np.percentile(boot_prc, 97.5))]
    if is_prob:
        res["brier_ci"] = [float(np.percentile(boot_brier, 2.5)), float(np.percentile(boot_brier, 97.5))]
        res["ece_ci"] = [float(np.percentile(boot_ece, 2.5)), float(np.percentile(boot_ece, 97.5))]
    return res


def compute_sw1_one(samples: np.ndarray, target_pts: np.ndarray, target_w: np.ndarray, directions: np.ndarray) -> float:
    proj_s = samples @ directions.T
    proj_t = target_pts @ directions.T
    return float(
        np.mean([
            wasserstein_distance(proj_s[:, d], proj_t[:, d], v_weights=target_w)
            for d in range(directions.shape[0])
        ])
    )


def compute_sw1_batch(
    samples_batch: np.ndarray,
    targets_batch: np.ndarray,
    weights_batch: np.ndarray,
    directions: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            compute_sw1_one(samples_batch[s], targets_batch[s], weights_batch[s], directions)
            for s in range(len(samples_batch))
        ],
        dtype=np.float64,
    )


def tie_fair_safe_q25_indicator(empirical_risk_64: np.ndarray) -> np.ndarray:
    """Exact fractional indicator for lowest-risk 25% (16/64) candidates with tie fairness."""
    r = np.asarray(empirical_risk_64, dtype=np.float64)
    assert r.shape == (64,)
    r_sorted = np.sort(r, kind="mergesort")
    cutoff = r_sorted[15]
    strictly_less = r < cutoff - 1e-12
    tied = np.abs(r - cutoff) <= 1e-12
    rem = 16.0 - float(np.sum(strictly_less))
    return strictly_less.astype(np.float64) + tied.astype(np.float64) * (rem / max(float(np.sum(tied)), 1.0))


def compute_target_weights_for_state(
    q_64: np.ndarray,
    fh_64: np.ndarray,
    beta: float,
    eta: float = 1.0,
    mismatch_perms: int = 512,
    rng_seed: int = 20261124,
) -> dict[str, np.ndarray]:
    """Compute candidate distributions (Uniform, Q_only, Mismatch, Greedy, RBFlow) on 64 candidates."""
    q = np.asarray(q_64, dtype=np.float64)
    fh = np.asarray(fh_64, dtype=np.float64)

    def _softmax(sc: np.ndarray) -> np.ndarray:
        z = (sc - np.max(sc, axis=-1, keepdims=True)) / float(eta)
        w = np.exp(np.clip(z, -700.0, 0.0))
        return w / np.sum(w, axis=-1, keepdims=True)

    p_uni = np.full(64, 1.0 / 64.0, dtype=np.float64)
    p_q = _softmax(q)
    sc_rb = q - float(beta) * fh
    p_rb = _softmax(sc_rb)
    p_greedy = np.eye(64, dtype=np.float64)[int(np.argmax(sc_rb))]

    rng = np.random.default_rng(rng_seed)
    perms = np.stack([rng.permutation(64) for _ in range(mismatch_perms)])
    sc_mis = q[None, :] - float(beta) * fh[perms]
    p_mis = _softmax(sc_mis).mean(axis=0)

    return {
        "Uniform": p_uni,
        "Q_only": p_q,
        "Mismatch": p_mis,
        "Greedy": p_greedy,
        "RBFlow": p_rb,
    }


def action_preview_frame(frame: dict, action: np.ndarray, preview_dt: float = 0.35, wheelbase: float = 2.75) -> dict:
    """Purely causal kinematic bicycle lookahead of candidate action `a = [steer, lon]` from `frame`.

    Uses ONLY pre-action state at t=0 and candidate action `a` (constant-velocity obstacles, zero oracle),
    enabling classical state-based surrogates (TTC, THW, PF, RAC) to score candidate maneuvers at t=0.
    """
    a = np.asarray(action, dtype=np.float64)
    steer_rad = float(np.clip(a[0], -1.0, 1.0)) * math.radians(32.0)
    lon_cmd = float(np.clip(a[1], -1.0, 1.0))
    # MetaDrive default vehicle acceleration / braking scale (~ +4.5 m/s^2 throttle, -7.5 m/s^2 brake)
    acc = 4.5 * lon_cmd if lon_cmd >= 0.0 else 7.5 * lon_cmd

    ego0 = frame["ego"]
    px, py = float(ego0["position"][0]), float(ego0["position"][1])
    vx0, vy0 = float(ego0["velocity"][0]), float(ego0["velocity"][1])
    v = math.hypot(vx0, vy0)
    h = float(ego0["heading"])

    n_sub = 7
    dt = preview_dt / n_sub
    for _ in range(n_sub):
        v_next = max(0.0, v + acc * dt)
        v_mid = 0.5 * (v + v_next)
        yaw_rate = (v_mid / wheelbase) * math.tan(steer_rad)
        h_mid = h + 0.5 * yaw_rate * dt
        px += v_mid * math.cos(h_mid) * dt
        py += v_mid * math.sin(h_mid) * dt
        h += yaw_rate * dt
        v = v_next

    ego_new = {
        "position": [px, py],
        "velocity": [v * math.cos(h), v * math.sin(h)],
        "heading": h,
        "length": float(ego0["length"]),
        "width": float(ego0["width"]),
    }
    obs_new = []
    for ob in frame["obstacles"]:
        ox, oy = float(ob["position"][0]), float(ob["position"][1])
        ovx, ovy = float(ob["velocity"][0]), float(ob["velocity"][1])
        obs_new.append({
            "actor_id": ob.get("actor_id", "npc"),
            "position": [ox + ovx * preview_dt, oy + ovy * preview_dt],
            "velocity": [ovx, ovy],
            "heading": float(ob["heading"]),
            "length": float(ob["length"]),
            "width": float(ob["width"]),
        })
    return {"time": float(frame.get("time", 0.0)) + preview_dt, "ego": ego_new, "obstacles": obs_new}
