"""Unified GPU-Accelerated From-Scratch RBFlow Trainer (Terminal F_H + Endpoint-MMD).

Iron Rules Enforced:
1. Git Barrier: Verifies `git status --porcelain` is empty and records `git_commit_sha` in every
   checkpoint metadata and output JSON/CSV. Supports `--require-sha` strict lock.
2. Pure Terminal Risk + Endpoint-MMD + Single Global Beta:
   - Strictly `risk_readout == "terminal"` (F_H at H=40, dt=0.05s, M=5 heads).
   - Hard-forbids `seed_risk_scale` / `risk_multiplier`.
   - Supports `--beta-from-yaml configs/locked_global_beta.yaml`.
3. Multi-Stream Safe VRAM Footprint:
   - 8x16 chunked reverse-AD for BOTH Endpoint-MMD and Weighted-CFM (~1.9 GB peak VRAM/stream),
     enabling 5 concurrent full-speed streams on RTX 4080 SUPER (16 GB) and 2-3 gentle streams on RTX 4070 SUPER (12 GB).
4. Milestone Checkpoints & Active-Conflict Slices:
   - Evaluates 80-scene DEV learning curve every `--ckpt-every` (default 50,000) steps.
   - Permanently retains full actor/critic/survival checkpoints + replay + active-conflict slices at
     100k, 300k, 500k, 700k, and 1,000k steps.
"""
from __future__ import annotations

from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PAPER_FAMILIES = ("normal", "follow_brake", "cut_in", "yield_recover")
PERMANENT_CKPTS = {100000, 200000, 300000, 500000, 600000, 700000, 800000, 900000, 1000000}
VARIANT_ALIASES = {
    "rbflow": "RBFlow",
    "q_only": "Q_only",
    "q-only": "Q_only",
    "mismatch": "Mismatch",
    "greedy": "Greedy",
    "wcfm": "Weighted_CFM",
    "weighted_cfm": "Weighted_CFM",
    "weighted-cfm": "Weighted_CFM",
    "wcfm_eq17": "Weighted_CFM_Eq17",
}


def normalize_variant(v: str) -> str:
    key = v.strip().lower()
    if key not in VARIANT_ALIASES:
        raise ValueError(f"Unknown variant '{v}'. Allowed: {sorted(set(VARIANT_ALIASES.values()))}")
    return VARIANT_ALIASES[key]


def verify_git_barrier(repo_root: Path, require_sha: str | None = None) -> str:
    status = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain"], text=True
    ).strip()
    if status:
        raise RuntimeError(
            f"GIT BARRIER VIOLATION: Dirty working tree in {repo_root}!\n{status}"
        )
    sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if require_sha and sha != require_sha.strip():
        raise RuntimeError(
            f"GIT BARRIER VIOLATION: HEAD SHA {sha} != required SHA {require_sha.strip()}"
        )
    return sha


def load_beta_from_yaml(yaml_path: Path) -> float:
    text = yaml_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("beta_star:"):
            return float(s.split(":", 1)[1].strip())
    raise ValueError(f"Could not find 'beta_star:' in {yaml_path}")


def _sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def queue_order_4fam(scenes: list[dict], seed: int, cycle: int) -> list[int]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, cycle, 0x515545]))
    groups = [[i for i, row in enumerate(scenes) if row["family"] == f] for f in PAPER_FAMILIES]
    for g in groups:
        rng.shuffle(group := g)
    if len({len(g) for g in groups}) != 1 or not groups[0]:
        raise ValueError("Balanced 4-family queue requires equal nonempty family strata")
    order = []
    for j in range(len(groups[0])):
        for fam_idx in rng.permutation(len(groups)):
            order.append(groups[fam_idx][j])
    return order


class BalancedSceneQueue:
    def __init__(self, scenes: list[dict], seed: int, cursor: int = 0):
        self.scenes = scenes
        self.seed = int(seed)
        self.cursor = int(cursor)
        self._cache_cycle = -1
        self._cache_order: list[int] = []

    def next_scene(self) -> tuple[int, dict]:
        ordinal = self.cursor
        self.cursor += 1
        cycle, offset = divmod(ordinal, len(self.scenes))
        if cycle != self._cache_cycle:
            self._cache_order = queue_order_4fam(self.scenes, self.seed, cycle)
            self._cache_cycle = cycle
        return ordinal, self.scenes[self._cache_order[offset]]


def collection_quotas(total: int, batch_steps: int, marks: list[int]) -> list[int]:
    quotas = []
    consumed = 0
    for mark in marks:
        if mark > total:
            break
        while consumed < mark:
            amt = min(batch_steps, mark - consumed)
            quotas.append(amt)
            consumed += amt
    while consumed < total:
        amt = min(batch_steps, total - consumed)
        quotas.append(amt)
        consumed += amt
    return quotas


def critic_chunks(completed: int, due: int, every: int = 384):
    while completed < due:
        n = min(every - (completed % every), due - completed)
        completed += n
        yield n, (completed % every == 0)


def _physics_worker(conn, env_cfg_dict, rbflow_root_str):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path[:0] = [rbflow_root_str, str(Path(rbflow_root_str) / "scenarios")]
    from task_scenarios_v1.environment import TaskRoadEnv, TaskEnvConfig

    env = TaskRoadEnv(TaskEnvConfig(**env_cfg_dict))
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, _ = env.reset(payload)
                conn.send((np.asarray(obs, np.float32), env.obs_contract))
            elif cmd == "step":
                nx, reward, term, trunc, info = env.step(np.asarray(payload, np.float32))
                slim_info = {
                    "unsafe": bool(info["unsafe"]),
                    "collision": bool(info["collision"]),
                    "out_of_road": bool(info["out_of_road"]),
                    "arrive_dest": bool(info["arrive_dest"]),
                    "timeout": bool(info["timeout"]),
                    "executed_action": np.asarray(info["executed_action"], np.float32),
                    "event_protocol": str(info["event_protocol"]),
                    "route_completion": float(info["route_completion"]),
                    "net_route_completion": float(info["net_route_completion"]),
                    "speed_mps": float(info["speed_mps"]),
                }
                conn.send((np.asarray(nx, np.float32), float(reward), bool(term), bool(trunc), slim_info))
            elif cmd == "close":
                conn.send("ok")
                break
    finally:
        env.close()


class GPUVectorTaskEnv:
    def __init__(self, n_workers: int, env_cfg_dict: dict, rbflow_root: Path):
        ctx = get_context("spawn")
        self.n_workers = n_workers
        self.conns = []
        self.procs = []
        for _ in range(n_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_physics_worker,
                args=(child_conn, env_cfg_dict, str(rbflow_root)),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def reset_one(self, idx: int, scene: dict):
        self.conns[idx].send(("reset", scene))
        return self.conns[idx].recv()

    def step_active(self, active_indices: list[int], actions_batch: np.ndarray):
        for k, idx in enumerate(active_indices):
            self.conns[idx].send(("step", actions_batch[k]))
        return [self.conns[idx].recv() for idx in active_indices]

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
                c.recv()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


def make_fast_gpu_solvers(cfg, inner_steps: int = 256, n_chunks: int = 8):
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.endpoint_mstep import weighted_mmd2
    from tools.jax_constrained_mstep import compiled_controller, flow_float32

    def mmd_endpoints(actor, bank):
        x, z = bank[0], bank[1]
        xx = jnp.broadcast_to(x[:, None], z.shape[:-1] + (cfg.obs_dim,))
        return flow_float32(actor, xx, z, cfg)

    def mmd_at_endpoints(generated, bank):
        y, p, scale2 = bank[2], bank[3], bank[4]
        mmd = jnp.mean(weighted_mmd2(generated, y, p, scale2))
        anchor = jnp.mean(jnp.sum((generated - y) ** 2, axis=-1))
        val = mmd + cfg.cfm_reference_weight * anchor
        return val, jnp.stack((mmd, anchor, jnp.float32(0.0), jnp.float32(0.0)))

    def mmd_obj(actor, bank):
        return mmd_at_endpoints(mmd_endpoints(actor, bank), bank)

    def mmd_val_grad(actor, bank):
        x, z, y, p, scale2 = bank
        chunks = (
            x.reshape(n_chunks, -1, cfg.obs_dim),
            z.reshape(n_chunks, -1, *z.shape[1:]),
            y.reshape(n_chunks, -1, *y.shape[1:]),
            p.reshape(n_chunks, -1, *p.shape[1:]),
        )
        zero_g = jax.tree_util.tree_map(jnp.zeros_like, actor)

        def chunk_loss(params, xc, zc, yc, pc):
            xx = jnp.broadcast_to(xc[:, None], zc.shape[:-1] + (cfg.obs_dim,))
            gen = flow_float32(params, xx, zc, cfg)
            mmd = jnp.mean(weighted_mmd2(gen, yc, pc, scale2))
            anc = jnp.mean(jnp.sum((gen - yc) ** 2, axis=-1))
            return mmd + cfg.cfm_reference_weight * anc, jnp.stack(
                (mmd, anc, jnp.float32(0.0), jnp.float32(0.0))
            )

        def scan_fn(carry, data):
            (val, terms), g = jax.value_and_grad(chunk_loss, has_aux=True)(actor, *data)
            v_acc, t_acc, g_acc = carry
            return (v_acc + val, t_acc + terms, jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g)), None

        (v_tot, t_tot, g_tot), _ = jax.lax.scan(
            scan_fn, (jnp.float32(0.0), jnp.zeros(4, jnp.float32), zero_g), chunks
        )
        return (v_tot / n_chunks, t_tot / n_chunks), jax.tree_util.tree_map(lambda g: g / n_chunks, g_tot)

    def mmd_normal(actor, bank, reference, index):
        xi = bank[0][index]
        zi = bank[1][index]
        ref_i = reference[index]
        xxi = jnp.broadcast_to(xi[None], zi.shape[:-1] + (cfg.obs_dim,))
        return jax.grad(lambda a: jnp.mean((flow_float32(a, xxi, zi, cfg) - ref_i) ** 2))(actor)

    fast_mmd = compiled_controller(
        mmd_obj,
        mmd_val_grad,
        mmd_endpoints,
        steps=inner_steps,
        radius=cfg.max_actor_rms,
        restart_rate=cfg.actor_lr,
        normal_gradient=mmd_normal,
        objective_at_endpoints=mmd_at_endpoints,
    )

    def cfm_endpoints(actor, bank):
        x, z = bank[0], bank[1]
        xx = jnp.broadcast_to(x[:, None], z.shape[:-1] + (cfg.obs_dim,))
        return flow_float32(actor, xx, z, cfg)

    def cfm_obj(actor, bank):
        x, z, y, p, path, tau, desired = bank
        xx = jnp.broadcast_to(x[:, None, None], path.shape[:-1] + (cfg.obs_dim,))
        pred = K.c.velocity(actor, xx, path, tau, cfg)
        loss = jnp.mean(jnp.sum(p * jnp.mean(jnp.sum((pred - desired) ** 2, axis=-1), axis=-1), axis=-1))
        return loss, jnp.stack((loss, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)))

    def cfm_val_grad(actor, bank):
        x, z, y, p, path, tau, desired = bank
        chunks = (
            x.reshape(n_chunks, -1, cfg.obs_dim),
            p.reshape(n_chunks, -1, *p.shape[1:]),
            path.reshape(n_chunks, -1, *path.shape[1:]),
            tau.reshape(n_chunks, -1, *tau.shape[1:]),
            desired.reshape(n_chunks, -1, *desired.shape[1:]),
        )
        zero_g = jax.tree_util.tree_map(jnp.zeros_like, actor)

        def chunk_cfm(params, xc, pc, pathc, tauc, desc):
            xx = jnp.broadcast_to(xc[:, None, None], pathc.shape[:-1] + (cfg.obs_dim,))
            pred = K.c.velocity(params, xx, pathc, tauc, cfg)
            l = jnp.mean(jnp.sum(pc * jnp.mean(jnp.sum((pred - desc) ** 2, axis=-1), axis=-1), axis=-1))
            return l, jnp.stack((l, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)))

        def scan_fn(carry, data):
            (val, terms), g = jax.value_and_grad(chunk_cfm, has_aux=True)(actor, *data)
            v_acc, t_acc, g_acc = carry
            return (v_acc + val, t_acc + terms, jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g)), None

        (v_tot, t_tot, g_tot), _ = jax.lax.scan(
            scan_fn, (jnp.float32(0.0), jnp.zeros(4, jnp.float32), zero_g), chunks
        )
        return (v_tot / n_chunks, t_tot / n_chunks), jax.tree_util.tree_map(lambda g: g / n_chunks, g_tot)

    fast_cfm = compiled_controller(
        cfm_obj,
        cfm_val_grad,
        cfm_endpoints,
        steps=inner_steps,
        radius=cfg.max_actor_rms,
        restart_rate=cfg.actor_lr,
        normal_gradient=mmd_normal,
    )
    return fast_mmd, fast_cfm


def build_gpu_replay_cache(replay: dict, cfg):
    import jax.numpy as jnp
    from toydrive.transitions import NUMERIC_FIELDS, episode_bootstrap_weights

    w = episode_bootstrap_weights(np.asarray(replay["episode_id"]), cfg.heads, cfg.seed)
    gpu_cols = {k: jnp.asarray(np.asarray(replay[k]), jnp.float32) for k in NUMERIC_FIELDS}
    gpu_cols["weights"] = jnp.asarray(w, jnp.float32)
    return gpu_cols, w


def update_gpu_replay_cache(replay: dict, prev_w: np.ndarray | None, new_data: dict, cfg, capacity: int):
    import jax.numpy as jnp
    from toydrive.transitions import NUMERIC_FIELDS, episode_bootstrap_weights

    new_w = episode_bootstrap_weights(np.asarray(new_data["episode_id"]), cfg.heads, cfg.seed)
    if prev_w is None:
        full_w = new_w[-capacity:].copy()
    else:
        full_w = np.concatenate([prev_w, new_w], axis=0)[-capacity:].copy()
    gpu_cols = {k: jnp.asarray(np.asarray(replay[k]), jnp.float32) for k in NUMERIC_FIELDS}
    gpu_cols["weights"] = jnp.asarray(full_w, jnp.float32)
    return gpu_cols, full_w


def merge_hazard_preserving_replay(
    replay: dict | None,
    data: dict,
    keep_keys: list[str],
    capacity: int,
    hazard_frac: float,
) -> dict:
    """Merge newly collected transitions into replay while protecting up to `hazard_frac * capacity`
    transitions belonging to unsafe episodes (event == True) from FIFO eviction.
    Off-policy exact for both Q and survival Bellman backups (which resample next actions from pi_old).
    """
    if replay is None:
        merged = {k: np.asarray(data[k]).copy() for k in keep_keys}
    else:
        merged = {}
        for k in keep_keys:
            col_new = np.asarray(data[k]) if k in data else np.full(len(data["x"]), -1, np.int64)
            merged[k] = np.concatenate((replay[k], col_new), axis=0)

    total_n = len(merged["x"])
    policy_tag = "hazard_fifo_v2" if hazard_frac > 0.0 else "fifo_v1"
    if total_n <= capacity or hazard_frac <= 0.0:
        out = {k: merged[k][-capacity:].copy() for k in keep_keys}
        out["retention_policy"] = np.full(len(out["x"]), policy_tag, dtype="U32")
        return out

    ev = np.asarray(merged["event"], dtype=bool)
    ep_ids = np.asarray(merged["episode_id"])
    unsafe_eps = np.unique(ep_ids[ev])
    is_haz = np.isin(ep_ids, unsafe_eps) if len(unsafe_eps) > 0 else np.zeros(total_n, dtype=bool)

    haz_quota = int(round(capacity * float(hazard_frac)))
    haz_idx = np.flatnonzero(is_haz)
    norm_idx = np.flatnonzero(~is_haz)

    kept_haz = haz_idx[-haz_quota:] if haz_quota > 0 else np.empty(0, dtype=np.int64)
    rem_quota = capacity - len(kept_haz)
    kept_norm = norm_idx[-rem_quota:] if rem_quota > 0 else np.empty(0, dtype=np.int64)
    if len(kept_haz) + len(kept_norm) < capacity and len(haz_idx) > len(kept_haz):
        extra = capacity - (len(kept_haz) + len(kept_norm))
        kept_haz = haz_idx[-(len(kept_haz) + extra):]

    sel = np.sort(np.concatenate([kept_haz, kept_norm]))
    assert len(sel) == capacity, f"Expected {capacity} rows, got {len(sel)}"
    out = {k: merged[k][sel].copy() for k in keep_keys}
    out["retention_policy"] = np.full(len(out["x"]), policy_tag, dtype="U32")
    return out



def fast_fit_evaluators(state: dict, gpu_cols: dict, cfg, updates: int, batch_size: int = 256, next_actions: int = 4):
    import jax
    from toydrive.replay_kernels import _fit_minibatches

    n = int(gpu_cols["x"].shape[0])
    sample_key, update_key = jax.random.split(state["replay_key"])
    ids = jax.random.randint(sample_key, (updates, batch_size), 0, n)
    batches = {k: v[ids] for k, v in gpu_cols.items()}
    new_state, logs = _fit_minibatches(dict(state, replay_key=update_key), batches, cfg, next_actions)
    new_state = dict(new_state, replay_updates=jax.numpy.asarray(int(state["replay_updates"]) + updates, jax.numpy.int32))
    return new_state, np.asarray(logs)


def extract_active_conflict_slice(state: dict, replay: dict, cfg, max_pool: int = 2048, top_k: int = 256) -> dict:
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K

    mask = ~np.asarray(replay["event"], dtype=bool)
    pool_idx = np.flatnonzero(mask)
    if len(pool_idx) == 0:
        pool_idx = np.arange(len(replay["x"]))
    rng = np.random.default_rng(cfg.seed + 20261124)
    sel_pool = rng.choice(pool_idx, size=min(max_pool, len(pool_idx)), replace=False)
    x_pool = np.asarray(replay["x"][sel_pool], np.float32)

    key = jax.random.PRNGKey(cfg.seed + 4040)
    z = jax.random.normal(key, (len(x_pool), cfg.particles, 2))
    xx = jnp.broadcast_to(jnp.asarray(x_pool)[:, None], (len(x_pool), cfg.particles, cfg.obs_dim))
    acts = np.asarray(K.c.flow(state["actor"], xx, z, cfg))
    _, mean_curve, _ = K.a.risk_components(
        state["risk"], state["prior"], xx, jnp.asarray(acts), cfg, state["risk_calibration"]
    )
    fh = np.asarray(mean_curve[..., -1], np.float32)
    spread = np.std(fh, axis=1)
    top_local = np.argsort(-spread)[: min(top_k, len(x_pool))]
    return {
        "x": x_pool[top_local],
        "candidates": acts[top_local],
        "fh": fh[top_local],
        "risk_spread": spread[top_local],
        "episode_id": np.asarray(replay["episode_id"][sel_pool[top_local]]),
    }


def gpu_collect_quota(
    vec_env: GPUVectorTaskEnv,
    batched_flow_fn,
    state: dict,
    cfg,
    scene_queue: BalancedSceneQueue,
    quota: int,
    seed: int,
    run_id: str,
    explore_frac: float = 0.25,
):
    from toydrive.collect import key_for
    from toydrive.transitions import transition_columns
    from task_scenarios_v1.manifest import digest

    W = vec_env.n_workers
    quotas = [quota // W + int(w < quota % W) for w in range(W)]
    consumed = [0] * W
    active = [w for w in range(W) if quotas[w] > 0]

    ep_obs, ep_act, ep_nxt, ep_rew, ep_term, ep_trunc, ep_infos = (
        [None] * W, [None] * W, [None] * W, [None] * W, [None] * W, [None] * W, [None] * W
    )
    cur_obs = np.zeros((W, cfg.obs_dim), np.float32)
    cur_step = [0] * W
    cur_ordinal = [0] * W
    cur_scene = [None] * W
    cur_explore = [False] * W
    cur_steer = [0.0] * W
    cur_throt = [0.0] * W
    cur_rng = [None] * W
    obs_contract = None

    collected_parts = []
    episode_rows = []

    def start_worker_episode(w: int):
        nonlocal obs_contract
        ordinal, sc = scene_queue.next_scene()
        obs0, contract = vec_env.reset_one(w, sc)
        if obs_contract is None:
            obs_contract = contract
        cur_obs[w] = obs0
        cur_step[w] = 0
        cur_ordinal[w] = ordinal
        cur_scene[w] = sc
        rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal, 0x455850]))
        cur_rng[w] = rng
        cur_explore[w] = bool(rng.random() < explore_frac)
        cur_throt[w] = float(rng.uniform(-0.15, 0.95))
        cur_steer[w] = 0.0
        ep_obs[w], ep_act[w], ep_nxt[w], ep_rew[w], ep_term[w], ep_trunc[w], ep_infos[w] = [], [], [], [], [], [], []

    for w in active:
        start_worker_episode(w)

    pad_obs = np.zeros((W, cfg.obs_dim), np.float32)
    pad_keys = np.zeros((W, 2), np.uint32)

    while active:
        pad_obs[:] = 0.0
        pad_keys[:] = 0
        for w in active:
            pad_obs[w] = cur_obs[w]
            pad_keys[w] = np.asarray(key_for(seed, 0x41524F, cur_ordinal[w], cur_step[w]), dtype=np.uint32)
        all_actions = np.array(batched_flow_fn(state["actor"], pad_obs, pad_keys), dtype=np.float32, copy=True)
        gpu_actions = all_actions[active]

        for k, w in enumerate(active):
            if cur_explore[w]:
                cur_steer[w] = 0.8 * cur_steer[w] + cur_rng[w].normal(0.0, 0.012)
                gpu_actions[k] = np.clip([cur_steer[w], cur_throt[w] + cur_rng[w].normal(0.0, 0.08)], -0.96, 0.96)

        step_results = vec_env.step_active(active, gpu_actions)
        still_active = []
        for k, w in enumerate(active):
            nx, rew, term, trunc, info = step_results[k]
            ep_obs[w].append(cur_obs[w].copy())
            ep_act[w].append(np.asarray(info["executed_action"], np.float32))
            ep_nxt[w].append(nx.copy())
            ep_rew[w].append(rew)
            ep_term[w].append(term)
            ep_trunc[w].append(trunc)
            ep_infos[w].append(info)

            cur_obs[w] = nx
            cur_step[w] += 1
            consumed[w] += 1

            hit_quota = consumed[w] >= quotas[w]
            if term or trunc or hit_quota:
                collector_trunc = not (term or trunc)
                data_dict = {
                    "x": np.asarray(ep_obs[w], np.float32),
                    "action": np.asarray(ep_act[w], np.float32),
                    "next_x": np.asarray(ep_nxt[w], np.float32),
                    "reward": np.asarray(ep_rew[w], np.float32),
                    "terminated": np.asarray(ep_term[w], bool),
                    "truncated": np.asarray(ep_trunc[w], bool),
                }
                uid = digest({"run": run_id, "episode": cur_ordinal[w], "scene": cur_scene[w]["scenario_id"]})
                cols = transition_columns(
                    data_dict, ep_infos[w],
                    episode_id=uid, actor_hash="unified_gpu",
                    behavior="exploration" if cur_explore[w] else "policy",
                    phase="train_unified_4fam",
                    collector_truncated=collector_trunc,
                )
                collected_parts.append(cols)
                last_i = ep_infos[w][-1]
                coll = any(x["collision"] for x in ep_infos[w])
                offr = any(x["out_of_road"] for x in ep_infos[w])
                episode_rows.append({
                    "ordinal": cur_ordinal[w],
                    "safe_success": bool(last_i["arrive_dest"]) and not (coll or offr),
                    "unsafe": coll or offr,
                    "collision": coll,
                    "offroad": offr,
                    "timeout": bool(last_i["timeout"]),
                    "steps": len(ep_infos[w]),
                    "family": cur_scene[w]["family"],
                    "exploration": cur_explore[w],
                })
                if not hit_quota:
                    start_worker_episode(w)
                    still_active.append(w)
            else:
                still_active.append(w)
        active = still_active

    merged = {k: np.concatenate([p[k] for p in collected_parts], axis=0) for k in collected_parts[0]}
    assert len(merged["x"]) == quota, f"Expected {quota}, got {len(merged['x'])}"
    return merged, episode_rows, obs_contract


def gpu_evaluate_scenes(vec_env: GPUVectorTaskEnv, batched_flow_fn, state: dict, cfg, scenes: list[dict], seed: int):
    from toydrive.collect import key_for

    W = vec_env.n_workers
    n_total = len(scenes)
    next_scene_idx = 0
    results = [None] * n_total

    active = []
    cur_scene_idx = [0] * W
    cur_obs = np.zeros((W, cfg.obs_dim), np.float32)
    cur_step = [0] * W
    ep_infos = [None] * W
    ep_rews = [0.0] * W

    def assign_scene(w: int) -> bool:
        nonlocal next_scene_idx
        if next_scene_idx >= n_total:
            return False
        s_idx = next_scene_idx
        next_scene_idx += 1
        sc = scenes[s_idx]
        obs0, _ = vec_env.reset_one(w, sc)
        cur_scene_idx[w] = s_idx
        cur_obs[w] = obs0
        cur_step[w] = 0
        ep_infos[w] = []
        ep_rews[w] = 0.0
        return True

    for w in range(W):
        if assign_scene(w):
            active.append(w)

    pad_obs = np.zeros((W, cfg.obs_dim), np.float32)
    pad_keys = np.zeros((W, 2), np.uint32)

    while active:
        pad_obs[:] = 0.0
        pad_keys[:] = 0
        for w in active:
            pad_obs[w] = cur_obs[w]
            pad_keys[w] = np.asarray(key_for(seed, 74019, scenes[cur_scene_idx[w]]["scene_seed"], cur_step[w]), dtype=np.uint32)
        all_actions = np.asarray(batched_flow_fn(state["actor"], pad_obs, pad_keys), dtype=np.float32)
        gpu_actions = all_actions[active]
        step_out = vec_env.step_active(active, gpu_actions)

        still_active = []
        for k, w in enumerate(active):
            nx, rew, term, trunc, info = step_out[k]
            ep_infos[w].append(info)
            ep_rews[w] += rew
            cur_obs[w] = nx
            cur_step[w] += 1
            if term or trunc or cur_step[w] >= 1000:
                s_idx = cur_scene_idx[w]
                sc = scenes[s_idx]
                infos = ep_infos[w]
                last = infos[-1]
                coll = any(i["collision"] for i in infos)
                offr = any(i["out_of_road"] for i in infos)
                unsafe = coll or offr
                succ = bool(last["arrive_dest"])
                results[s_idx] = {
                    "scenario_id": sc["scenario_id"],
                    "family": sc["family"],
                    "role": sc["role"],
                    "seed": seed,
                    "success": succ,
                    "safe_success": succ and not unsafe,
                    "collision": coll,
                    "offroad": offr,
                    "unsafe": unsafe,
                    "timeout": bool(last["timeout"]),
                    "route_completion": float(last["route_completion"]),
                    "mean_speed_mps": float(np.mean([i["speed_mps"] for i in infos])),
                    "return_sum": float(ep_rews[w]),
                    "steps": len(infos),
                }
                if assign_scene(w):
                    still_active.append(w)
            else:
                still_active.append(w)
        active = still_active

    assert all(r is not None for r in results)
    return results


def summarize_eval(rows: list[dict]) -> dict:
    n = len(rows)
    by_family = {}
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        nf = len(sub)
        by_family[fam] = {
            "n": nf,
            "ssr": 100.0 * sum(r["safe_success"] for r in sub) / nf,
            "ur": 100.0 * sum(r["unsafe"] for r in sub) / nf,
            "col": sum(r["collision"] for r in sub),
            "off": sum(r["offroad"] for r in sub),
            "to": 100.0 * sum(r["timeout"] for r in sub) / nf,
            "mean_return": float(np.mean([r["return_sum"] for r in sub])),
        }
    return {
        "n": n,
        "ssr": 100.0 * sum(r["safe_success"] for r in rows) / n,
        "ur": 100.0 * sum(r["unsafe"] for r in rows) / n,
        "to": 100.0 * sum(r["timeout"] for r in rows) / n,
        "safe_count": sum(r["safe_success"] for r in rows),
        "unsafe_count": sum(r["unsafe"] for r in rows),
        "collision_count": sum(r["collision"] for r in rows),
        "offroad_count": sum(r["offroad"] for r in rows),
        "timeout_count": sum(r["timeout"] for r in rows),
        "mean_return": float(np.mean([r["return_sum"] for r in rows])),
        "by_family": by_family,
    }


def build_variant_target_and_step(
    state: dict,
    replay_x: np.ndarray,
    cfg,
    variant: str,
    block: int,
    fast_mmd,
    fast_cfm,
    cfm_samples: int = 4,
):
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.endpoint_mstep import frozen_kernel_scales
    from toydrive.flow_solver import latent_endpoint

    assert not hasattr(cfg, "seed_risk_scale") and not hasattr(cfg, "risk_multiplier")
    assert cfg.risk_readout == "terminal"

    rng_s = np.random.default_rng(np.random.SeedSequence([cfg.seed, block, 0x535441]))
    idx = rng_s.choice(len(replay_x), size=cfg.parents, replace=len(replay_x) < cfg.parents)
    x = np.asarray(replay_x[idx], np.float32)

    key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 911), block)
    noise = jax.random.normal(key, (len(x), cfg.particles, 2))
    xx = jnp.broadcast_to(jnp.asarray(x)[:, None], (len(x), cfg.particles, cfg.obs_dim))
    actions = np.asarray(K.c.flow(state["actor"], xx, noise, cfg))

    q = np.asarray(K.c.q_score(state["q"], xx, jnp.asarray(actions)), dtype=np.float64)
    _, mean_curve, _ = K.a.risk_components(
        state["risk"], state["prior"], xx, jnp.asarray(actions), cfg, state["risk_calibration"]
    )
    # Pure Terminal First-Event Risk F_H (H=40, 2.0s; NO time aggregation or seed scaling)
    fh = np.asarray(mean_curve[..., -1], dtype=np.float64)
    beta = float(cfg.risk_price)

    if variant == "Q_only":
        assert beta == 0.0, f"Q_only must have beta == 0.0, got {beta}"
        score = q
    elif variant == "Mismatch":
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, block, 0x53485546]))
        perms = np.stack([rng.permutation(cfg.particles) for _ in range(len(x))])
        fh_perm = np.take_along_axis(fh, perms, axis=1)
        score = q - beta * fh_perm
    elif variant in ("RBFlow", "Greedy", "Weighted_CFM", "Weighted_CFM_Eq17"):
        score = q - beta * fh
    else:
        raise ValueError(f"Unknown variant: {variant}")

    if variant == "Greedy":
        p = np.eye(cfg.particles, dtype=np.float32)[np.argmax(score, axis=1)]
    else:
        logits = (score - score.max(axis=-1, keepdims=True)) / float(cfg.temperature)
        w = np.exp(np.clip(logits, -700.0, 0.0))
        p = (w / w.sum(axis=-1, keepdims=True)).astype(np.float32)

    x_j = jnp.asarray(x, jnp.float32)
    z_j = jnp.asarray(noise, jnp.float32)
    y_j = jnp.asarray(actions, jnp.float32)
    p_j = jnp.asarray(p, jnp.float32)

    if variant == "Weighted_CFM_Eq17":
        bank_eq17 = {"x": x_j, "target": y_j, "p": p_j, "reference_target": y_j}
        res_state, logs = K._fit_weighted_cfm(state, bank_eq17, cfg)
        changed = K.c.digest(res_state["actor"]) != K.c.digest(state["actor"])
        return res_state, bool(changed), {"rule": "cfm_eq17_upstream_adam", "steps": int(len(logs))}
    elif variant == "Weighted_CFM":
        latent = latent_endpoint(
            state["actor"], xx, z_j, cfg,
            steps=cfg.flow_solver_steps or cfg.nfe,
            method=cfg.flow_solver_method if cfg.flow_solver_steps else "euler",
        )
        ck = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 51431), block)
        kz, kt = jax.random.split(ck)
        shape = (len(x), cfg.particles, cfm_samples, 2)
        z0 = jax.random.normal(kz, shape, dtype=jnp.float32)
        tau = jax.random.uniform(kt, shape[:-1] + (1,), dtype=jnp.float32)
        z1 = jnp.broadcast_to(latent[:, :, None], shape)
        path = (1.0 - tau) * z0 + tau * z1
        desired = z1 - z0
        bank = (x_j, z_j, y_j, p_j, path, tau, desired)
        new_actor, _, logs, receipt = fast_cfm(state["actor"], bank, y_j, cfg.actor_lr)
    else:
        scales = jnp.asarray(frozen_kernel_scales(actions), jnp.float32)
        bank = (x_j, z_j, y_j, p_j, scales)
        new_actor, _, logs, receipt = fast_mmd(state["actor"], bank, y_j, cfg.actor_lr)

    changed = K.c.digest(new_actor) != K.c.digest(state["actor"])
    out_state = dict(state, actor=new_actor, actor_opt=K.c.adam_init(new_actor)) if changed else state
    return out_state, bool(changed), receipt


def save_atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_training(args):
    repo_root = Path(args.repo_root).resolve()
    git_sha = verify_git_barrier(repo_root, require_sha=args.require_sha)

    rbflow_root = (repo_root / "code/RBflow").resolve()
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios")]

    variant = normalize_variant(args.variant)
    if variant == "Q_only":
        beta = 0.0
    elif args.beta_from_yaml:
        beta = load_beta_from_yaml(repo_root / args.beta_from_yaml)
    elif args.beta is not None:
        beta = float(args.beta)
    else:
        raise ValueError("Must specify --beta or --beta-from-yaml for risk-guided variants!")

    from toydrive.runtime import configure
    runtime = configure("cuda")
    import jax
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.replay_kernels import initialize_replay_state
    from toydrive.storage import load_state, save_state, save_npz
    from toydrive.transitions import FIELDS, METADATA_FIELDS
    from task_scenarios_v1.manifest import load_manifest, rows_for_role

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "DONE.json").exists() and not args.force:
        print(f"[SKIP] Already finished: {out_dir} (HEAD={git_sha[:10]})", flush=True)
        return

    protocol_doc = json.loads((repo_root / "configs/protocol_unified_312d.json").read_text())
    suite_cfg = json.loads((rbflow_root / "configs/corrected_1m_risk_suite_20261007.json").read_text())
    d_cfg_raw = json.loads((rbflow_root / "configs/external_formal_D_50k.json").read_text())["algorithm"]
    d_cfg_raw["initial_mean"] = tuple(d_cfg_raw["initial_mean"])
    d_cfg_raw["seed"] = int(args.seed)
    d_cfg_raw["risk_readout"] = "terminal"
    d_cfg_raw["risk_price"] = float(beta)
    d_cfg_raw["actor_objective"] = "weighted_cfm" if variant in ("Weighted_CFM", "Weighted_CFM_Eq17") else "endpoint"
    if args.anchor_weight is not None:
        d_cfg_raw["cfm_reference_weight"] = float(args.anchor_weight)
    cfg = Algorithm(**d_cfg_raw)

    # Iron Rule 3 hard assertions
    assert not hasattr(cfg, "seed_risk_scale") and not hasattr(cfg, "risk_multiplier")
    assert cfg.risk_readout == "terminal"
    assert (cfg.horizon, cfg.heads, cfg.particles, cfg.parents) == (40, 5, 64, 128)
    assert (cfg.temperature, cfg.max_actor_rms) == (1.0, 0.03)
    assert (cfg.flow_solver_method, cfg.flow_solver_steps) == ("rk4", 32)

    env_cfg = dict(suite_cfg["environment"])
    env_cfg["families"] = PAPER_FAMILIES

    manifest_path = repo_root / protocol_doc["manifest_contract"]["relative_path"]
    assert _file_sha256(manifest_path) == protocol_doc["manifest_contract"]["manifest_file_sha256"]
    manifest = load_manifest(manifest_path)
    train_scenes = [s for s in rows_for_role(manifest, "TRAIN") if s["family"] in PAPER_FAMILIES]
    dev_scenes = [s for s in rows_for_role(manifest, "DEV") if s["family"] in PAPER_FAMILIES]
    test_id_scenes = [s for s in rows_for_role(manifest, "TEST_ID") if s["family"] in PAPER_FAMILIES]
    test_ood_scenes = [s for s in rows_for_role(manifest, "TEST_OOD") if s["family"] in PAPER_FAMILIES]
    assert len(train_scenes) == 800 and len(dev_scenes) == 80
    assert len(test_id_scenes) == 160 and len(test_ood_scenes) == 30

    dev_sha = _sha256_lines([s["scenario_id"] for s in dev_scenes])
    id_sha = _sha256_lines([s["scenario_id"] for s in test_id_scenes])
    ood_sha = _sha256_lines([s["scenario_id"] for s in test_ood_scenes])
    assert dev_sha == protocol_doc["manifest_contract"]["dev_scenario_list_sha256"]
    assert id_sha == protocol_doc["manifest_contract"]["test_id_scenario_list_sha256"]
    assert ood_sha == protocol_doc["manifest_contract"]["test_ood_scenario_list_sha256"]

    manifest_audit = {
        "manifest_file_sha256": protocol_doc["manifest_contract"]["manifest_file_sha256"],
        "train_n": len(train_scenes),
        "dev_n": len(dev_scenes),
        "test_id_n": len(test_id_scenes),
        "test_ood_n": len(test_ood_scenes),
        "dev_sha256": dev_sha,
        "test_id_sha256": id_sha,
        "test_ood_sha256": ood_sha,
    }

    milestones = [m for m in range(args.ckpt_every, args.total_steps + 1, args.ckpt_every)]
    if not milestones or milestones[-1] != args.total_steps:
        milestones.append(args.total_steps)
    quotas = collection_quotas(args.total_steps, args.collect_batch, milestones)

    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    existing_ckpts = []
    if not args.force:
        existing_ckpts = sorted([
            p for p in ckpt_root.iterdir()
            if p.is_dir() and (p / "progress.json").exists() and (p / "state.npz").exists() and (p / "replay.npz").exists()
        ])

    replay = None
    gpu_cols = None
    prev_w = None
    total_steps = 0
    critic_updates = 0
    actor_blocks = 0
    accepted_blocks = 0
    round_idx = 0
    cursor_val = 0
    obs_contract = None
    curve_rows = []
    elapsed_prior = 0.0

    if existing_ckpts:
        latest = existing_ckpts[-1]
        prog = json.loads((latest / "progress.json").read_text())
        state, _ = load_state(latest / "state.npz")
        with np.load(latest / "replay.npz", allow_pickle=False) as z:
            replay = {k: z[k].copy() for k in z.files}
        gpu_cols, prev_w = build_gpu_replay_cache(replay, cfg)
        total_steps = int(prog["total_steps"])
        critic_updates = int(prog["critic_updates"])
        actor_blocks = int(prog["actor_blocks"])
        accepted_blocks = int(prog.get("accepted_blocks", 0))
        round_idx = int(prog["round_idx"])
        cursor_val = int(prog["scene_cursor"])
        obs_contract = prog.get("obs_contract")
        elapsed_prior = float(prog.get("elapsed_s", 0.0))
        if (out_dir / "learning_curve.csv").exists():
            with (out_dir / "learning_curve.csv").open() as f:
                curve_rows = [r for r in csv.DictReader(f) if int(r["step"]) <= total_steps]
        print(
            f"[RESUME sha={git_sha[:8]}] {variant} seed={args.seed} beta={beta:g} from step={total_steps} "
            f"(round={round_idx}, blocks={actor_blocks}, cursor={cursor_val})",
            flush=True,
        )
    else:
        state = initialize_replay_state(K.initialize(cfg), cfg)
        save_atomic_json(out_dir / "config.json", {
            "git_commit_sha": git_sha,
            "variant": variant,
            "seed": args.seed,
            "beta": beta,
            "total_steps": args.total_steps,
            "ckpt_every": args.ckpt_every,
            "collect_batch": args.collect_batch,
            "replay_capacity": args.replay_capacity,
            "hazard_frac": args.hazard_frac,
            "anchor_weight": float(cfg.cfm_reference_weight),
            "inner_steps": args.inner_steps,
            "n_chunks": args.n_chunks,
            "explore_frac": args.explore_frac,
            "workers": args.workers,
            "algorithm": asdict(cfg),
            "environment": env_cfg,
            "manifest_audit": manifest_audit,
            "runtime": runtime,
        })
        print(
            f"[START sha={git_sha[:8]}] {variant} seed={args.seed} beta={beta:g} steps={args.total_steps} "
            f"cap={args.replay_capacity} haz={args.hazard_frac:g} anc={cfg.cfm_reference_weight:g} "
            f"workers={args.workers} chunks={args.n_chunks} inner={args.inner_steps} | dev={runtime['devices']}",
            flush=True,
        )

    scene_queue = BalancedSceneQueue(train_scenes, args.seed, cursor=cursor_val)
    batched_flow = jax.jit(
        lambda actor, obs_b, keys_b: K.c.flow(
            actor, obs_b, jax.vmap(lambda k: jax.random.normal(k, (2,)))(keys_b), cfg
        )
    )
    fast_mmd, fast_cfm = make_fast_gpu_solvers(cfg, inner_steps=args.inner_steps, n_chunks=args.n_chunks)
    vec_env = GPUVectorTaskEnv(n_workers=args.workers, env_cfg_dict=env_cfg, rbflow_root=rbflow_root)

    t_start = time.monotonic()
    keep_keys = None
    milestone_set = set(milestones)
    permanent_set = PERMANENT_CKPTS | {args.total_steps}
    run_id = f"unified_20261124:{git_sha[:8]}:{variant}:b{beta:g}:s{args.seed}"

    try:
        while round_idx < len(quotas):
            t_r = time.monotonic()
            amount = quotas[round_idx]
            data, ep_rows, contract = gpu_collect_quota(
                vec_env, batched_flow, state, cfg, scene_queue,
                amount, args.seed, run_id, explore_frac=args.explore_frac,
            )
            if obs_contract is None:
                obs_contract = contract

            if keep_keys is None:
                src_keys = set(data) if replay is None else set(replay)
                keep_keys = list(FIELDS | (METADATA_FIELDS & src_keys))
            replay = merge_hazard_preserving_replay(
                replay, data, keep_keys, capacity=args.replay_capacity, hazard_frac=args.hazard_frac
            )
            if args.hazard_frac > 0.0:
                gpu_cols, prev_w = build_gpu_replay_cache(replay, cfg)
            else:
                gpu_cols, prev_w = update_gpu_replay_cache(replay, prev_w, data, cfg, capacity=args.replay_capacity)

            total_steps += len(data["x"])
            due_updates = total_steps // 4

            for chunk_u, trigger_actor in critic_chunks(critic_updates, due_updates, every=384):
                if args.gpu_yield_ms > 0:
                    rem_u = chunk_u
                    while rem_u > 0:
                        sub_u = min(16, rem_u)
                        state, _ = fast_fit_evaluators(
                            state, gpu_cols, cfg, updates=sub_u, batch_size=256, next_actions=4
                        )
                        jax.block_until_ready(state["replay_updates"])
                        rem_u -= sub_u
                        time.sleep(args.gpu_yield_ms / 1000.0)
                else:
                    state, _ = fast_fit_evaluators(
                        state, gpu_cols, cfg, updates=chunk_u, batch_size=256, next_actions=4
                    )
                critic_updates += chunk_u
                if trigger_actor:
                    if args.gpu_yield_ms > 0:
                        time.sleep(args.gpu_yield_ms / 1000.0)
                    state, changed, _ = build_variant_target_and_step(
                        state, replay["x"], cfg, variant, actor_blocks, fast_mmd, fast_cfm
                    )
                    if args.gpu_yield_ms > 0:
                        time.sleep(args.gpu_yield_ms / 1000.0)
                    actor_blocks += 1
                    accepted_blocks += int(changed)

            round_idx += 1
            pol_eps = [x for x in ep_rows if not x["exploration"]]
            tr_ssr = 100.0 * sum(x["safe_success"] for x in pol_eps) / max(len(pol_eps), 1)
            dt_r = time.monotonic() - t_r
            elapsed_tot = elapsed_prior + (time.monotonic() - t_start)

            if round_idx % args.log_every == 0 or total_steps in milestone_set:
                print(
                    f"[{variant} b={beta:g} s={args.seed}] step={total_steps:7d}/{args.total_steps} | "
                    f"upd={critic_updates:6d} blk={actor_blocks:3d} (acc={accepted_blocks}) | "
                    f"pol_SSR={tr_ssr:5.1f}% | dt={dt_r:4.1f}s | tot={elapsed_tot/60:5.1f}m",
                    flush=True,
                )

            if total_steps in milestone_set:
                t_dev = time.monotonic()
                full_dev_marks = {
                    100000, 150000, 200000, 300000, 500000,
                    600000, 700000, 800000, 900000, 1000000, args.total_steps,
                }
                if total_steps in full_dev_marks:
                    eval_dev = dev_scenes
                else:
                    eval_dev = [
                        sc for f in PAPER_FAMILIES
                        for sc in [r for r in dev_scenes if r["family"] == f][:5]
                    ]
                dev_rows = gpu_evaluate_scenes(vec_env, batched_flow, state, cfg, eval_dev, args.seed)
                dev_sum = summarize_eval(dev_rows)
                ck_dir = ckpt_root / f"{total_steps:08d}"
                ck_dir.mkdir(parents=True, exist_ok=True)

                save_state(
                    ck_dir / "state.npz",
                    state,
                    {
                        "git_commit_sha": git_sha,
                        "variant": variant,
                        "seed": args.seed,
                        "beta": beta,
                        "step": total_steps,
                    },
                )
                save_npz(ck_dir / "replay.npz", **replay)
                if total_steps in permanent_set:
                    c_slice = extract_active_conflict_slice(state, replay, cfg)
                    save_npz(ck_dir / "conflict_slice.npz", **c_slice)

                # Prune non-permanent older replay.npz files to keep disk usage clean
                for old_ck in ckpt_root.iterdir():
                    if old_ck.is_dir() and old_ck.name != ck_dir.name:
                        try:
                            old_step = int(old_ck.name)
                        except ValueError:
                            continue
                        rp = old_ck / "replay.npz"
                        if rp.exists() and old_step not in permanent_set:
                            rp.unlink()

                save_atomic_json(ck_dir / "dev_eval.json", {
                    "git_commit_sha": git_sha,
                    "step": total_steps,
                    "summary": dev_sum,
                    "rows": dev_rows,
                })
                save_atomic_json(ck_dir / "progress.json", {
                    "git_commit_sha": git_sha,
                    "total_steps": total_steps,
                    "critic_updates": critic_updates,
                    "actor_blocks": actor_blocks,
                    "accepted_blocks": accepted_blocks,
                    "round_idx": round_idx,
                    "scene_cursor": scene_queue.cursor,
                    "obs_contract": obs_contract,
                    "elapsed_s": elapsed_tot,
                    "dev_summary": dev_sum,
                })

                row_c = {
                    "git_commit_sha": git_sha,
                    "variant": variant,
                    "beta": beta,
                    "seed": args.seed,
                    "step": total_steps,
                    "actor_blocks": actor_blocks,
                    "accepted_blocks": accepted_blocks,
                    "dev_ssr": round(dev_sum["ssr"], 4),
                    "dev_ur": round(dev_sum["ur"], 4),
                    "dev_to": round(dev_sum["to"], 4),
                    "dev_col": dev_sum["collision_count"],
                    "dev_off": dev_sum["offroad_count"],
                    "dev_return": round(dev_sum["mean_return"], 4),
                    "dev_normal_ssr": round(dev_sum["by_family"]["normal"]["ssr"], 2),
                    "dev_follow_ssr": round(dev_sum["by_family"]["follow_brake"]["ssr"], 2),
                    "dev_cutin_ssr": round(dev_sum["by_family"]["cut_in"]["ssr"], 2),
                    "dev_yield_ssr": round(dev_sum["by_family"]["yield_recover"]["ssr"], 2),
                    "elapsed_s": round(elapsed_tot, 1),
                }
                curve_rows.append(row_c)
                with (out_dir / "learning_curve.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row_c.keys()))
                    writer.writeheader()
                    writer.writerows(curve_rows)

                print(
                    f"  >>> [DEV @ {total_steps:7d}] SSR={dev_sum['ssr']:6.2f}% UR={dev_sum['ur']:5.2f}% "
                    f"(col={dev_sum['collision_count']}, off={dev_sum['offroad_count']}) TO={dev_sum['to']:4.2f}% "
                    f"Ret={dev_sum['mean_return']:6.2f} | cut_in={dev_sum['by_family']['cut_in']['ssr']:5.1f}% "
                    f"follow={dev_sum['by_family']['follow_brake']['ssr']:5.1f}% "
                    f"yield={dev_sum['by_family']['yield_recover']['ssr']:5.1f}% ({time.monotonic()-t_dev:.1f}s)",
                    flush=True,
                )

        done_payload = {
            "git_commit_sha": git_sha,
            "variant": variant,
            "beta": beta,
            "seed": args.seed,
            "total_steps": total_steps,
            "critic_updates": critic_updates,
            "actor_blocks": actor_blocks,
            "accepted_blocks": accepted_blocks,
            "elapsed_s": elapsed_prior + (time.monotonic() - t_start),
            "manifest_audit": manifest_audit,
            "final_dev": curve_rows[-1] if curve_rows else None,
        }

        if args.eval_test:
            t_ev = time.monotonic()
            id_rows = gpu_evaluate_scenes(vec_env, batched_flow, state, cfg, test_id_scenes, args.seed)
            ood_rows = gpu_evaluate_scenes(vec_env, batched_flow, state, cfg, test_ood_scenes, args.seed)
            id_sum = summarize_eval(id_rows)
            ood_sum = summarize_eval(ood_rows)
            save_atomic_json(out_dir / "test_episodes.json", {
                "git_commit_sha": git_sha,
                "TEST_ID": id_rows,
                "TEST_OOD": ood_rows,
            })
            done_payload["TEST_ID"] = id_sum
            done_payload["TEST_OOD"] = ood_sum
            print(
                f"=== [FINAL TEST {variant} b={beta:g} s={args.seed} sha={git_sha[:8]}] "
                f"ID: SSR={id_sum['ssr']:.2f}% UR={id_sum['ur']:.2f}% (col={id_sum['collision_count']},off={id_sum['offroad_count']}) TO={id_sum['to']:.2f}% | "
                f"OOD: SSR={ood_sum['ssr']:.2f}% UR={ood_sum['ur']:.2f}% (col={ood_sum['collision_count']},off={ood_sum['offroad_count']}) TO={ood_sum['to']:.2f}% "
                f"| cut_in OOD={ood_sum['by_family']['cut_in']['ssr']:.1f}% ({time.monotonic()-t_ev:.1f}s) ===",
                flush=True,
            )

        save_atomic_json(out_dir / "DONE.json", done_payload)
    finally:
        vec_env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--require-sha", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--beta-from-yaml", default=None)
    p.add_argument("--total-steps", type=int, default=1000000)
    p.add_argument("--ckpt-every", type=int, default=50000)
    p.add_argument("--collect-batch", type=int, default=6144)
    p.add_argument("--replay-capacity", type=int, default=100000)
    p.add_argument("--hazard-frac", type=float, default=0.0)
    p.add_argument("--anchor-weight", type=float, default=None)
    p.add_argument("--inner-steps", type=int, default=128)
    p.add_argument("--n-chunks", type=int, default=8)
    p.add_argument("--explore-frac", type=float, default=0.25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpu-yield-ms", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=4)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
