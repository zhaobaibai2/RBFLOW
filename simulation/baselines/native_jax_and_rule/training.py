"""Shared training loop for the tracked JAX MetaDrive baseline arms.

This module is safe to import while a spawned collector is starting: it does
not import JAX.  The learner class is imported only after all MetaDrive CPU
workers are alive.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import time
from typing import Any, Mapping

import numpy as np

from .parallel_env import ParallelMetaDrive
from .jax_config import configure_jax_memory
from .replay import ReplayBuffer, RiskSequenceBuffer
from .tensorboard import BaselineLogger


def _jsonable(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _repo_root() -> Path:
    configured = os.environ.get("RBFLOW_REPO_ROOT")
    return Path(configured).resolve() if configured else Path(__file__).resolve().parents[3]


def _git_context() -> dict[str, Any]:
    root = _repo_root()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all",
             "--", ".", ":(exclude)results/**"],
            text=True,
            stderr=subprocess.STDOUT,
        )
        return {
            "repo_root": str(root),
            "commit": commit,
            "dirty": bool(status.strip()),
            "status_porcelain": status.splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"repo_root": str(root), "commit": None, "dirty": None, "error": str(exc)}


def _runtime_context() -> dict[str, Any]:
    path = _repo_root() / "our" / "RBflow" / "baselines" / "results" / "_runtime" / "selected_env.json"
    if not path.is_file():
        return {"manifest_path": str(path), "manifest_sha256": None, "selected_environment": None}
    from .formal_protocol import file_hash, read_json

    return {
        "manifest_path": str(path),
        "manifest_sha256": file_hash(path),
        "selected_environment": read_json(path),
    }


def _scenario_rows(args) -> list[dict[str, Any]]:
    task_manifest_path = getattr(args, "task_scenario_manifest", None)
    if task_manifest_path:
        from task_scenarios_v1.manifest import load_manifest, rows_for_role

        manifest = load_manifest(task_manifest_path)
        return rows_for_role(manifest, "TRAIN")
    if getattr(args, "scenario_manifest", None):
        from .formal_protocol import load_formal_manifest, scenarios_for_training

        manifest = load_formal_manifest(args.scenario_manifest)
        if int(args.cohort_seed) != int(manifest["cohort_seed"]):
            raise ValueError("--cohort-seed disagrees with the frozen formal scenario manifest")
        return scenarios_for_training(args.scenario_manifest)
    from rbflow.scenarios import make_registered_scenarios

    rows = make_registered_scenarios(count_per_family=args.count_per_family, seed=args.cohort_seed)
    return [row for row in rows if row["split"] == "train"]


def _make_agent(algorithm: str, args, obs_dim: int = 50):
    if algorithm == "sac":
        from .jax_sac import SACAgent, SACHyperParams

        return SACAgent(
            hyperparams=SACHyperParams(
                obs_dim=obs_dim,
                hidden_dim=args.hidden_dim,
                batch_size=args.batch_size,
                gamma=args.gamma,
                tau=args.tau,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                alpha_lr=args.alpha_lr,
            ),
            seed=args.seed,
        )
    if algorithm == "sac_lagrangian":
        from .jax_sac_lagrangian import SACLagrangianAgent, SACLagrangianHyperParams

        return SACLagrangianAgent(
            hyperparams=SACLagrangianHyperParams(
                obs_dim=obs_dim,
                hidden_dim=args.hidden_dim,
                batch_size=args.batch_size,
                gamma=args.gamma,
                tau=args.tau,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                cost_critic_lr=args.cost_critic_lr,
                alpha_lr=args.alpha_lr,
                lambda_lr=args.lambda_lr,
                cost_budget=args.cost_budget,
                initial_lambda=args.initial_lambda,
            ),
            seed=args.seed,
        )
    if algorithm == "dasac_fixed_epsilon":
        from .dasac_metadrive import DASACFixedEpsilonAgent, DASACHyperParams

        return DASACFixedEpsilonAgent(
            hyperparams=DASACHyperParams(
                obs_dim=obs_dim,
                hidden_dim=args.hidden_dim,
                batch_size=args.batch_size,
                gamma=args.gamma,
                tau=args.tau,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                risk_critic_lr=args.risk_critic_lr,
                safe_actor_lr=args.safe_actor_lr,
                alpha_lr=args.alpha_lr,
                lambda_lr=args.dasac_lambda_lr,
                risk_sequence_length=args.risk_sequence_length,
                initial_lambda=args.dasac_initial_lambda,
                epsilon=0.10,
                dual_update_interval=args.dual_update_interval,
                risk_gamma=args.risk_gamma,
                risk_target_tau=args.risk_target_tau,
            ),
            seed=args.seed,
        )
    if algorithm in ("cfm_flow", "safe_cfm_prediction_correction"):
        from .jax_flow import FlowAgent, FlowHyperParams

        return FlowAgent(
            hyperparams=FlowHyperParams(
                obs_dim=obs_dim,
                hidden_dim=args.hidden_dim,
                batch_size=args.batch_size,
                gamma=args.gamma,
                tau=args.tau,
                flow_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                cost_critic_lr=args.flow_cost_critic_lr,
                flow_steps=args.flow_steps,
                flow_matching_weight=args.flow_matching_weight,
                q_weight=args.flow_q_weight,
                advantage_temperature=args.flow_advantage_temperature,
                max_advantage_weight=args.flow_max_advantage_weight,
                cost_budget=args.flow_cost_budget,
                safety_weight=args.flow_safety_weight,
                correction_steps=args.flow_correction_steps,
                correction_step_size=args.flow_correction_step_size,
            ),
            seed=args.seed,
            safe=algorithm == "safe_cfm_prediction_correction",
        )
    raise ValueError(f"Unknown baseline algorithm: {algorithm}")


def _load_agent(algorithm: str, path: Path):
    if algorithm == "sac":
        from .jax_sac import SACAgent
        return SACAgent.from_checkpoint(path)
    if algorithm == "sac_lagrangian":
        from .jax_sac_lagrangian import SACLagrangianAgent
        return SACLagrangianAgent.from_checkpoint(path)
    if algorithm == "dasac_fixed_epsilon":
        from .dasac_metadrive import DASACFixedEpsilonAgent
        return DASACFixedEpsilonAgent.from_checkpoint(path)
    if algorithm in ("cfm_flow", "safe_cfm_prediction_correction"):
        from .jax_flow import FlowAgent
        return FlowAgent.from_checkpoint(path)
    raise ValueError(f"Unknown baseline algorithm: {algorithm}")


def _checkpoint_paths(out: Path, step: int) -> dict[str, Path]:
    prefix = out / "checkpoints" / f"step_{step:09d}"
    return {
        "agent": prefix.with_suffix(".pkl"),
        "replay": prefix.with_name(prefix.name + "_replay.pkl"),
        "risk_replay": prefix.with_name(prefix.name + "_risk_replay.pkl"),
        "state": prefix.with_name(prefix.name + "_state.pkl"),
        "receipt": prefix.with_name(prefix.name + "_COMPLETE.json"),
    }


def _save_checkpoint(out: Path, checkpoint_step: int, agent, replay, risk_replay,
                     env_steps: int, updates: int, scenario_hash: str,
                     method: str, random_actions) -> None:
    paths = _checkpoint_paths(out, checkpoint_step)
    if paths["receipt"].is_file():
        return
    temporary = {name: path.with_name(path.name + ".tmp")
                 for name, path in paths.items() if name != "receipt"}
    agent.save(temporary["agent"], metadata={
        "env_steps": env_steps, "checkpoint_step": checkpoint_step,
        "updates": updates, "scenario_hash": scenario_hash, "algorithm": method,
    })
    replay.save(temporary["replay"])
    if risk_replay is not None:
        risk_replay.save(temporary["risk_replay"])
    with temporary["state"].open("wb") as stream:
        pickle.dump({
            "env_steps": env_steps, "updates": updates,
            "random_actions_rng": random_actions.bit_generator.state,
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
            "environment_restart_boundary": True,
        }, stream, protocol=pickle.HIGHEST_PROTOCOL)
    for name in ("agent", "replay", "risk_replay", "state"):
        if name == "risk_replay" and risk_replay is None:
            continue
        os.replace(temporary[name], paths[name])
    _write_json(paths["receipt"], {
        "schema": "rbflow-baseline-durable-checkpoint-v1", "status": "COMPLETED",
        "checkpoint_step": checkpoint_step, "actual_env_steps": env_steps,
        "updates": updates, "algorithm": method,
        "files": {name: str(path) for name, path in paths.items()
                  if name != "risk_replay" or risk_replay is not None},
    })


def _episode_state() -> dict[str, Any]:
    return {
        "episode_return": 0.0,
        "length": 0,
        "cost_steps": 0.0,
        "union_event": 0.0,
        "collision": 0.0,
        "offroad": 0.0,
        "low_ttc": 0.0,
        "unknown_ttc": 0.0,
        "success": 0.0,
        "distance": 0.0,
        "progress": 0.0,
        "speed_sum": 0.0,
        "comfort_reward_sum": 0.0,
        "action_delta_sq_sum": 0.0,
        "sim_time": 0.0,
        "previous_action": np.zeros((2,), dtype=np.float32),
        "route_start": None,
        "route_remaining": None,
        "scenario_id": "",
        "parent_scenario_id": "",
        "scenario_family": "",
        "scenario_seed": 0,
        "scenario_split": "",
        "route_completion_direct": None,
    }


def _accumulate_episode(state: dict[str, Any], reward: float, action: np.ndarray, info: Mapping[str, Any]) -> None:
    components = info.get("cost_components", {})
    reward_parts = info.get("reward_components", {})
    state["episode_return"] += float(reward)
    state["length"] += 1
    state["cost_steps"] += float(info.get("cost", 0.0))
    state["union_event"] = max(
        state["union_event"],
        float(any(float(components.get(name, 0.0)) > 0 for name in ("collision", "offroad", "low_ttc"))),
    )
    state["collision"] = max(state["collision"], float(components.get("collision", info.get("collision", 0.0))))
    state["offroad"] = max(state["offroad"], float(components.get("offroad", info.get("out_of_road", 0.0))))
    state["low_ttc"] = max(state["low_ttc"], float(components.get("low_ttc", 0.0)))
    state["unknown_ttc"] = max(state["unknown_ttc"], float(bool(info.get("cost_unknown_ttc", False))))
    state["success"] = max(state["success"], float(
        info.get("terminal_reason") == "success" or info.get("arrive_dest", False)))
    state["distance"] += float(info.get("distance_m", 0.0))
    state["progress"] += float(reward_parts.get("progress", 0.0))
    state["speed_sum"] += float(info.get("context", {}).get("state", [0.0, 0.0, 0.0, 0.0])[3])
    state["comfort_reward_sum"] += float(reward_parts.get("comfort", 0.0))
    state["sim_time"] = float(info.get("sim_time", state["sim_time"]))
    if info.get("route_completion") is not None:
        state["route_completion_direct"] = float(info["route_completion"])
    previous = np.asarray(state["previous_action"], dtype=np.float32)
    state["action_delta_sq_sum"] += float(np.sum(np.square(np.asarray(action, dtype=np.float32) - previous)))
    state["previous_action"] = np.asarray(action, dtype=np.float32).copy()
    route_remaining = info.get("context", {}).get("route_remaining")
    if route_remaining is not None:
        route_remaining = float(route_remaining)
        if state["route_start"] is None:
            state["route_start"] = route_remaining
        state["route_remaining"] = route_remaining
    for name in ("scenario_id", "parent_scenario_id", "scenario_family", "scenario_seed", "scenario_split"):
        if name in info:
            state[name] = info[name]


def _episode_record(state: Mapping[str, Any], env_steps: int, method: str) -> dict[str, Any]:
    length = max(1, int(state["length"]))
    route_start = state.get("route_start")
    route_remaining = state.get("route_remaining")
    route_completion = 0.0
    if state.get("route_completion_direct") is not None:
        route_completion = float(np.clip(state["route_completion_direct"], 0.0, 1.0))
    elif route_start is not None and route_start > 0.0 and route_remaining is not None:
        route_completion = float(np.clip((route_start - route_remaining) / route_start, 0.0, 1.0))
    return {
        "method": method,
        "scenario_id": state["scenario_id"],
        "parent_scenario_id": state["parent_scenario_id"],
        "scenario_family": state["scenario_family"],
        "scenario_seed": state["scenario_seed"],
        "split": state["scenario_split"],
        "episode_return": float(state["episode_return"]),
        "length": int(state["length"]),
        "cost_steps": float(state["cost_steps"]),
        "cost_per_100_steps": 100.0 * float(state["cost_steps"]) / length,
        "union_event": float(state["union_event"]),
        "collision": float(state["collision"]),
        "offroad": float(state["offroad"]),
        "low_ttc": float(state["low_ttc"]),
        "unknown_ttc": float(state["unknown_ttc"]),
        "success": float(state["success"]),
        "distance": float(state["distance"]),
        "progress": float(state["progress"]),
        "mean_speed": float(state["speed_sum"] / length),
        "route_completion": route_completion,
        "comfort_reward_sum": float(state["comfort_reward_sum"]),
        "mean_action_delta_sq": float(state["action_delta_sq_sum"] / length),
        "sim_time": float(state["sim_time"]),
        "env_steps": int(env_steps),
    }


def _transition_metrics(rewards, infos, actions):
    reward_parts = defaultdict(list)
    cost_parts = defaultdict(list)
    speeds = []
    distances = []
    for reward, info in zip(rewards, infos):
        reward_parts["reward"].append(float(reward))
        for name, value in info.get("reward_components", {}).items():
            reward_parts[name].append(float(value))
        components = info.get("cost_components", {})
        for name in ("collision", "offroad", "low_ttc"):
            cost_parts[name].append(float(components.get(name, 0.0)))
        cost_parts["cost"].append(float(info.get("cost", 0.0)))
        cost_parts["unknown_ttc"].append(float(bool(info.get("cost_unknown_ttc", False))))
        speeds.append(float(info.get("context", {}).get("state", [0, 0, 0, 0])[3]))
        distances.append(float(info.get("distance_m", 0.0)))
    values = {name: float(np.mean(items)) for name, items in reward_parts.items()}
    values.update({name: float(np.mean(items)) for name, items in cost_parts.items()})
    values["speed"] = float(np.mean(speeds))
    values["distance"] = float(np.mean(distances))
    actions = np.asarray(actions, dtype=np.float32)
    values.update(
        {
            "steering_mean": float(np.mean(actions[:, 0])),
            "steering_std": float(np.std(actions[:, 0])),
            "longitudinal_mean": float(np.mean(actions[:, 1])),
            "longitudinal_std": float(np.std(actions[:, 1])),
            "saturation_fraction": float(np.mean(np.max(np.abs(actions), axis=1) >= 0.999)),
            "action_delta_sq": float(np.mean(np.square(actions))),
        }
    )
    return values


def _write_episode_detail(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(row), sort_keys=True, allow_nan=False) + "\n")
        handle.flush()


def _resource_metrics(env, runtime_stats: Mapping[str, Any]) -> dict[str, float]:
    import psutil

    if not hasattr(env, "_learner_process"):
        env._learner_process = psutil.Process(os.getpid())
    process = env._learner_process
    snapshot = env.resource_snapshot()
    allocator = runtime_stats.get("allocator", {})
    values = {
        "learner_cpu_percent": float(process.cpu_percent(interval=None)),
        "learner_rss_bytes": float(process.memory_info().rss),
        "worker_cpu_percent_sum": float(snapshot.get("worker_cpu_percent_sum", 0.0)),
        "worker_rss_bytes_sum": float(snapshot.get("worker_rss_bytes_sum", 0.0)),
        "live_worker_count": float(snapshot.get("live_worker_count", 0.0)),
        "worker_count": float(snapshot.get("worker_count", env.num_envs)),
        "requested_gpu_memory_fraction": float(
            allocator.get(
                "requested_gpu_memory_fraction",
                runtime_stats["jax"].get("requested_gpu_memory_fraction", 0.80),
            )
        ),
    }
    for name in (
        "bytes_in_use",
        "peak_bytes_in_use",
        "bytes_limit",
        "pool_bytes",
        "bytes_reserved",
        "nvidia_smi_memory_used_mib",
        "nvidia_smi_memory_total_mib",
        "nvidia_smi_utilization_percent",
    ):
        value = allocator.get(name)
        if value is not None:
            values[name] = float(value)
    return values


def run_training(algorithm: str, args) -> dict[str, Any]:
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if args.steps > 1_000_000:
        raise ValueError("The user-locked maximum is 1,000,000 environment steps per run")
    transitions_per_update = int(getattr(args, "transitions_per_update", 8))
    if transitions_per_update < 1 or int(args.gradient_steps) < 1:
        raise ValueError("Update cadence values must be positive")
    resume = Path(args.resume).resolve() if getattr(args, "resume", None) else None
    jax_memory_config = configure_jax_memory(args.memory_fraction, preallocate=True)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    np.random.seed(args.seed)
    random.seed(args.seed)
    rows = _scenario_rows(args)
    scenario_hash = _sha256_json(rows)
    git = _git_context()
    runtime_context = _runtime_context()
    formal_context = None
    task_context = None
    task_manifest = None
    task_manifest_path = getattr(args, "task_scenario_manifest", None)
    if task_manifest_path:
        from task_scenarios_v1.manifest import load_manifest

        task_manifest = load_manifest(task_manifest_path)
        task_context = {
            "path": str(Path(task_manifest_path).resolve()),
            "sha256": hashlib.sha256(Path(task_manifest_path).read_bytes()).hexdigest(),
            "manifest_sha256": task_manifest["manifest_sha256"],
            "schema": task_manifest["schema"],
            "definition_sha256": task_manifest["definition_sha256"],
            "training_role": "TRAIN",
            "training_scene_count": len(task_manifest["scenes"]["TRAIN"]),
            "event_semantics": "collision OR offroad; TTC is not part of this scene law",
        }
        if int(args.workers) != 2:
            raise ValueError("312-D campaign uses two CPU environment workers per GPU lane")
    if getattr(args, "scenario_manifest", None):
        from .formal_protocol import file_hash, load_formal_manifest

        formal_path = Path(args.scenario_manifest).resolve()
        formal_manifest = load_formal_manifest(formal_path)
        native_lidar_amendment = formal_manifest.get("schema") == "rbflow-native-lidar-development-manifest-v1"
        if git.get("dirty") and not native_lidar_amendment:
            raise RuntimeError("Formal baseline run requires a clean Git worktree")
        if int(args.workers) != 8:
            raise ValueError("Repaired Flow comparison requires eight CPU rollout workers")
        formal_context = {
            "path": str(formal_path),
            "sha256": file_hash(formal_path),
            "manifest_id": formal_manifest["manifest_id"],
            "training_role": formal_manifest["training"]["role"],
            "formal_budget": int(formal_manifest["formal_training_budget"]),
            "formal_seeds": list(formal_manifest["formal_seeds"]),
            "protocol_amendment": formal_manifest.get("protocol_amendment"),
            "comparison_scope": ("native_lidar_development_amendment" if native_lidar_amendment
                                 else "frozen_formal_protocol"),
        }
        if args.steps == formal_manifest["formal_training_budget"]:
            formal_context["budget_status"] = "PASS"
        else:
            formal_context["budget_status"] = "SMOKE_OR_PARTIAL"
    out = Path(args.out)
    if resume is None and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory; refusing to mix runs: {out}")
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(resume)
    out.mkdir(parents=True, exist_ok=True)
    method = {
        "sac": "SAC-JAX",
        "sac_lagrangian": "SAC-Lagrangian-JAX",
        "dasac_fixed_epsilon": "DASAC-fixed-epsilon-JAX",
        "cfm_flow": "CFM-Flow-JAX",
        "safe_cfm_prediction_correction": "SafeCFM-PredictionCorrection-JAX",
    }[algorithm]
    manifest = {
        "schema": "rbflow-jax-baseline-run-v1",
        "status": "running",
        "algorithm": algorithm,
        "method": method,
        "seed": int(args.seed),
        "cohort_seed": int(args.cohort_seed),
        "training_scenarios_sha256": scenario_hash,
        "training_scenario_count": len(rows),
        "requested_steps": int(args.steps),
        "workers_requested": int(args.workers),
        "max_steps_per_episode": int(args.max_steps),
        "config": vars(args),
        "git": git,
        "runtime_environment": runtime_context,
        "jax_memory_config": jax_memory_config,
        "formal_scenario_manifest": formal_context,
        "task_scenario_manifest": task_context,
        "protocol": (
            formal_manifest["protocol"]
            if formal_context is not None
            else None
        ),
        "reproducibility": {
            "config_frozen": (formal_context is not None and
                              formal_context["comparison_scope"] == "frozen_formal_protocol"),
            "source_rows_are_registered": True,
            "max_steps_enforced": True,
        },
        "started_at_unix": time.time(),
        "last_logged_env_steps": -int(args.log_interval),
        "transitions_per_update": transitions_per_update,
        "resume_segments": [],
    }
    if resume is not None:
        previous_manifest = json.loads((out / "run_manifest.json").read_text())
        for key in ("algorithm", "seed", "training_scenarios_sha256", "requested_steps"):
            if previous_manifest.get(key) != manifest.get(key):
                raise ValueError(f"Resume contract mismatch: {key}")
        manifest["started_at_unix"] = previous_manifest["started_at_unix"]
        manifest["last_logged_env_steps"] = previous_manifest.get("last_logged_env_steps", -int(args.log_interval))
        manifest["resume_segments"] = list(previous_manifest.get("resume_segments", []))
        manifest["resume_segments"].append({"checkpoint": str(resume), "resumed_at_unix": time.time()})
    _write_json(out / "run_manifest.json", manifest)
    details_path = out / "metrics" / "episodes_detail.jsonl"
    details_path.parent.mkdir(parents=True, exist_ok=True)
    env = None
    logger = None
    agent = None
    try:
        # Start all MetaDrive processes before importing the JAX learner.
        if task_manifest is not None:
            from .task_scenarios_env import TaskObservationConfig
            obs_config = TaskObservationConfig()
        else:
            from .metadrive_env import observation_config
            obs_config = observation_config(
                getattr(args, 'observation_version', 'metadrive-lidar-state-v1'),
                lidar_num_lasers=getattr(args, 'lidar_num_lasers', 240),
                lidar_num_others=getattr(args, 'lidar_num_others', 4))
        if resume is not None and previous_manifest.get('observation') != obs_config.to_dict():
            raise ValueError('Resume observation protocol mismatch')
        if formal_context is not None and obs_config.obs_dim != formal_manifest['protocol']['observation']['dim']:
            raise ValueError('Frozen formal manifest has a different observation dimension')
        env = ParallelMetaDrive(
            rows, workers=args.workers, max_steps=args.max_steps, config=obs_config,
            backend="task_scenarios_v1" if task_manifest is not None else "rbflow",
            task_environment={
                "max_steps": args.max_steps,
                "observation_time_scale_steps": int(getattr(args, "task_observation_time_scale", 1000)),
            } if task_manifest is not None else None,
        )
        worker_audit = env.worker_audit()
        manifest["worker_audit"] = worker_audit
        manifest["worker_isolation"] = {
            "all_workers_without_jax": all(not report["jax_imported"] for report in worker_audit),
            "worker_count": len(worker_audit),
        }
        _write_json(out / "run_manifest.json", manifest)
        from .jax_runtime import allocator_stats, runtime_snapshot

        runtime = runtime_snapshot()
        agent = _load_agent(algorithm, resume) if resume is not None else _make_agent(algorithm, args, obs_config.obs_dim)
        if agent.hyperparams.obs_dim != obs_config.obs_dim:
            raise ValueError('Checkpoint observation dimension does not match collector')
        manifest['observation'] = obs_config.to_dict()
        manifest["hyperparams"] = agent.hyperparams.to_dict()
        manifest["risk_semantics"] = getattr(agent, "risk_semantics", None)
        manifest["deployment_policy"] = getattr(agent, "deployment_policy", "primary_actor")
        _write_json(out / "run_manifest.json", manifest)
        replay = ReplayBuffer(args.replay_size, obs_dim=obs_config.obs_dim, action_dim=2, seed=args.seed)
        risk_replay = None
        if algorithm == "dasac_fixed_epsilon":
            risk_replay = RiskSequenceBuffer(
                args.replay_size,
                sequence_length=args.risk_sequence_length,
                obs_dim=obs_config.obs_dim,
                action_dim=2,
                workers=env.num_envs,
                seed=args.seed + 1009,
            )
        resume_state = None
        if resume is not None:
            checkpoint_step = int(agent.checkpoint_metadata["checkpoint_step"])
            paths = _checkpoint_paths(out, checkpoint_step)
            if resume != paths["agent"] or not paths["receipt"].is_file():
                raise ValueError("Resume checkpoint is not a completed durable checkpoint")
            replay.load(paths["replay"])
            if risk_replay is not None:
                risk_replay.load(paths["risk_replay"])
            with paths["state"].open("rb") as stream:
                resume_state = pickle.load(stream)
        logger = BaselineLogger(out)
        logger.log("resources", 0, _resource_metrics(env, runtime))
        observations, _ = env.reset()
        previous_actions = np.zeros((env.num_envs, 2), dtype=np.float32)
        episode_states = [_episode_state() for _ in range(env.num_envs)]
        random_actions = np.random.default_rng(args.seed)
        env_steps = int(resume_state["env_steps"]) if resume_state else 0
        updates = int(resume_state["updates"]) if resume_state else 0
        if resume_state:
            random_actions.bit_generator.state = resume_state["random_actions_rng"]
            np.random.set_state(resume_state["numpy_rng"])
            random.setstate(resume_state["python_rng"])
        started = time.perf_counter()
        action_seconds = 0.0
        collector_seconds = 0.0
        update_seconds = 0.0
        latest_train_metrics = None
        while env_steps < args.steps:
            action_start = time.perf_counter()
            if env_steps < args.learning_starts:
                actions = random_actions.uniform(-1.0, 1.0, size=(env.num_envs, 2)).astype(np.float32)
            else:
                actions = agent.act_batch(observations, stochastic=True)
            action_seconds += time.perf_counter() - action_start
            collector_start = time.perf_counter()
            active = list(range(min(env.num_envs, args.steps - env_steps)))
            next_observations, rewards, terminated, truncated, infos = env.step(actions, indices=active)
            collector_seconds += time.perf_counter() - collector_start
            transition_values = _transition_metrics(
                rewards[active], [infos[index] for index in active], actions[active])
            transition_values["action_delta_sq"] = float(np.mean(np.square(actions - previous_actions)))
            previous_actions = actions.copy()
            for index in active:
                info = infos[index]
                replay.add(
                    observations[index],
                    actions[index],
                    float(rewards[index]),
                    next_observations[index],
                    bool(terminated[index]),
                    float(info.get("cost", 0.0)),
                )
                if risk_replay is not None:
                    risk_replay.add(
                        index,
                        observations[index],
                        actions[index],
                        float(info.get("cost", 0.0)),
                        next_observations[index],
                        bool(terminated[index] or truncated[index]),
                        bool(terminated[index] or truncated[index]),
                    )
                _accumulate_episode(episode_states[index], float(rewards[index]), actions[index], info)
            observations = next_observations
            env_steps += len(active)
            for index in active:
                if terminated[index] or truncated[index]:
                    row = _episode_record(episode_states[index], env_steps, method)
                    _write_episode_detail(details_path, row)
                    episode_values = {
                        key: value
                        for key, value in row.items()
                        if isinstance(value, (int, float)) and key not in {"scenario_seed"}
                    }
                    logger.log("episode", env_steps, episode_values)
                    episode_states[index] = _episode_state()
                    observations[index], _ = env.reset_one(index)
                    previous_actions[index] = 0.0
            if env_steps >= args.learning_starts and len(replay) >= args.batch_size:
                update_target = (((env_steps - args.learning_starts) // transitions_per_update) + 1) * int(args.gradient_steps)
                while updates < update_target:
                    if risk_replay is not None and len(risk_replay) < args.batch_size:
                        break
                    update_start = time.perf_counter()
                    batch = replay.sample(args.batch_size)
                    if risk_replay is not None:
                        metrics = agent.update(batch, risk_replay.sample(args.batch_size))
                    else:
                        metrics = agent.update(batch)
                    update_seconds += time.perf_counter() - update_start
                    updates += 1
                    metrics.update(env_steps=float(env_steps), update_step=float(updates))
                    metrics.update(replay_size=float(len(replay)), replay_fill=len(replay) / replay.capacity)
                    if risk_replay is not None:
                        metrics.update(risk_replay_size=float(len(risk_replay)),
                                       risk_replay_fill=len(risk_replay) / risk_replay.capacity)
                    # Preserve a useful 1k-step learning curve without forcing JSON and
                    # TensorBoard serialization after every gradient update.  This only
                    # changes telemetry frequency; every update above is still executed.
                    latest_train_metrics = metrics
            if env_steps - int(manifest["last_logged_env_steps"]) >= args.log_interval:
                if latest_train_metrics is not None:
                    logger.log("train", env_steps, latest_train_metrics)
                transition_values["performance/action_seconds"] = action_seconds
                transition_values["performance/collector_seconds"] = collector_seconds
                transition_values["performance/update_seconds"] = update_seconds
                elapsed = max(time.perf_counter() - started, 1e-9)
                transition_values["performance/env_steps_per_second"] = env_steps / elapsed
                transition_values["performance/updates_per_second"] = updates / elapsed
                transition_values["action/steering_mean"] = transition_values.pop("steering_mean")
                transition_values["action/steering_std"] = transition_values.pop("steering_std")
                transition_values["action/longitudinal_mean"] = transition_values.pop("longitudinal_mean")
                transition_values["action/longitudinal_std"] = transition_values.pop("longitudinal_std")
                transition_values["action/saturation_fraction"] = transition_values.pop("saturation_fraction")
                transition_values["action/mean_action_delta_sq"] = transition_values.pop("action_delta_sq")
                logger.log("env", env_steps, transition_values)
                logger.log(
                    "resources",
                    env_steps,
                    _resource_metrics(env, {"jax": runtime["jax"], "allocator": allocator_stats()}),
                )
                logger.flush()
                manifest["last_logged_env_steps"] = env_steps
                if args.checkpoint_every > 0:
                    checkpoint_step = (env_steps // args.checkpoint_every) * args.checkpoint_every
                    if checkpoint_step > 0:
                        _save_checkpoint(out, checkpoint_step, agent, replay, risk_replay,
                                         env_steps, updates, scenario_hash, method,
                                         random_actions)
        agent.save(
            out / "model.pkl",
            metadata={
                "env_steps": env_steps,
                "updates": updates,
                "scenario_hash": scenario_hash,
                "algorithm": method,
                "runtime": runtime,
                "git_commit": git.get("commit"),
                "formal_manifest_id": (formal_context or {}).get("manifest_id"),
            },
        )
        replay.save(out / "replay.pkl")
        if risk_replay is not None:
            risk_replay.save(out / "risk_replay.pkl")
        if args.checkpoint_every > 0:
            _save_checkpoint(out, env_steps, agent, replay, risk_replay,
                             env_steps, updates, scenario_hash, method,
                             random_actions)
        logger.flush()
        manifest.update(
            {
                "status": "PASS",
                "actual_env_steps": env_steps,
                "updates": updates,
                "actual_workers": env.num_envs,
                "runtime": runtime,
                "finished_at_unix": time.time(),
                "wall_clock_seconds": time.perf_counter() - started,
                "model_sha256": hashlib.sha256((out / "model.pkl").read_bytes()).hexdigest(),
                "artifacts": {
                    "model": str(out / "model.pkl"),
                    "replay": str(out / "replay.pkl"),
                    "episodes": str(details_path),
                    "tensorboard": str(out / "tensorboard"),
                },
            }
        )
        _write_json(out / "run_manifest.json", manifest)
        return manifest
    except BaseException as exc:
        _write_json(
            out / "FAILED.json",
            {
                "status": "FAIL",
                "algorithm": algorithm,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "manifest": str(out / "run_manifest.json"),
                "at_unix": time.time(),
            },
        )
        raise
    finally:
        if logger is not None:
            logger.close()
        if env is not None:
            env.close()
