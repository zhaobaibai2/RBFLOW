"""Spawned CPU MetaDrive collectors for the JAX learner.

The module intentionally contains no JAX import.  Workers are created with
the ``spawn`` context so a learner's CUDA/JAX state cannot be inherited by a
MetaDrive process.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback
from typing import Any, Iterable

import numpy as np


def resolve_worker_count(requested: int, scenario_count: int | None = None) -> int:
    if requested < 0:
        raise ValueError("workers must be >= 0")
    if requested == 0:
        requested = max(1, min(16, (os.cpu_count() or 2) - 2))
    if scenario_count is not None:
        requested = min(requested, max(1, int(scenario_count)))
    return int(requested)


def _set_worker_thread_limits() -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def _worker_main(remote, scenarios: list[dict[str, Any]], max_steps: int, render: bool,
                 observation_config_data: dict[str, Any], backend: str = "rbflow",
                 task_environment_data: dict[str, Any] | None = None) -> None:
    """Worker entry point; imports MetaDrive only after setting CPU limits."""

    _set_worker_thread_limits()
    try:
        if "jax" in sys.modules:
            raise RuntimeError("JAX leaked into MetaDrive CPU worker")
        if backend == "task_scenarios_v1":
            if render:
                raise ValueError("task_scenarios_v1 comparison runs are headless")
            from baselines.task_scenarios_env import TaskScenarioGymEnv

            settings = dict(task_environment_data or {})
            env = TaskScenarioGymEnv(
                scenarios,
                max_steps=int(settings.get("max_steps", max_steps)),
                observation_time_scale_steps=int(settings.get("observation_time_scale_steps", 1000)),
            )
        elif backend == "rbflow":
            from baselines.metadrive_env import BaselineEnvSpec, RBFlowMetaDriveGymEnv
            from rbflow.config import Config

            env = RBFlowMetaDriveGymEnv(
                scenarios=scenarios,
                env_spec=BaselineEnvSpec(max_steps=max_steps, render=render),
                config=Config.from_dict(observation_config_data),
            )
        else:
            raise ValueError(f"Unknown collector backend: {backend!r}")
        remote.send(("ready", None))
        while True:
            command, data = remote.recv()
            if command == "reset":
                obs, info = env.reset(options=data or {})
                remote.send(("ok", (obs, info)))
            elif command == "step":
                remote.send(("ok", env.step(np.asarray(data, dtype=np.float32))))
            elif command == "audit":
                jax_modules = sorted(
                    name for name in sys.modules if name == "jax" or name.startswith("jax.")
                )
                remote.send(
                    (
                        "ok",
                        {
                            "pid": os.getpid(),
                            "python": sys.executable,
                            "jax_imported": bool(jax_modules),
                            "jax_modules": jax_modules,
                            "thread_limits": {
                                name: os.environ.get(name)
                                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
                            },
                        },
                    )
                )
            elif command == "close":
                env.close()
                remote.send(("closed", None))
                break
            else:
                raise ValueError(f"Unknown collector command: {command!r}")
    except BaseException as exc:
        try:
            remote.send(("error", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}))
        except Exception:
            pass
        raise
    finally:
        remote.close()


class ParallelMetaDrive:
    """A minimal vector API with explicit termination and reset commands."""

    def __init__(
        self,
        scenarios: Iterable[dict[str, Any]],
        workers: int = 0,
        max_steps: int = 400,
        render: bool = False,
        config=None,
        backend: str = "rbflow",
        task_environment: dict[str, Any] | None = None,
    ) -> None:
        self.scenarios = [dict(row) for row in scenarios]
        if not self.scenarios:
            raise ValueError("At least one registered scenario is required")
        self.requested_workers = int(workers)
        self.num_envs = resolve_worker_count(workers, len(self.scenarios))
        self.max_steps = int(max_steps)
        self.render = bool(render)
        self.backend = str(backend)
        self.task_environment = dict(task_environment or {})
        if config is None:
            from .metadrive_env import observation_config
            config = observation_config()
        self.config = config
        self.context = mp.get_context("spawn")
        self.remotes = []
        self.processes: list[mp.Process] = []
        partitions = [self.scenarios[i :: self.num_envs] for i in range(self.num_envs)]
        for index, rows in enumerate(partitions):
            parent, child = self.context.Pipe()
            process = self.context.Process(
                target=_worker_main,
                args=(child, rows, self.max_steps, self.render, config.to_dict(),
                      self.backend, self.task_environment),
                name=f"metadrive-baseline-worker-{index}",
                daemon=True,
            )
            process.start()
            child.close()
            self.remotes.append(parent)
            self.processes.append(process)
        for remote in self.remotes:
            self._receive(remote, expected="ready")
        self.closed = False
        self.observation_shape = (config.obs_dim,)
        self.action_shape = (2,)

    @staticmethod
    def _receive(remote, expected: str | None = None):
        status, payload = remote.recv()
        if status == "error":
            raise RuntimeError(
                f"MetaDrive worker failed: {payload['type']}: {payload['message']}\n{payload['traceback']}"
            )
        if expected is not None and status != expected:
            raise RuntimeError(f"Unexpected collector response {status!r}; expected {expected!r}")
        return payload

    def reset(self, indices: Iterable[int] | None = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if indices is None:
            indices = range(self.num_envs)
        indices = list(indices)
        for index in indices:
            self.remotes[index].send(("reset", None))
        observations = [None] * self.num_envs
        infos: list[dict[str, Any] | None] = [None] * self.num_envs
        for index in indices:
            observation, info = self._receive(self.remotes[index])
            observations[index] = np.asarray(observation, dtype=np.float32)
            infos[index] = dict(info)
        if indices and any(observations[index] is None for index in indices):
            raise RuntimeError("Collector reset did not return all requested observations")
        if not hasattr(self, "_last_observations"):
            self._last_observations = np.zeros((self.num_envs, *self.observation_shape), dtype=np.float32)
            self._last_infos = [{} for _ in range(self.num_envs)]
        for index in indices:
            self._last_observations[index] = observations[index]
            self._last_infos[index] = infos[index] or {}
        return self._last_observations.copy(), [dict(info) for info in self._last_infos]

    def reset_one(self, index: int) -> tuple[np.ndarray, dict[str, Any]]:
        observations, infos = self.reset([index])
        return observations[index], infos[index]

    def step(
        self, actions: np.ndarray, indices: Iterable[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, 2):
            raise ValueError(f"Expected actions {(self.num_envs, 2)}, got {actions.shape}")
        indices = list(range(self.num_envs) if indices is None else indices)
        if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= self.num_envs for i in indices):
            raise ValueError("Step indices must be a nonempty set of valid workers")
        for index in indices:
            self.remotes[index].send(("step", actions[index]))
        # Finished evaluation workers remain idle; never step a terminated env.
        results = [(self._last_observations[i], 0., False, False, self._last_infos[i]) for i in range(self.num_envs)]
        for index in indices:
            results[index] = self._receive(self.remotes[index])
        observations, rewards, terminated, truncated, infos = zip(*results)
        observations = np.asarray(observations, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        terminated = np.asarray(terminated, dtype=np.bool_)
        truncated = np.asarray(truncated, dtype=np.bool_)
        infos = [dict(info) for info in infos]
        self._last_observations = observations.copy()
        self._last_infos = infos
        return observations, rewards, terminated, truncated, infos

    def resource_snapshot(self) -> dict[str, Any]:
        """Return worker CPU/RSS evidence without importing JAX in workers."""

        try:
            import psutil
        except ImportError:
            return {"live_worker_count": sum(p.is_alive() for p in self.processes)}
        cpu_sum = 0.0
        rss_sum = 0
        live = 0
        pids = []
        if not hasattr(self, "_resource_processes"):
            self._resource_processes = {}
        for process in self.processes:
            if not process.is_alive() or process.pid is None:
                continue
            live += 1
            pids.append(process.pid)
            try:
                if process.pid not in self._resource_processes:
                    self._resource_processes[process.pid] = psutil.Process(process.pid)
                probe = self._resource_processes[process.pid]
                cpu_sum += float(probe.cpu_percent(interval=None))
                rss_sum += int(probe.memory_info().rss)
            except (psutil.Error, OSError):
                continue
        return {
            "worker_cpu_percent_sum": cpu_sum,
            "worker_rss_bytes_sum": rss_sum,
            "live_worker_count": live,
            "worker_pids": pids,
            "worker_count": self.num_envs,
        }

    def worker_audit(self) -> list[dict[str, Any]]:
        """Ask every live collector to report its import/isolation state."""

        if self.closed:
            raise RuntimeError("Cannot audit a closed collector pool")
        for remote in self.remotes:
            remote.send(("audit", None))
        reports = [self._receive(remote) for remote in self.remotes]
        if len(reports) != self.num_envs:
            raise RuntimeError("Worker audit did not return one report per worker")
        if any(report.get("jax_imported") for report in reports):
            raise RuntimeError(f"JAX import detected in MetaDrive worker audit: {reports}")
        return reports

    def close(self) -> None:
        if getattr(self, "closed", True):
            return
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                continue
        for remote in self.remotes:
            try:
                self._receive(remote, expected="closed")
            except (EOFError, OSError, RuntimeError):
                continue
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for remote in self.remotes:
            remote.close()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
