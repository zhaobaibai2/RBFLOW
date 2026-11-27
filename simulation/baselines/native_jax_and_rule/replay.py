"""CPU replay buffers shared by the JAX external baselines."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ReplayBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray
    costs: np.ndarray


class ReplayBuffer:
    """A fixed-size, NumPy-only replay buffer.

    Samples remain on CPU until a learner update explicitly transfers the
    minibatch to JAX.  This keeps simulator and replay memory out of GPU
    process state.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int = 50,
        action_dim: int = 2,
        seed: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.states = np.empty((capacity, obs_dim), dtype=np.float32)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.next_states = np.empty((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.empty((capacity,), dtype=np.float32)
        self.costs = np.empty((capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        cost: float = 0.0,
    ) -> None:
        state = np.asarray(state, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        if state.shape != (self.obs_dim,) or next_state.shape != (self.obs_dim,):
            raise ValueError("Replay state shape does not match the registered observation")
        if action.shape != (self.action_dim,):
            raise ValueError("Replay action shape does not match the registered action")
        values = np.asarray([*state, *action, reward, *next_state, terminated, cost], dtype=np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite transition rejected by replay")
        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = float(reward)
        self.next_states[i] = next_state
        self.terminated[i] = float(bool(terminated))
        self.costs[i] = float(cost)
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int) -> ReplayBatch:
        if self.size < batch_size:
            raise ValueError(f"Need {batch_size} transitions, have {self.size}")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return ReplayBatch(
            states=self.states[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices, None].copy(),
            next_states=self.next_states[indices].copy(),
            terminated=self.terminated[indices, None].copy(),
            costs=self.costs[indices, None].copy(),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "position": self.position,
            "size": self.size,
            "states": self.states[: self.size].copy(),
            "actions": self.actions[: self.size].copy(),
            "rewards": self.rewards[: self.size].copy(),
            "next_states": self.next_states[: self.size].copy(),
            "terminated": self.terminated[: self.size].copy(),
            "costs": self.costs[: self.size].copy(),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            int(state["capacity"]) != self.capacity
            or int(state["obs_dim"]) != self.obs_dim
            or int(state["action_dim"]) != self.action_dim
        ):
            raise ValueError("Replay checkpoint shape/configuration mismatch")
        size = int(state["size"])
        if not 0 <= size <= self.capacity:
            raise ValueError("Invalid replay checkpoint size")
        self.states[:size] = np.asarray(state["states"], dtype=np.float32)
        self.actions[:size] = np.asarray(state["actions"], dtype=np.float32)
        self.rewards[:size] = np.asarray(state["rewards"], dtype=np.float32)
        self.next_states[:size] = np.asarray(state["next_states"], dtype=np.float32)
        self.terminated[:size] = np.asarray(state["terminated"], dtype=np.float32)
        self.costs[:size] = np.asarray(state["costs"], dtype=np.float32)
        self.size = size
        self.position = int(state["position"]) % self.capacity
        self.rng.bit_generator.state = state["rng_state"]

    def save(self, path: str | Path) -> None:
        import pickle

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self.state_dict(), handle, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str | Path) -> None:
        import pickle

        with Path(path).open("rb") as handle:
            state = pickle.load(handle)
        self.load_state_dict(state)


@dataclass(frozen=True)
class RiskSequenceBatch:
    states: np.ndarray
    actions: np.ndarray
    costs: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray


class RiskSequenceBuffer:
    """Contiguous per-worker sequences for the DASAC risk critic."""

    def __init__(
        self,
        capacity: int,
        sequence_length: int = 5,
        obs_dim: int = 50,
        action_dim: int = 2,
        workers: int = 1,
        seed: int = 0,
    ) -> None:
        if capacity < 1 or sequence_length < 1 or workers < 1:
            raise ValueError("Invalid risk-sequence buffer configuration")
        self.capacity = int(capacity)
        self.sequence_length = int(sequence_length)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.workers = int(workers)
        self.states = np.empty((capacity, sequence_length, obs_dim), dtype=np.float32)
        self.actions = np.empty((capacity, sequence_length, action_dim), dtype=np.float32)
        self.costs = np.empty((capacity, sequence_length, 1), dtype=np.float32)
        self.next_states = np.empty((capacity, sequence_length, obs_dim), dtype=np.float32)
        self.terminated = np.empty((capacity, sequence_length, 1), dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)
        self._histories: list[list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]]] = [
            [] for _ in range(workers)
        ]

    def add(
        self,
        worker: int,
        state: np.ndarray,
        action: np.ndarray,
        cost: float,
        next_state: np.ndarray,
        terminated: bool,
        episode_end: bool,
    ) -> None:
        worker = int(worker)
        if not 0 <= worker < self.workers:
            raise IndexError("Risk sequence worker index outside configured range")
        self._histories[worker].append(
            (
                np.asarray(state, dtype=np.float32).copy(),
                np.asarray(action, dtype=np.float32).copy(),
                float(cost),
                np.asarray(next_state, dtype=np.float32).copy(),
                bool(terminated),
            )
        )
        if len(self._histories[worker]) >= self.sequence_length:
            sequence = self._histories[worker][-self.sequence_length :]
            i = self.position
            self.states[i] = np.stack([row[0] for row in sequence])
            self.actions[i] = np.stack([row[1] for row in sequence])
            self.costs[i, :, 0] = np.asarray([row[2] for row in sequence], dtype=np.float32)
            self.next_states[i] = np.stack([row[3] for row in sequence])
            self.terminated[i, :, 0] = np.asarray([row[4] for row in sequence], dtype=np.float32)
            self.position = (i + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
        if episode_end:
            self._histories[worker].clear()
        else:
            self._histories[worker] = self._histories[worker][-(self.sequence_length - 1):] if self.sequence_length > 1 else []

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int) -> RiskSequenceBatch:
        if self.size < batch_size:
            raise ValueError(f"Need {batch_size} risk sequences, have {self.size}")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return RiskSequenceBatch(
            states=self.states[indices].copy(),
            actions=self.actions[indices].copy(),
            costs=self.costs[indices].copy(),
            next_states=self.next_states[indices].copy(),
            terminated=self.terminated[indices].copy(),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "sequence_length": self.sequence_length,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "workers": self.workers,
            "position": self.position,
            "size": self.size,
            "states": self.states[: self.size].copy(),
            "actions": self.actions[: self.size].copy(),
            "costs": self.costs[: self.size].copy(),
            "next_states": self.next_states[: self.size].copy(),
            "terminated": self.terminated[: self.size].copy(),
            "histories": self._histories,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected = (self.capacity, self.sequence_length, self.obs_dim,
                    self.action_dim, self.workers)
        actual = tuple(int(state[name]) for name in
                       ("capacity", "sequence_length", "obs_dim", "action_dim", "workers"))
        if actual != expected:
            raise ValueError("Risk replay checkpoint shape/configuration mismatch")
        size = int(state["size"])
        if not 0 <= size <= self.capacity:
            raise ValueError("Invalid risk replay checkpoint size")
        self.states[:size] = np.asarray(state["states"], dtype=np.float32)
        self.actions[:size] = np.asarray(state["actions"], dtype=np.float32)
        self.costs[:size] = np.asarray(state["costs"], dtype=np.float32)
        self.next_states[:size] = np.asarray(state["next_states"], dtype=np.float32)
        self.terminated[:size] = np.asarray(state["terminated"], dtype=np.float32)
        self.position = int(state["position"]) % self.capacity
        self.size = size
        self._histories = state["histories"]
        self.rng.bit_generator.state = state["rng_state"]

    def save(self, path: str | Path) -> None:
        import pickle

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self.state_dict(), handle, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str | Path) -> None:
        import pickle

        with Path(path).open("rb") as handle:
            state = pickle.load(handle)
        self.load_state_dict(state)
