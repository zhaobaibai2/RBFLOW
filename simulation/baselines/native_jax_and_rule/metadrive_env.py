"""Gymnasium adapter for fair external MetaDrive baselines.

The adapter deliberately reuses RB-Flow's registered MetaDrive observation,
action, reward, event semantics, simulator pin and scenario objects.  Baselines
therefore differ in the learning algorithm, not in the environment contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # fail loudly instead of silently changing API
    raise ImportError(
        "gymnasium is required for the external-baseline adapter; "
        "run baselines/scripts/setup_baseline_envs.sh"
    ) from exc

from rbflow.config import Config
from rbflow.environment import MetaDriveEnvironment
from rbflow.scenarios import apply_registered_geometry, make_registered_scenarios


def observation_config(version: str = "metadrive-lidar-state-v1", *,
                       lidar_num_lasers: int = 240, lidar_num_others: int = 4) -> Config:
    """Build the shared observation contract without changing frozen old checkpoints."""
    if version == "metadrive-lidar-state-v1":
        return Config(observation_version=version,
                      obs_dim=19 + lidar_num_lasers + 4 * lidar_num_others,
                      lidar_num_lasers=lidar_num_lasers,
                      lidar_num_others=lidar_num_others)
    if version == "two-24d-frames-plus-validity-v51":
        return Config()
    raise ValueError(f"Unsupported baseline observation version: {version}")


@dataclass(frozen=True)
class BaselineEnvSpec:
    split: str = "train"
    count_per_family: int = 8
    cohort_seed: int = 1
    max_steps: int = 400
    render: bool = False


class RBFlowMetaDriveGymEnv(gym.Env):
    """Expose the registered MetaDrive protocol through the Gymnasium API.

    Notes
    -----
    * Observation: the same versioned deployment-visible input used by RB-Flow.
    * Action: ``[steering, longitudinal]`` in [-1, 1]^2.
    * Reward: task utility only; explicit collision/off-road/TTC penalties are
      not added to reward.
    * Cost: returned separately in ``info['cost']`` as the union of collision,
      off-road and *observed* low-TTC events.  An unknown TTC label is recorded
      in ``info['cost_unknown_ttc']`` instead of being silently mapped to unsafe.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_spec: Optional[BaselineEnvSpec] = None,
        config: Optional[Config] = None,
        scenarios: Optional[Iterable[dict]] = None,
    ) -> None:
        super().__init__()
        self.env_spec = env_spec or BaselineEnvSpec()
        self.config = config or observation_config()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.config.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )
        if scenarios is None:
            all_rows = make_registered_scenarios(
                count_per_family=self.env_spec.count_per_family,
                seed=self.env_spec.cohort_seed,
            )
            rows = [row for row in all_rows if row["split"] == self.env_spec.split]
        else:
            rows = apply_registered_geometry(scenarios)
        if not rows:
            raise ValueError(f"No scenarios registered for split={self.env_spec.split!r}")
        self._scenarios = rows
        self._episode_index = 0
        self._env = MetaDriveEnvironment(
            self.config,
            max_steps=self.env_spec.max_steps,
            render=self.env_spec.render,
        )
        self._active_scene = None

    @property
    def scenarios(self):
        return tuple(dict(row) for row in self._scenarios)

    @property
    def active_scene(self):
        return None if self._active_scene is None else dict(self._active_scene)

    def _select_scene(self, seed: Optional[int]) -> dict:
        if seed is None:
            index = self._episode_index % len(self._scenarios)
        else:
            # Seed only chooses an already registered scenario.  It does not
            # generate a new map and therefore cannot leak into another split.
            index = int(seed) % len(self._scenarios)
        return dict(self._scenarios[index])

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        if "scenario_index" in options:
            index = int(options["scenario_index"])
            if not 0 <= index < len(self._scenarios):
                raise IndexError("scenario_index outside registered split")
            scene = dict(self._scenarios[index])
        else:
            scene = self._select_scene(seed)
        self._episode_index += 1
        self._active_scene = scene
        obs, context = self._env.reset(scene)
        return np.asarray(obs, dtype=np.float32), {
            "scenario_id": scene["scenario_id"],
            "parent_scenario_id": scene["parent_scenario_id"],
            "scenario_family": scene["kind"],
            "scenario_split": scene["split"],
            "scenario_seed": scene["seed"],
            "context": context,
            "protocol_id": self.config.protocol_id,
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        obs, reward, terminated, truncated, info = self._env.step(action)
        events = dict(info.get("events", {}))
        collision = bool(events.get("collision", False))
        offroad = bool(events.get("offroad", False))
        ttc_raw = events.get("ttc", False)
        ttc = ttc_raw is True
        cost = float(collision or offroad or ttc)
        info = dict(info)
        info.update(
            cost=cost,
            cost_components={
                "collision": float(collision),
                "offroad": float(offroad),
                "low_ttc": float(ttc),
            },
            cost_unknown_ttc=bool(ttc_raw is None),
            scenario_id=self._active_scene["scenario_id"],
            parent_scenario_id=self._active_scene["parent_scenario_id"],
            scenario_family=self._active_scene["kind"],
            scenario_split=self._active_scene["split"],
            scenario_seed=self._active_scene["seed"],
            protocol_id=self.config.protocol_id,
        )
        return np.asarray(obs, dtype=np.float32), float(reward), bool(terminated), bool(truncated), info

    def close(self):
        self._env.close()


def make_baseline_env(
    split: str,
    *,
    count_per_family: int = 8,
    cohort_seed: int = 1,
    max_steps: int = 400,
    render: bool = False,
    config: Optional[Config] = None,
):
    return RBFlowMetaDriveGymEnv(
        config=config,
        env_spec=BaselineEnvSpec(
            split=split,
            count_per_family=count_per_family,
            cohort_seed=cohort_seed,
            max_steps=max_steps,
            render=render,
        )
    )
