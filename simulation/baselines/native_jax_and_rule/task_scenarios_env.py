"""312-D adapter for the registered task_scenarios_v1 MetaDrive distribution.

The learner receives the same native-lidar + detected-neighbor observation as
the D trainer. Rule baselines receive only the current ego state and objects
reported by MetaDrive's visible-object detector; scenario schedules and hidden
traffic state are never exposed through ``context``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TaskObservationConfig:
    obs_dim: int = 312
    observation_version: str = "task_scenarios_v1-native-lidar-neighbors-time-v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskScenarioGymEnv:
    """Small Gym-style wrapper over the shared 312-D TaskRoadEnv."""

    def __init__(self, scenarios, *, max_steps: int = 1000,
                 observation_time_scale_steps: int = 1000):
        from task_scenarios_v1.environment import TaskEnvConfig, TaskRoadEnv

        self.scenarios = [dict(row) for row in scenarios]
        if not self.scenarios:
            raise ValueError("Task environment needs at least one registered scene")
        self._env = TaskRoadEnv(TaskEnvConfig(
            max_steps=int(max_steps),
            observation_time_scale_steps=int(observation_time_scale_steps),
        ))
        self._cursor = 0
        self._previous_action = np.zeros(2, dtype=np.float32)
        self._previous_net_route = 0.0
        self._closed = False

    @staticmethod
    def _angle_delta(a: float, b: float) -> float:
        return (a - b + math.pi) % (2.0 * math.pi) - math.pi

    def _lane_heading(self, s: float) -> float:
        lane = self._env.base_lane
        lo = max(0.0, float(s) - .25)
        hi = min(float(lane.length), float(s) + .25)
        p0 = np.asarray(lane.position(lo, 0.0), dtype=float)[:2]
        p1 = np.asarray(lane.position(hi, 0.0), dtype=float)[:2]
        d = p1 - p0
        return float(math.atan2(d[1], d[0]))

    def _visible_context(self) -> dict[str, Any]:
        env = self._env
        ego = env.env.agent
        lane = env.base_lane
        s, lateral = lane.local_coordinates(ego.position)
        heading = self._lane_heading(float(s))
        target_lane = env.lanes[int(env.scene["ego_lane"])]
        target_y = float(lane.local_coordinates(target_lane.position(float(s), 0.0))[1])
        lane_width = float(env.scene["lane_width_m"])
        ego_y = float(lateral) - target_y

        tangent = np.asarray([math.cos(heading), math.sin(heading)], dtype=float)
        normal = np.asarray([-math.sin(heading), math.cos(heading)], dtype=float)
        ego_velocity = np.asarray(ego.velocity, dtype=float)[:2]
        ego_speed = float(np.linalg.norm(ego_velocity))
        obstacles = []
        detected = getattr(env.observer, "detected_objects", ()) or ()
        for obj in detected:
            if obj is ego or not all(hasattr(obj, key) for key in
                    ("position", "velocity", "heading_theta", "LENGTH", "WIDTH")):
                continue
            obj_s, obj_lateral = lane.local_coordinates(obj.position)
            relative = np.asarray(obj.position, dtype=float)[:2] - np.asarray(ego.position, dtype=float)[:2]
            if float(np.linalg.norm(relative)) > env.cfg.lidar_distance:
                continue
            velocity = np.asarray(obj.velocity, dtype=float)[:2]
            obstacles.append(dict(
                x=float(obj_s) - float(s),
                y=float(obj_lateral) - target_y,
                vx=float(np.dot(velocity, tangent)),
                vy=float(np.dot(velocity, normal)),
                half_length=float(obj.LENGTH) * .5,
                half_width=float(obj.WIDTH) * .5,
            ))

        route_completion = float(env.last_info.get("route_completion", 0.0))
        context = dict(
            state=[float(s), ego_y, self._angle_delta(float(ego.heading_theta), heading), ego_speed],
            target_speed=12.0,
            target_y=0.0,
            road={"lower_y": -.5 * lane_width - target_y,
                  "upper_y": 1.5 * lane_width - target_y},
            previous_action=self._previous_action.tolist(),
            obstacles=obstacles,
            ego_half_length=float(ego.LENGTH) * .5,
            ego_half_width=float(ego.WIDTH) * .5,
            route_remaining=max(0.0, 1.0 - route_completion),
        )
        return context

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del seed  # Scene identity and traffic are fully determined by the manifest row.
        options = options or {}
        if "scenario_index" in options:
            index = int(options["scenario_index"])
            if not 0 <= index < len(self.scenarios):
                raise IndexError("scenario_index outside this worker's scene partition")
        else:
            index = self._cursor % len(self.scenarios)
        scene = self.scenarios[index]
        self._cursor = index + 1
        obs, native_info = self._env.reset(scene)
        if np.shape(obs) != (312,):
            raise ValueError(f"Task observation must be 312-D, got {np.shape(obs)}")
        self._previous_action = np.zeros(2, dtype=np.float32)
        self._previous_net_route = float(native_info.get("net_route_completion", 0.0))
        self._active_scene = scene
        info = self._base_info(native_info)
        return np.asarray(obs, dtype=np.float32), info

    def _base_info(self, native_info: dict[str, Any]) -> dict[str, Any]:
        scene = self._active_scene
        family = scene["family"]
        role = scene["role"]
        info = dict(native_info)
        info.update(
            scenario_id=scene["scenario_id"],
            parent_scenario_id=scene["parent_scenario_id"],
            scenario_family=family,
            scenario_split=role.lower(),
            scenario_seed=int(scene["scene_seed"]),
            scenario_role=role,
            split=role.lower(),
            context=self._visible_context(),
            cost=float(bool(native_info.get("collision")) or bool(native_info.get("out_of_road"))),
            cost_components={
                "collision": float(bool(native_info.get("collision"))),
                "offroad": float(bool(native_info.get("out_of_road"))),
                "low_ttc": 0.0,
            },
            # The task law defines unsafe as collision OR off-road. TTC is not
            # part of this registered event definition.
            cost_unknown_ttc=True,
            distance_m=float(native_info.get("speed_mps", 0.0)) * self._env.cfg.dt,
            sim_time=float(self._env.t) * self._env.cfg.dt,
            terminal_reason=("collision" if native_info.get("collision") else
                             "offroad" if native_info.get("out_of_road") else
                             "success" if native_info.get("arrive_dest") else
                             "timeout" if native_info.get("timeout") else ""),
            reward_components={
                "progress": float(native_info.get("net_route_completion", 0.0)) - self._previous_net_route,
            },
        )
        self._previous_net_route = float(native_info.get("net_route_completion", self._previous_net_route))
        return info

    def step(self, action):
        obs, reward, terminated, truncated, native_info = self._env.step(action)
        self._previous_action = np.asarray(action, dtype=np.float32).copy()
        info = self._base_info(native_info)
        return np.asarray(obs, dtype=np.float32), float(reward), bool(terminated), bool(truncated), info

    def close(self):
        if not self._closed:
            self._env.close()
            self._closed = True
