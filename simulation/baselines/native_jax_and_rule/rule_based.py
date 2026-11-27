"""Deterministic MetaDrive MPC and discrete-CBF comparison policies.

The paired evaluator supplies the current observation and visible context. The bicycle model
and obstacle prediction are approximations, so these policies make no formal
safety guarantee for MetaDrive. No learned critic, privileged simulator state,
or outcome label is read by the controller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class RuleConfig:
    dt: float = .05
    horizon: int = 8
    wheelbase: float = 2.7
    max_steer_rad: float = .48
    acceleration: float = 3.0
    braking: float = 6.0
    target_speed: float = 18.0
    lane_margin: float = .25
    obstacle_margin: float = 1.0
    default_lane_half_width: float = 1.75
    ego_half_length: float = 2.4
    ego_half_width: float = 1.0
    cbf_gamma: float = .35
    solver_iterations: int = 45

    def __post_init__(self):
        if type(self.horizon) is not int or not 1 <= self.horizon <= 30:
            raise ValueError('horizon must be an integer in [1,30]')
        if type(self.solver_iterations) is not int or self.solver_iterations < 1:
            raise ValueError('solver_iterations must be positive')
        values = [v for v in asdict(self).values() if isinstance(v, float)]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('Rule scales must be finite and positive')
        if not 0 < self.cbf_gamma <= 1 or not 0 < self.max_steer_rad < math.pi / 2:
            raise ValueError('Invalid barrier or steering range')
        if self.default_lane_half_width <= self.ego_half_width + self.lane_margin:
            raise ValueError('Default lane has no usable interior')

    @property
    def identity(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    vx: float
    vy: float
    half_length: float
    half_width: float


@dataclass(frozen=True)
class DrivingState:
    y: float
    heading: float
    speed: float
    target_speed: float
    target_y: float
    lower_y: float
    upper_y: float
    previous_action: tuple[float, float]
    obstacles: tuple[Obstacle, ...]
    ego_half_length: float
    ego_half_width: float


def decode_state(observation, context: Mapping | None, cfg: RuleConfig) -> DrivingState:
    if context is not None:
        state = context.get('state', ())
        if len(state) != 4:
            raise ValueError('Context needs four visible ego state fields')
        y, heading, speed = map(float, (state[1], state[2], state[3]))
        target_speed = float(context.get('target_speed', cfg.target_speed))
        target_y = float(context.get('target_y', 0.0))
        previous = tuple(float(value) for value in context.get('previous_action', (0., 0.)))
        lower, upper = -cfg.default_lane_half_width, cfg.default_lane_half_width
        road = context.get('road')
        if road is not None:
            lower, upper = float(road['lower_y']), float(road['upper_y'])
        obstacles = [Obstacle(*(float(item[key]) for key in
            ('x', 'y', 'vx', 'vy', 'half_length', 'half_width')))
            for item in context.get('obstacles', ())]
    else:
        obs = np.asarray(observation, dtype=np.float64)
        if obs.shape != (50,) or not np.isfinite(obs).all() or obs[49] != 1:
            raise ValueError('Expected finite 50-D current-frame V5.1 observation without context')
        frame = obs[24:48]
        speed, heading, y = float(frame[0] * 30), float(frame[1] * np.pi), float(frame[2] * 7)
        previous = (float(frame[3]), float(frame[4]))
        target_speed, target_y = cfg.target_speed, 0.0
        lower, upper = -cfg.default_lane_half_width, cfg.default_lane_half_width
        obstacles = []
        for index in range(3):
            offset = 6 + 6 * index
            if frame[offset + 4] > .5:
                obstacles.append(Obstacle(float(frame[offset] * 50), float(y + frame[offset + 1] * 10),
                                          float(frame[offset + 2] * 30 + speed * math.cos(heading)),
                                          float(frame[offset + 3] * 10 + speed * math.sin(heading)),
                                          2.5, 1.0))
    ego_length = float(context.get('ego_half_length', cfg.ego_half_length)) if context else cfg.ego_half_length
    ego_width = float(context.get('ego_half_width', cfg.ego_half_width)) if context else cfg.ego_half_width
    scalars = (y, heading, speed, target_speed, target_y, lower, upper,
               *previous, ego_length, ego_width,
               *(value for item in obstacles for value in astuple_obstacle(item)))
    if (len(previous) != 2 or not all(math.isfinite(v) for v in scalars) or
            speed < 0 or target_speed < 0 or lower >= upper or ego_length <= 0 or ego_width <= 0):
        raise ValueError('Invalid visible driving context')
    return DrivingState(y, heading, speed, target_speed, target_y, lower, upper,
                        previous, tuple(obstacles), ego_length, ego_width)


def astuple_obstacle(item: Obstacle) -> tuple[float, ...]:
    return (item.x, item.y, item.vx, item.vy, item.half_length, item.half_width)


def bicycle_step(state: np.ndarray, action: np.ndarray, cfg: RuleConfig) -> np.ndarray:
    x, y, heading, speed = map(float, state)
    steering, longitudinal = np.clip(np.asarray(action, dtype=float), -1, 1)
    acceleration = cfg.acceleration * longitudinal if longitudinal >= 0 else cfg.braking * longitudinal
    next_speed = max(0.0, speed + cfg.dt * acceleration)
    average_speed = .5 * (speed + next_speed)
    yaw_rate = average_speed * math.tan(cfg.max_steer_rad * steering) / cfg.wheelbase
    middle_heading = heading + .5 * cfg.dt * yaw_rate
    return np.asarray([x + cfg.dt * average_speed * math.cos(middle_heading),
                       y + cfg.dt * average_speed * math.sin(middle_heading),
                       heading + cfg.dt * yaw_rate, next_speed])


def nominal_action(state: DrivingState) -> np.ndarray:
    steer = np.clip(-.14 * (state.y - state.target_y) - .9 * state.heading, -1, 1)
    longitudinal = np.clip(.12 * (state.target_speed - state.speed), -1, .6)
    # Perceived same-lane lead vehicles reduce the desired longitudinal action.
    for obstacle in state.obstacles:
        gap = obstacle.x - state.ego_half_length - obstacle.half_length
        if gap > -2 and abs(obstacle.y - state.y) < state.ego_half_width + obstacle.half_width + .6:
            closing = max(0., state.speed - obstacle.vx)
            desired_gap = 5. + 1.2 * state.speed + .5 * closing * closing / 6.
            if gap < desired_gap:
                longitudinal = min(longitudinal, np.clip((gap - desired_gap) / 8., -1, 0))
    return np.asarray([steer, longitudinal], dtype=float)


def _barriers(ego: np.ndarray, state: DrivingState, cfg: RuleConfig, time: float) -> np.ndarray:
    x, y = float(ego[0]), float(ego[1])
    values = [y - state.lower_y - state.ego_half_width - cfg.lane_margin,
              state.upper_y - y - state.ego_half_width - cfg.lane_margin]
    for obstacle in state.obstacles:
        dx = x - (obstacle.x + time * obstacle.vx)
        dy = y - (obstacle.y + time * obstacle.vy)
        rx = state.ego_half_length + obstacle.half_length + cfg.obstacle_margin
        ry = state.ego_half_width + obstacle.half_width + cfg.obstacle_margin
        values.append((dx / rx) ** 2 + (dy / ry) ** 2 - 1.)
    return np.asarray(values)


class MPCBaseline:
    algorithm = 'MPC-rule-v1'
    deployment_policy = 'perception_only_receding_horizon_mpc'
    risk_semantics = 'approximate bicycle and constant-velocity obstacle model; no safety certificate'
    is_rule_based = True

    def __init__(self, config: RuleConfig | None = None, seed: int = 0):
        self.config = config or RuleConfig()
        self.seed = int(seed)
        self.last_status = 'NOT_CALLED'

    def predict(self, observation, deterministic=True, *, context=None):
        state = decode_state(observation, context, self.config)
        cfg = self.config
        nominal = nominal_action(state)
        initial = np.tile(nominal, cfg.horizon)
        ego0 = np.asarray([0., state.y, state.heading, state.speed])
        previous = np.asarray(state.previous_action)

        def objective(flat):
            ego = ego0.copy()
            last = previous
            total = 0.
            for k, action in enumerate(flat.reshape(cfg.horizon, 2), 1):
                ego = bicycle_step(ego, action, cfg)
                barriers = _barriers(ego, state, cfg, k * cfg.dt)
                deficit = np.minimum(barriers, 0.)
                headway_cost = 0.
                for obstacle in state.obstacles:
                    other_y = obstacle.y + k * cfg.dt * obstacle.vy
                    if abs(other_y - ego[1]) < state.ego_half_width + obstacle.half_width + .6:
                        gap = (obstacle.x + k * cfg.dt * obstacle.vx - ego[0]
                               - state.ego_half_length - obstacle.half_length)
                        if gap > -2.:
                            closing = max(0., ego[3] - obstacle.vx)
                            desired = 4. + 1.2 * ego[3] + closing * closing / (2 * cfg.braking)
                            headway_cost += max(desired - gap, 0.) ** 2
                total += (3. * (ego[1] - state.target_y) ** 2 + 2. * ego[2] ** 2
                          + .025 * (ego[3] - state.target_speed) ** 2
                          + .15 * action[0] ** 2 + .08 * action[1] ** 2
                          + .8 * np.sum((action - last) ** 2)
                          + 70. * np.sum(deficit[:2] ** 2)
                          + 25. * np.sum(deficit[2:] ** 2) + 2. * headway_cost)
                last = action
            return float(total)

        result = minimize(objective, initial, method='L-BFGS-B',
                          bounds=[(-1., 1.)] * initial.size,
                          options={'maxiter': cfg.solver_iterations, 'ftol': 1e-5})
        self.last_status = 'OPTIMAL' if result.success else 'ITERATION_LIMIT_OR_FAILURE'
        action = result.x[:2] if np.isfinite(result.x).all() and np.isfinite(result.fun) else nominal
        return np.clip(action, -1, 1).astype(np.float32)


class CBFBaseline:
    algorithm = 'CBF-rule-v1'
    deployment_policy = 'perception_only_discrete_cbf_projection'
    risk_semantics = 'discrete barrier on approximate model; infeasibility recorded; no MetaDrive certificate'
    is_rule_based = True

    def __init__(self, config: RuleConfig | None = None, seed: int = 0):
        self.config = config or RuleConfig()
        self.seed = int(seed)
        self.last_status = 'NOT_CALLED'

    def predict(self, observation, deterministic=True, *, context=None):
        state = decode_state(observation, context, self.config)
        cfg = self.config
        nominal = nominal_action(state)
        ego = np.asarray([0., state.y, state.heading, state.speed])
        current = _barriers(ego, state, cfg, 0.)

        def residual(action):
            next_ego = bicycle_step(ego, action, cfg)
            return _barriers(next_ego, state, cfg, cfg.dt) - (1. - cfg.cbf_gamma) * current

        def distance(action):
            return float(np.sum((action - nominal) ** 2))

        result = minimize(distance, nominal, method='SLSQP', bounds=[(-1., 1.), (-1., 1.)],
                          constraints=[{'type': 'ineq', 'fun': residual}],
                          options={'maxiter': cfg.solver_iterations, 'ftol': 1e-8})
        if np.isfinite(result.x).all() and np.min(residual(result.x)) >= -1e-5:
            self.last_status = 'FEASIBLE'
            return np.clip(result.x, -1, 1).astype(np.float32)
        # An infeasible visible state cannot be certified by this one-step optimization.
        # Select a bounded action with least modeled barrier violation and
        # retain an explicit miss status for downstream reporting.
        candidates = [nominal, np.asarray([0., -1.])]
        candidates += [np.asarray([steer, throttle]) for steer in (-1., -.5, 0., .5, 1.)
                       for throttle in (-1., -.5, 0.)]
        def fallback_key(action):
            violation = np.minimum(residual(action), 0.)
            return (float(np.sum(violation ** 2)), distance(action))
        self.last_status = 'INFEASIBLE_MODEL_FALLBACK'
        return np.clip(min(candidates, key=fallback_key), -1, 1).astype(np.float32)


def make_rule_baseline(name: str, config: RuleConfig | None = None, seed: int = 0):
    if name == 'mpc':
        return MPCBaseline(config, seed)
    if name == 'cbf':
        return CBFBaseline(config, seed)
    raise ValueError(f'Unknown rule baseline: {name}')
