"""JAX conditional-flow baselines for the common MetaDrive protocol.

The plain arm uses a conditional flow-matching actor and twin reward critics.
The safe arm adds a learned cost critic and a prediction-correction deployment
step.  The latter is an adaptation of the SafeFlowMatcher design pattern; it
does not claim the upstream planner's certified CBF guarantee in MetaDrive.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import optax

from .jax_runtime import jax, jnp
from .jax_sac import (
    _device_tree,
    _init_mlp,
    _numpy_tree,
    critic_value,
    init_critic,
    tree_l2_norm,
)


@dataclass(frozen=True)
class FlowHyperParams:
    obs_dim: int = 50
    action_dim: int = 2
    hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    flow_lr: float = 3e-4
    critic_lr: float = 3e-4
    cost_critic_lr: float = 3e-4
    batch_size: int = 256
    flow_steps: int = 4
    flow_matching_weight: float = 1.0
    q_weight: float = 0.1
    advantage_temperature: float = 1.0
    max_advantage_weight: float = 20.0
    cost_budget: float = 0.1
    safety_weight: float = 1.0
    correction_steps: int = 2
    correction_step_size: float = 0.05

    def __post_init__(self) -> None:
        if min(self.obs_dim, self.action_dim, self.hidden_dim, self.batch_size) < 1:
            raise ValueError("Flow network dimensions and batch size must be positive")
        if self.flow_steps < 1 or self.correction_steps < 1:
            raise ValueError("Flow and correction step counts must be positive")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("Invalid Flow discount or target-update coefficient")
        if min(self.flow_lr, self.critic_lr, self.cost_critic_lr) <= 0.0:
            raise ValueError("Flow learning rates must be positive")
        if min(self.flow_matching_weight, self.q_weight, self.safety_weight) < 0.0:
            raise ValueError("Flow objective weights must be non-negative")
        if self.advantage_temperature <= 0.0 or self.max_advantage_weight < 1.0:
            raise ValueError("Invalid advantage weighting configuration")
        if self.cost_budget < 0.0 or self.correction_step_size <= 0.0:
            raise ValueError("Invalid safety correction configuration")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def init_flow(key, obs_dim: int, action_dim: int, hidden_dim: int) -> dict[str, Any]:
    return _init_mlp(
        key,
        obs_dim + action_dim + 1,
        action_dim,
        (hidden_dim, hidden_dim),
    )


def flow_velocity(params: Mapping[str, Any], observations, latent_actions, times):
    if times.ndim == 1:
        times = times[:, None]
    inputs = jnp.concatenate((observations, latent_actions, times), axis=-1)
    value = inputs
    for layer in params["layers"][:-1]:
        value = jax.nn.silu(value @ layer["w"] + layer["b"])
    layer = params["layers"][-1]
    return value @ layer["w"] + layer["b"]


def flow_sample(
    params: Mapping[str, Any],
    observations,
    key,
    flow_steps: int,
    deterministic: bool,
):
    shape = (observations.shape[0], 2)
    latent = (
        jnp.zeros(shape, dtype=observations.dtype)
        if deterministic
        else jax.random.normal(key, shape, dtype=observations.dtype)
    )
    dt = jnp.asarray(1.0 / float(flow_steps), dtype=observations.dtype)

    def integrate(index, value):
        times = jnp.full(
            (observations.shape[0], 1),
            jnp.asarray(index, dtype=observations.dtype) * dt,
            dtype=observations.dtype,
        )
        return value + dt * flow_velocity(params, observations, value, times)

    latent = jax.lax.fori_loop(0, flow_steps, integrate, latent)
    return jnp.tanh(latent)


def safety_correct(
    cost_critic,
    observations,
    actions,
    cost_budget: float,
    correction_steps: int,
    correction_step_size: float,
):
    """Monotone learned-risk correction for the deployed action.

    Each candidate step follows the negative action-gradient of the learned
    cost-to-go.  A candidate is accepted only when that same critic predicts a
    non-increasing risk.  This is a practical prediction-correction adapter,
    not a formal CBF certificate.
    """

    def predicted_cost(value):
        return jnp.maximum(critic_value(cost_critic, observations, value), 0.0)

    def correct_once(_, value):
        current = predicted_cost(value)

        def total_cost(candidate):
            return jnp.sum(predicted_cost(candidate))

        gradient = jax.grad(total_cost)(value)
        norm = jnp.linalg.norm(gradient, axis=-1, keepdims=True)
        violation = jax.nn.relu(current - cost_budget)
        candidate = jnp.clip(
            value - correction_step_size * violation * gradient / (norm + 1e-6),
            -1.0,
            1.0,
        )
        accept = predicted_cost(candidate) <= current + 1e-7
        return jnp.where(accept, candidate, value)

    return jax.lax.fori_loop(0, correction_steps, correct_once, actions)


def _flow_actions(
    flow,
    cost_critic,
    observations,
    key,
    *,
    flow_steps: int,
    deterministic: bool,
    safe: bool,
    cost_budget: float,
    correction_steps: int,
    correction_step_size: float,
):
    """Generate a complete Flow action batch in one compiled computation."""
    actions = flow_sample(flow, observations, key, flow_steps, deterministic)
    if safe:
        actions = safety_correct(
            cost_critic,
            observations,
            actions,
            cost_budget,
            correction_steps,
            correction_step_size,
        )
    return actions


_flow_actions_jit = jax.jit(
    _flow_actions,
    static_argnames=("flow_steps", "deterministic", "safe", "correction_steps"),
)


def _soft_update(target, online, tau: float):
    return jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new,
        target,
        online,
    )


def _flow_update(
    flow,
    reward_critic1,
    reward_critic2,
    reward_target1,
    reward_target2,
    cost_critic,
    cost_target,
    flow_optimizer_state,
    reward_critic1_optimizer_state,
    reward_critic2_optimizer_state,
    cost_optimizer_state,
    states,
    actions,
    rewards,
    next_states,
    terminated,
    costs,
    key,
    *,
    gamma: float,
    tau: float,
    flow_steps: int,
    flow_matching_weight: float,
    q_weight: float,
    advantage_temperature: float,
    max_advantage_weight: float,
    safe: bool,
    cost_budget: float,
    safety_weight: float,
    correction_steps: int,
    correction_step_size: float,
    flow_optimizer,
    reward_critic_optimizer,
    cost_optimizer,
):
    key_next, key_reference, key_flow_noise, key_time, key_policy = jax.random.split(key, 5)
    next_actions = flow_sample(flow, next_states, key_next, flow_steps, False)
    if safe:
        next_actions = safety_correct(
            cost_target,
            next_states,
            next_actions,
            cost_budget,
            correction_steps,
            correction_step_size,
        )
    next_reward_q = jnp.minimum(
        critic_value(reward_target1, next_states, next_actions),
        critic_value(reward_target2, next_states, next_actions),
    )
    reward_target = jax.lax.stop_gradient(
        rewards + gamma * (1.0 - terminated) * next_reward_q
    )

    def reward_loss(params):
        prediction = critic_value(params, states, actions)
        return 0.5 * jnp.mean(jnp.square(prediction - reward_target)), prediction

    (reward1_loss, reward_q1), reward1_grads = jax.value_and_grad(
        reward_loss, has_aux=True
    )(reward_critic1)
    (reward2_loss, reward_q2), reward2_grads = jax.value_and_grad(
        reward_loss, has_aux=True
    )(reward_critic2)
    reward1_updates, reward_critic1_optimizer_state = reward_critic_optimizer.update(
        reward1_grads, reward_critic1_optimizer_state, reward_critic1
    )
    reward2_updates, reward_critic2_optimizer_state = reward_critic_optimizer.update(
        reward2_grads, reward_critic2_optimizer_state, reward_critic2
    )
    reward_critic1 = optax.apply_updates(reward_critic1, reward1_updates)
    reward_critic2 = optax.apply_updates(reward_critic2, reward2_updates)

    cost_loss_value = jnp.asarray(0.0, dtype=states.dtype)
    cost_q = jnp.zeros_like(costs)
    cost_grads = jax.tree_util.tree_map(jnp.zeros_like, cost_critic)
    if safe:
        next_cost = jax.lax.stop_gradient(
            costs
            + gamma
            * (1.0 - terminated)
            * jnp.maximum(critic_value(cost_target, next_states, next_actions), 0.0)
        )

        def cost_loss(params):
            prediction = critic_value(params, states, actions)
            return 0.5 * jnp.mean(jnp.square(prediction - next_cost)), prediction

        (cost_loss_value, cost_q), cost_grads = jax.value_and_grad(
            cost_loss, has_aux=True
        )(cost_critic)
        cost_updates, cost_optimizer_state = cost_optimizer.update(
            cost_grads, cost_optimizer_state, cost_critic
        )
        cost_critic = optax.apply_updates(cost_critic, cost_updates)

    flow_noise = jax.random.normal(key_flow_noise, actions.shape, dtype=actions.dtype)
    terminal_latent = jnp.arctanh(jnp.clip(actions, -0.999, 0.999))
    times = jax.random.uniform(key_time, (actions.shape[0], 1), dtype=actions.dtype)
    interpolated = (1.0 - times) * flow_noise + times * terminal_latent
    target_velocity = terminal_latent - flow_noise
    reference_actions = flow_sample(flow, states, key_reference, flow_steps, False)
    data_q = jnp.minimum(
        critic_value(reward_critic1, states, actions),
        critic_value(reward_critic2, states, actions),
    )
    reference_q = jnp.minimum(
        critic_value(reward_critic1, states, reference_actions),
        critic_value(reward_critic2, states, reference_actions),
    )
    advantage = jax.lax.stop_gradient((data_q - reference_q) / advantage_temperature)
    advantage_weight = jnp.exp(jnp.clip(advantage, -5.0, jnp.log(max_advantage_weight)))
    advantage_weight = jax.lax.stop_gradient(
        advantage_weight / (jnp.mean(advantage_weight) + 1e-6)
    )

    def actor_loss(params):
        predicted_velocity = flow_velocity(params, states, interpolated, times)
        flow_matching_loss = jnp.mean(
            advantage_weight * jnp.mean(
                jnp.square(predicted_velocity - target_velocity), axis=-1, keepdims=True
            )
        )
        policy_actions = flow_sample(params, states, key_policy, flow_steps, False)
        policy_reward_q = jnp.minimum(
            critic_value(reward_critic1, states, policy_actions),
            critic_value(reward_critic2, states, policy_actions),
        )
        reward_objective = -jnp.mean(policy_reward_q)
        safety_objective = jnp.asarray(0.0, dtype=states.dtype)
        if safe:
            policy_cost = jnp.maximum(
                critic_value(cost_critic, states, policy_actions), 0.0
            )
            safety_objective = jnp.mean(jax.nn.relu(policy_cost - cost_budget))
        total = (
            flow_matching_weight * flow_matching_loss
            + q_weight * reward_objective
            + safety_weight * safety_objective
        )
        return total, (
            flow_matching_loss,
            reward_objective,
            safety_objective,
            jnp.mean(policy_reward_q),
        )

    (flow_loss, actor_aux), flow_grads = jax.value_and_grad(
        actor_loss, has_aux=True
    )(flow)
    flow_updates, flow_optimizer_state = flow_optimizer.update(
        flow_grads, flow_optimizer_state, flow
    )
    flow = optax.apply_updates(flow, flow_updates)
    flow_matching_loss, reward_objective, safety_objective, policy_reward_q = actor_aux

    reward_target1 = _soft_update(reward_target1, reward_critic1, tau)
    reward_target2 = _soft_update(reward_target2, reward_critic2, tau)
    if safe:
        cost_target = _soft_update(cost_target, cost_critic, tau)
    metrics = {
        "flow_loss": flow_loss,
        "flow_matching_loss": flow_matching_loss,
        "reward_objective": reward_objective,
        "safety_objective": safety_objective,
        "reward_critic_loss": 0.5 * (reward1_loss + reward2_loss),
        "cost_critic_loss": cost_loss_value,
        "reward_q": 0.5 * (jnp.mean(reward_q1) + jnp.mean(reward_q2)),
        "policy_reward_q": policy_reward_q,
        "cost_q": jnp.mean(cost_q),
        "advantage_weight_mean": jnp.mean(advantage_weight),
        "advantage_weight_max": jnp.max(advantage_weight),
        "flow_grad_norm": tree_l2_norm(flow_grads),
        "reward_critic_grad_norm": 0.5
        * (tree_l2_norm(reward1_grads) + tree_l2_norm(reward2_grads)),
        "cost_critic_grad_norm": tree_l2_norm(cost_grads),
    }
    return (
        flow,
        reward_critic1,
        reward_critic2,
        reward_target1,
        reward_target2,
        cost_critic,
        cost_target,
        flow_optimizer_state,
        reward_critic1_optimizer_state,
        reward_critic2_optimizer_state,
        cost_optimizer_state,
        metrics,
    )


_flow_update_jit = jax.jit(
    _flow_update,
    static_argnames=(
        "flow_steps",
        "safe",
        "correction_steps",
        "flow_optimizer",
        "reward_critic_optimizer",
        "cost_optimizer",
    ),
)


class FlowAgent:
    """Checkpointable CFM or Safe-CFM learner."""

    def __init__(
        self,
        hyperparams: FlowHyperParams | None = None,
        seed: int = 0,
        safe: bool = False,
        require_gpu: bool = True,
    ) -> None:
        from .jax_runtime import require_gpu as verify_gpu

        self.device_report = verify_gpu() if require_gpu else {
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "requested_gpu_memory_fraction": None,
        }
        self.hyperparams = hyperparams or FlowHyperParams()
        self.seed = int(seed)
        self.safe = bool(safe)
        self.algorithm = (
            "SafeCFM-PredictionCorrection-JAX" if self.safe else "CFM-Flow-JAX"
        )
        self.risk_semantics = (
            "learned discounted event-cost critic; prediction-correction adapter; no formal CBF certificate"
            if self.safe
            else None
        )
        self.deployment_policy = (
            "conditional_flow_then_learned_cost_prediction_correction"
            if self.safe
            else "conditional_flow_actor"
        )
        self.rng = jax.random.PRNGKey(self.seed)
        keys = jax.random.split(self.rng, 4)
        hp = self.hyperparams
        self.flow = init_flow(keys[0], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.reward_critic1 = init_critic(keys[1], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.reward_critic2 = init_critic(keys[2], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.reward_target1 = self.reward_critic1
        self.reward_target2 = self.reward_critic2
        self.cost_critic = init_critic(keys[3], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.cost_target = self.cost_critic
        self.flow_optimizer = optax.adam(hp.flow_lr)
        self.reward_critic_optimizer = optax.adam(hp.critic_lr)
        self.cost_optimizer = optax.adam(hp.cost_critic_lr)
        self.flow_optimizer_state = self.flow_optimizer.init(self.flow)
        self.reward_critic1_optimizer_state = self.reward_critic_optimizer.init(
            self.reward_critic1
        )
        self.reward_critic2_optimizer_state = self.reward_critic_optimizer.init(
            self.reward_critic2
        )
        self.cost_optimizer_state = self.cost_optimizer.init(self.cost_critic)
        self.update_step = 0

    def _actions(self, observations, key, deterministic: bool):
        hp = self.hyperparams
        return _flow_actions_jit(
            self.flow,
            self.cost_critic,
            observations,
            key,
            flow_steps=hp.flow_steps,
            deterministic=deterministic,
            safe=self.safe,
            cost_budget=hp.cost_budget,
            correction_steps=hp.correction_steps,
            correction_step_size=hp.correction_step_size,
        )

    def act_batch(self, observations: np.ndarray, stochastic: bool = True) -> np.ndarray:
        observations = jax.device_put(np.asarray(observations, dtype=np.float32))
        self.rng, key = jax.random.split(self.rng)
        return np.asarray(self._actions(observations, key, not stochastic), dtype=np.float32)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> np.ndarray:
        observation = np.asarray(observation, dtype=np.float32)
        single = observation.ndim == 1
        if single:
            observation = observation[None, :]
        if deterministic:
            key = jax.random.PRNGKey(0)
        else:
            self.rng, key = jax.random.split(self.rng)
        actions = np.asarray(
            self._actions(jax.device_put(observation), key, deterministic),
            dtype=np.float32,
        )
        return actions[0] if single else actions

    def update(self, batch) -> dict[str, float]:
        self.rng, key = jax.random.split(self.rng)
        hp = self.hyperparams
        values = {
            "states": jax.device_put(np.asarray(batch.states, dtype=np.float32)),
            "actions": jax.device_put(np.asarray(batch.actions, dtype=np.float32)),
            "rewards": jax.device_put(np.asarray(batch.rewards, dtype=np.float32)),
            "next_states": jax.device_put(np.asarray(batch.next_states, dtype=np.float32)),
            "terminated": jax.device_put(np.asarray(batch.terminated, dtype=np.float32)),
            "costs": jax.device_put(np.asarray(batch.costs, dtype=np.float32)),
        }
        (
            self.flow,
            self.reward_critic1,
            self.reward_critic2,
            self.reward_target1,
            self.reward_target2,
            self.cost_critic,
            self.cost_target,
            self.flow_optimizer_state,
            self.reward_critic1_optimizer_state,
            self.reward_critic2_optimizer_state,
            self.cost_optimizer_state,
            metrics,
        ) = _flow_update_jit(
            self.flow,
            self.reward_critic1,
            self.reward_critic2,
            self.reward_target1,
            self.reward_target2,
            self.cost_critic,
            self.cost_target,
            self.flow_optimizer_state,
            self.reward_critic1_optimizer_state,
            self.reward_critic2_optimizer_state,
            self.cost_optimizer_state,
            key=key,
            gamma=hp.gamma,
            tau=hp.tau,
            flow_steps=hp.flow_steps,
            flow_matching_weight=hp.flow_matching_weight,
            q_weight=hp.q_weight,
            advantage_temperature=hp.advantage_temperature,
            max_advantage_weight=hp.max_advantage_weight,
            safe=self.safe,
            cost_budget=hp.cost_budget,
            safety_weight=hp.safety_weight,
            correction_steps=hp.correction_steps,
            correction_step_size=hp.correction_step_size,
            flow_optimizer=self.flow_optimizer,
            reward_critic_optimizer=self.reward_critic_optimizer,
            cost_optimizer=self.cost_optimizer,
            **values,
        )
        self.update_step += 1
        result = {name: float(np.asarray(value)) for name, value in metrics.items()}
        if not np.isfinite(list(result.values())).all():
            raise FloatingPointError(f"Nonfinite Flow update metrics: {result}")
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "safe": self.safe,
            "hyperparams": self.hyperparams.to_dict(),
            "seed": self.seed,
            "update_step": self.update_step,
            "rng": _numpy_tree(self.rng),
            "flow": _numpy_tree(self.flow),
            "reward_critic1": _numpy_tree(self.reward_critic1),
            "reward_critic2": _numpy_tree(self.reward_critic2),
            "reward_target1": _numpy_tree(self.reward_target1),
            "reward_target2": _numpy_tree(self.reward_target2),
            "cost_critic": _numpy_tree(self.cost_critic),
            "cost_target": _numpy_tree(self.cost_target),
            "flow_optimizer_state": _numpy_tree(self.flow_optimizer_state),
            "reward_critic1_optimizer_state": _numpy_tree(
                self.reward_critic1_optimizer_state
            ),
            "reward_critic2_optimizer_state": _numpy_tree(
                self.reward_critic2_optimizer_state
            ),
            "cost_optimizer_state": _numpy_tree(self.cost_optimizer_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != self.algorithm or bool(state.get("safe")) != self.safe:
            raise ValueError("Flow checkpoint algorithm mismatch")
        names = (
            "rng",
            "flow",
            "reward_critic1",
            "reward_critic2",
            "reward_target1",
            "reward_target2",
            "cost_critic",
            "cost_target",
            "flow_optimizer_state",
            "reward_critic1_optimizer_state",
            "reward_critic2_optimizer_state",
            "cost_optimizer_state",
        )
        for name in names:
            if name not in state:
                raise ValueError(f"Flow checkpoint is missing {name}")
            setattr(self, name, _device_tree(state[name]))
        self.update_step = int(state.get("update_step", 0))

    def save(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        payload = {
            "format": "rbflow-jax-checkpoint-v1",
            "algorithm": self.algorithm,
            "state": self.state_dict(),
            "metadata": dict(metadata or {}),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_checkpoint(cls, path: str | Path, require_gpu: bool = True):
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("format") != "rbflow-jax-checkpoint-v1":
            raise ValueError("Unsupported JAX checkpoint format")
        state = payload["state"]
        agent = cls(
            hyperparams=FlowHyperParams(**state["hyperparams"]),
            seed=int(state["seed"]),
            safe=bool(state["safe"]),
            require_gpu=require_gpu,
        )
        agent.load_state_dict(state)
        agent.checkpoint_metadata = dict(payload.get("metadata", {}))
        return agent
