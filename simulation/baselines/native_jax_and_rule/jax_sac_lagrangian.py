"""JAX SAC-Lagrangian for the common MetaDrive reward/cost contract."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import optax

from .jax_runtime import jax, jnp
from .jax_sac import (
    LOG_TWO_PI,
    LOG_STD_MAX,
    LOG_STD_MIN,
    _device_tree,
    _init_linear,
    _init_mlp,
    _numpy_tree,
    actor_sample,
    actor_stats,
    critic_value,
    init_actor,
    init_critic,
    tree_l2_norm,
)


@dataclass(frozen=True)
class SACLagrangianHyperParams:
    obs_dim: int = 50
    action_dim: int = 2
    hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    cost_critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    lambda_lr: float = 3e-4
    batch_size: int = 256
    cost_budget: float = 0.10
    initial_lambda: float = 1.0
    target_entropy: float | None = None

    def __post_init__(self) -> None:
        if min(self.obs_dim, self.action_dim, self.hidden_dim, self.batch_size) < 1:
            raise ValueError("Network dimensions and batch size must be positive")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("Invalid SACLag discount or target-update coefficient")
        if min(self.actor_lr, self.critic_lr, self.cost_critic_lr, self.alpha_lr, self.lambda_lr) <= 0:
            raise ValueError("SACLag learning rates must be positive")
        if self.cost_budget < 0.0 or self.initial_lambda < 0.0:
            raise ValueError("Cost budget and initial multiplier must be non-negative")
        if self.target_entropy is None:
            object.__setattr__(self, "target_entropy", -float(self.action_dim))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def softplus(value):
    return jax.nn.softplus(value)


def dual_step(raw_log_lambda: float, mean_cost: float, budget: float, learning_rate: float) -> tuple[float, float]:
    """One dual-ascent step, exposed for the required synthetic direction test."""

    raw = float(raw_log_lambda)
    residual = float(mean_cost) - float(budget)
    gradient = -float(1.0 / (1.0 + np.exp(-raw))) * residual
    updated_raw = raw - float(learning_rate) * gradient
    return updated_raw, float(np.log1p(np.exp(updated_raw)))


def _initial_raw_lambda(value: float) -> float:
    if value <= 0.0:
        return -20.0
    return float(np.log(np.expm1(value)))


def _sac_lagrangian_update(
    actor,
    reward_critic1,
    reward_critic2,
    reward_target1,
    reward_target2,
    cost_critic1,
    cost_critic2,
    cost_target1,
    cost_target2,
    actor_optimizer_state,
    reward_critic1_optimizer_state,
    reward_critic2_optimizer_state,
    cost_critic1_optimizer_state,
    cost_critic2_optimizer_state,
    alpha_optimizer_state,
    lambda_optimizer_state,
    log_alpha,
    raw_lambda,
    states,
    actions,
    rewards,
    next_states,
    terminated,
    costs,
    key,
    gamma: float,
    tau: float,
    target_entropy: float,
    cost_budget: float,
    actor_optimizer,
    reward_critic_optimizer,
    cost_critic_optimizer,
    alpha_optimizer,
    lambda_optimizer,
):
    key_next, key_actor = jax.random.split(key)
    alpha = jnp.exp(log_alpha)
    multiplier = softplus(raw_lambda)
    next_actions, next_log_prob = actor_sample(actor, next_states, key_next)
    next_reward_q = jnp.minimum(
        critic_value(reward_target1, next_states, next_actions),
        critic_value(reward_target2, next_states, next_actions),
    )
    reward_target = jax.lax.stop_gradient(
        rewards + gamma * (1.0 - terminated) * (next_reward_q - alpha * next_log_prob)
    )
    next_cost_q = jnp.minimum(
        critic_value(cost_target1, next_states, next_actions),
        critic_value(cost_target2, next_states, next_actions),
    )
    cost_target = jax.lax.stop_gradient(costs + gamma * (1.0 - terminated) * next_cost_q)

    def reward_loss(params):
        prediction = critic_value(params, states, actions)
        return 0.5 * jnp.mean(jnp.square(prediction - reward_target)), prediction

    def cost_loss(params):
        prediction = critic_value(params, states, actions)
        return 0.5 * jnp.mean(jnp.square(prediction - cost_target)), prediction

    (reward1_loss, reward_q1), reward1_grads = jax.value_and_grad(reward_loss, has_aux=True)(reward_critic1)
    (reward2_loss, reward_q2), reward2_grads = jax.value_and_grad(reward_loss, has_aux=True)(reward_critic2)
    (cost1_loss, cost_q1), cost1_grads = jax.value_and_grad(cost_loss, has_aux=True)(cost_critic1)
    (cost2_loss, cost_q2), cost2_grads = jax.value_and_grad(cost_loss, has_aux=True)(cost_critic2)
    reward_updates, reward_critic1_optimizer_state = reward_critic_optimizer.update(
        reward1_grads, reward_critic1_optimizer_state, reward_critic1
    )
    reward2_updates, reward_critic2_optimizer_state = reward_critic_optimizer.update(
        reward2_grads, reward_critic2_optimizer_state, reward_critic2
    )
    cost1_updates, cost_critic1_optimizer_state = cost_critic_optimizer.update(
        cost1_grads, cost_critic1_optimizer_state, cost_critic1
    )
    cost2_updates, cost_critic2_optimizer_state = cost_critic_optimizer.update(
        cost2_grads, cost_critic2_optimizer_state, cost_critic2
    )
    reward_critic1 = optax.apply_updates(reward_critic1, reward_updates)
    reward_critic2 = optax.apply_updates(reward_critic2, reward2_updates)
    cost_critic1 = optax.apply_updates(cost_critic1, cost1_updates)
    cost_critic2 = optax.apply_updates(cost_critic2, cost2_updates)

    def actor_loss(policy):
        policy_actions, policy_log_prob = actor_sample(policy, states, key_actor)
        reward_q = jnp.minimum(
            critic_value(reward_critic1, states, policy_actions),
            critic_value(reward_critic2, states, policy_actions),
        )
        cost_q = jnp.minimum(
            critic_value(cost_critic1, states, policy_actions),
            critic_value(cost_critic2, states, policy_actions),
        )
        return jnp.mean(alpha * policy_log_prob - reward_q + multiplier * cost_q)

    actor_loss_value, actor_grads = jax.value_and_grad(actor_loss)(actor)
    actor_updates, actor_optimizer_state = actor_optimizer.update(actor_grads, actor_optimizer_state, actor)
    actor = optax.apply_updates(actor, actor_updates)
    policy_actions, policy_log_prob = actor_sample(actor, states, key_actor)
    policy_reward_q = jnp.minimum(
        critic_value(reward_critic1, states, policy_actions),
        critic_value(reward_critic2, states, policy_actions),
    )
    policy_cost_q = jnp.minimum(
        critic_value(cost_critic1, states, policy_actions),
        critic_value(cost_critic2, states, policy_actions),
    )
    constraint_residual = jnp.mean(policy_cost_q) - cost_budget

    def alpha_loss(raw_log_alpha):
        return -jnp.mean(
            jnp.exp(raw_log_alpha) * jax.lax.stop_gradient(policy_log_prob + target_entropy)
        )

    alpha_loss_value, alpha_grad = jax.value_and_grad(alpha_loss)(log_alpha)
    alpha_updates, alpha_optimizer_state = alpha_optimizer.update(alpha_grad, alpha_optimizer_state, log_alpha)
    log_alpha = jnp.clip(optax.apply_updates(log_alpha, alpha_updates), -20.0, 5.0)

    def lambda_loss(raw):
        return -softplus(raw) * jax.lax.stop_gradient(constraint_residual)

    lambda_loss_value, lambda_grad = jax.value_and_grad(lambda_loss)(raw_lambda)
    lambda_updates, lambda_optimizer_state = lambda_optimizer.update(
        lambda_grad, lambda_optimizer_state, raw_lambda
    )
    raw_lambda = jnp.clip(optax.apply_updates(raw_lambda, lambda_updates), -20.0, 20.0)

    reward_target1 = jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new, reward_target1, reward_critic1
    )
    reward_target2 = jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new, reward_target2, reward_critic2
    )
    cost_target1 = jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new, cost_target1, cost_critic1
    )
    cost_target2 = jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new, cost_target2, cost_critic2
    )
    metrics = {
        "critic_loss": 0.5 * (reward1_loss + reward2_loss),
        "critic1_loss": reward1_loss,
        "critic2_loss": reward2_loss,
        "actor_loss": actor_loss_value,
        "alpha_loss": alpha_loss_value,
        "alpha": jnp.exp(log_alpha),
        "entropy": -jnp.mean(policy_log_prob),
        "q1": jnp.mean(reward_q1),
        "q2": jnp.mean(reward_q2),
        "target_q": jnp.mean(reward_target),
        "policy_q": jnp.mean(policy_reward_q),
        "actor_grad_norm": tree_l2_norm(actor_grads),
        "critic_grad_norm": 0.5 * (tree_l2_norm(reward1_grads) + tree_l2_norm(reward2_grads)),
        "cost_critic_loss": 0.5 * (cost1_loss + cost2_loss),
        "cost_q": jnp.mean(0.5 * (cost_q1 + cost_q2)),
        "cost_target": jnp.mean(cost_target),
        "lagrange_multiplier": softplus(raw_lambda),
        "lagrange_loss": lambda_loss_value,
        "constraint_residual": constraint_residual,
    }
    return (
        actor,
        reward_critic1,
        reward_critic2,
        reward_target1,
        reward_target2,
        cost_critic1,
        cost_critic2,
        cost_target1,
        cost_target2,
        actor_optimizer_state,
        reward_critic1_optimizer_state,
        reward_critic2_optimizer_state,
        cost_critic1_optimizer_state,
        cost_critic2_optimizer_state,
        alpha_optimizer_state,
        lambda_optimizer_state,
        log_alpha,
        raw_lambda,
        metrics,
    )


_sac_lagrangian_update = jax.jit(_sac_lagrangian_update, static_argnums=(29, 30, 31, 32, 33))


class SACLagrangianAgent:
    algorithm = "SAC-Lagrangian-JAX"

    def __init__(
        self,
        hyperparams: SACLagrangianHyperParams | None = None,
        seed: int = 0,
        require_gpu: bool = True,
    ) -> None:
        from .jax_runtime import require_gpu as verify_gpu

        self.device_report = verify_gpu() if require_gpu else {
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "requested_gpu_memory_fraction": None,
        }
        self.hyperparams = hyperparams or SACLagrangianHyperParams()
        self.seed = int(seed)
        self.rng = jax.random.PRNGKey(self.seed)
        keys = jax.random.split(self.rng, 7)
        hp = self.hyperparams
        self.actor = init_actor(keys[0], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.reward_critic1 = init_critic(keys[1], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.reward_critic2 = init_critic(keys[2], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.cost_critic1 = init_critic(keys[3], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.cost_critic2 = init_critic(keys[4], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.reward_target1 = self.reward_critic1
        self.reward_target2 = self.reward_critic2
        self.cost_target1 = self.cost_critic1
        self.cost_target2 = self.cost_critic2
        self.actor_optimizer = optax.adam(hp.actor_lr)
        self.reward_critic_optimizer = optax.adam(hp.critic_lr)
        self.cost_critic_optimizer = optax.adam(hp.cost_critic_lr)
        self.alpha_optimizer = optax.adam(hp.alpha_lr)
        self.lambda_optimizer = optax.adam(hp.lambda_lr)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor)
        self.reward_critic1_optimizer_state = self.reward_critic_optimizer.init(self.reward_critic1)
        self.reward_critic2_optimizer_state = self.reward_critic_optimizer.init(self.reward_critic2)
        self.cost_critic1_optimizer_state = self.cost_critic_optimizer.init(self.cost_critic1)
        self.cost_critic2_optimizer_state = self.cost_critic_optimizer.init(self.cost_critic2)
        self.log_alpha = jnp.asarray(0.0, dtype=jnp.float32)
        self.alpha_optimizer_state = self.alpha_optimizer.init(self.log_alpha)
        self.raw_lambda = jnp.asarray(_initial_raw_lambda(hp.initial_lambda), dtype=jnp.float32)
        self.lambda_optimizer_state = self.lambda_optimizer.init(self.raw_lambda)
        self.update_step = 0

    @property
    def alpha(self) -> float:
        return float(np.asarray(jnp.exp(self.log_alpha)))

    @property
    def lagrange_multiplier(self) -> float:
        return float(np.asarray(softplus(self.raw_lambda)))

    def act_batch(self, observations: np.ndarray, stochastic: bool = True) -> np.ndarray:
        observations = jax.device_put(np.asarray(observations, dtype=np.float32))
        self.rng, key = jax.random.split(self.rng)
        actions, _ = actor_sample(self.actor, observations, key, deterministic=not stochastic)
        return np.asarray(actions, dtype=np.float32)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> np.ndarray:
        observation = np.asarray(observation, dtype=np.float32)
        single = observation.ndim == 1
        if single:
            observation = observation[None, :]
        mu, _ = actor_stats(self.actor, jax.device_put(observation))
        action = np.asarray(jnp.tanh(mu), dtype=np.float32)
        return action[0] if single else action

    def update(self, batch) -> dict[str, float]:
        self.rng, key = jax.random.split(self.rng)
        hp = self.hyperparams
        values = [
            jax.device_put(np.asarray(batch.states, dtype=np.float32)),
            jax.device_put(np.asarray(batch.actions, dtype=np.float32)),
            jax.device_put(np.asarray(batch.rewards, dtype=np.float32)),
            jax.device_put(np.asarray(batch.next_states, dtype=np.float32)),
            jax.device_put(np.asarray(batch.terminated, dtype=np.float32)),
            jax.device_put(np.asarray(batch.costs, dtype=np.float32)),
        ]
        result = _sac_lagrangian_update(
            self.actor,
            self.reward_critic1,
            self.reward_critic2,
            self.reward_target1,
            self.reward_target2,
            self.cost_critic1,
            self.cost_critic2,
            self.cost_target1,
            self.cost_target2,
            self.actor_optimizer_state,
            self.reward_critic1_optimizer_state,
            self.reward_critic2_optimizer_state,
            self.cost_critic1_optimizer_state,
            self.cost_critic2_optimizer_state,
            self.alpha_optimizer_state,
            self.lambda_optimizer_state,
            self.log_alpha,
            self.raw_lambda,
            *values,
            key,
            hp.gamma,
            hp.tau,
            float(hp.target_entropy),
            hp.cost_budget,
            self.actor_optimizer,
            self.reward_critic_optimizer,
            self.cost_critic_optimizer,
            self.alpha_optimizer,
            self.lambda_optimizer,
        )
        (
            self.actor,
            self.reward_critic1,
            self.reward_critic2,
            self.reward_target1,
            self.reward_target2,
            self.cost_critic1,
            self.cost_critic2,
            self.cost_target1,
            self.cost_target2,
            self.actor_optimizer_state,
            self.reward_critic1_optimizer_state,
            self.reward_critic2_optimizer_state,
            self.cost_critic1_optimizer_state,
            self.cost_critic2_optimizer_state,
            self.alpha_optimizer_state,
            self.lambda_optimizer_state,
            self.log_alpha,
            self.raw_lambda,
            metrics,
        ) = result
        self.update_step += 1
        values = {name: float(np.asarray(value)) for name, value in metrics.items()}
        if not np.isfinite(list(values.values())).all() or self.lagrange_multiplier < 0.0:
            raise FloatingPointError(f"Nonfinite or negative SACLag update: {values}")
        return values

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "hyperparams": self.hyperparams.to_dict(),
            "seed": self.seed,
            "update_step": self.update_step,
            "rng": _numpy_tree(self.rng),
            "actor": _numpy_tree(self.actor),
            "reward_critic1": _numpy_tree(self.reward_critic1),
            "reward_critic2": _numpy_tree(self.reward_critic2),
            "reward_target1": _numpy_tree(self.reward_target1),
            "reward_target2": _numpy_tree(self.reward_target2),
            "cost_critic1": _numpy_tree(self.cost_critic1),
            "cost_critic2": _numpy_tree(self.cost_critic2),
            "cost_target1": _numpy_tree(self.cost_target1),
            "cost_target2": _numpy_tree(self.cost_target2),
            "actor_optimizer_state": _numpy_tree(self.actor_optimizer_state),
            "reward_critic1_optimizer_state": _numpy_tree(self.reward_critic1_optimizer_state),
            "reward_critic2_optimizer_state": _numpy_tree(self.reward_critic2_optimizer_state),
            "cost_critic1_optimizer_state": _numpy_tree(self.cost_critic1_optimizer_state),
            "cost_critic2_optimizer_state": _numpy_tree(self.cost_critic2_optimizer_state),
            "log_alpha": _numpy_tree(self.log_alpha),
            "alpha_optimizer_state": _numpy_tree(self.alpha_optimizer_state),
            "raw_lambda": _numpy_tree(self.raw_lambda),
            "lambda_optimizer_state": _numpy_tree(self.lambda_optimizer_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != self.algorithm:
            raise ValueError(f"Checkpoint algorithm mismatch: {state.get('algorithm')!r}")
        names = (
            "actor", "reward_critic1", "reward_critic2", "reward_target1", "reward_target2",
            "cost_critic1", "cost_critic2", "cost_target1", "cost_target2",
            "actor_optimizer_state", "reward_critic1_optimizer_state", "reward_critic2_optimizer_state",
            "cost_critic1_optimizer_state", "cost_critic2_optimizer_state", "log_alpha",
            "alpha_optimizer_state", "raw_lambda", "lambda_optimizer_state", "rng",
        )
        for name in names:
            if name not in state:
                raise ValueError(f"Checkpoint is missing {name}")
        for name in names:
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
        state = payload.get("state", {})
        agent = cls(
            hyperparams=SACLagrangianHyperParams(**state["hyperparams"]),
            seed=int(state["seed"]),
            require_gpu=require_gpu,
        )
        agent.load_state_dict(state)
        agent.checkpoint_metadata = dict(payload.get("metadata", {}))
        return agent
