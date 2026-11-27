"""Pure-JAX SAC used by the MetaDrive external baseline.

The implementation keeps all replay arrays on CPU and transfers only a
sampled minibatch to the selected JAX device.  It has no Stable-Baselines3,
PyTorch, TensorFlow, or OmniSafe dependency.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import optax

from .jax_runtime import jax, jnp


LOG_TWO_PI = float(np.log(2.0 * np.pi))
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


@dataclass(frozen=True)
class SACHyperParams:
    obs_dim: int = 50
    action_dim: int = 2
    hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 256
    target_entropy: float | None = None

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.action_dim < 1 or self.hidden_dim < 1:
            raise ValueError("Network dimensions must be positive")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("Invalid SAC discount or target-update coefficient")
        if min(self.actor_lr, self.critic_lr, self.alpha_lr) <= 0.0:
            raise ValueError("SAC learning rates must be positive")
        if self.batch_size < 1:
            raise ValueError("SAC batch size must be positive")
        if self.target_entropy is None:
            object.__setattr__(self, "target_entropy", -float(self.action_dim))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _init_linear(key, input_dim: int, output_dim: int) -> dict[str, Any]:
    limit = np.sqrt(6.0 / float(input_dim + output_dim))
    weight = jax.random.uniform(
        key,
        (input_dim, output_dim),
        minval=-limit,
        maxval=limit,
        dtype=jnp.float32,
    )
    return {"w": weight, "b": jnp.zeros((output_dim,), dtype=jnp.float32)}


def _init_mlp(key, input_dim: int, output_dim: int, hidden: tuple[int, ...]) -> dict[str, Any]:
    widths = (int(input_dim), *[int(value) for value in hidden], int(output_dim))
    keys = jax.random.split(key, len(widths) - 1)
    return {
        "layers": tuple(
            _init_linear(layer_key, left, right)
            for layer_key, left, right in zip(keys, widths[:-1], widths[1:])
        )
    }


def _mlp(params: Mapping[str, Any], inputs):
    value = inputs
    for layer in params["layers"][:-1]:
        value = jax.nn.relu(value @ layer["w"] + layer["b"])
    layer = params["layers"][-1]
    return value @ layer["w"] + layer["b"]


def init_actor(key, obs_dim: int, action_dim: int, hidden_dim: int) -> dict[str, Any]:
    body_key, mu_key, log_std_key = jax.random.split(key, 3)
    return {
        "body": _init_mlp(body_key, obs_dim, hidden_dim, (hidden_dim,)),
        "mu": _init_linear(mu_key, hidden_dim, action_dim),
        "log_std": _init_linear(log_std_key, hidden_dim, action_dim),
    }


def init_critic(key, obs_dim: int, action_dim: int, hidden_dim: int) -> dict[str, Any]:
    return _init_mlp(key, obs_dim + action_dim, 1, (hidden_dim, hidden_dim))


def actor_stats(params: Mapping[str, Any], observations):
    hidden = _mlp(params["body"], observations)
    mu_layer = params["mu"]
    log_std_layer = params["log_std"]
    mu = hidden @ mu_layer["w"] + mu_layer["b"]
    log_std = hidden @ log_std_layer["w"] + log_std_layer["b"]
    return mu, jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)


def actor_sample(params: Mapping[str, Any], observations, key, deterministic: bool = False):
    mu, log_std = actor_stats(params, observations)
    noise = jax.random.normal(key, mu.shape, dtype=mu.dtype)
    pre_tanh = mu if deterministic else mu + jnp.exp(log_std) * noise
    actions = jnp.tanh(pre_tanh)
    normal_log_prob = -0.5 * (
        ((pre_tanh - mu) / jnp.exp(log_std)) ** 2 + 2.0 * log_std + LOG_TWO_PI
    )
    log_prob = jnp.sum(normal_log_prob - jnp.log(1.0 - actions**2 + 1e-6), axis=-1, keepdims=True)
    return actions, log_prob


def actor_deterministic(params: Mapping[str, Any], observations):
    mu, _ = actor_stats(params, observations)
    return jnp.tanh(mu)


def critic_value(params: Mapping[str, Any], observations, actions):
    return _mlp(params, jnp.concatenate((observations, actions), axis=-1))


def tree_l2_norm(tree) -> Any:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves) + 1e-12)


def _sac_update(
    actor,
    critic1,
    critic2,
    target1,
    target2,
    actor_optimizer_state,
    critic1_optimizer_state,
    critic2_optimizer_state,
    alpha_optimizer_state,
    log_alpha,
    states,
    actions,
    rewards,
    next_states,
    terminated,
    key,
    gamma: float,
    tau: float,
    target_entropy: float,
    actor_optimizer,
    critic_optimizer,
    alpha_optimizer,
):
    key_next, key_actor = jax.random.split(key)
    alpha = jnp.exp(log_alpha)

    next_actions, next_log_prob = actor_sample(actor, next_states, key_next)
    target_q = jnp.minimum(
        critic_value(target1, next_states, next_actions),
        critic_value(target2, next_states, next_actions),
    )
    q_target = rewards + gamma * (1.0 - terminated) * (target_q - alpha * next_log_prob)
    q_target = jax.lax.stop_gradient(q_target)

    def critic_loss(params, target):
        prediction = critic_value(params, states, actions)
        return 0.5 * jnp.mean(jnp.square(prediction - q_target)), prediction

    (critic1_loss, q1), critic1_grads = jax.value_and_grad(critic_loss, has_aux=True)(critic1, target1)
    (critic2_loss, q2), critic2_grads = jax.value_and_grad(critic_loss, has_aux=True)(critic2, target2)
    critic1_updates, critic1_optimizer_state = critic_optimizer.update(critic1_grads, critic1_optimizer_state, critic1)
    critic2_updates, critic2_optimizer_state = critic_optimizer.update(critic2_grads, critic2_optimizer_state, critic2)
    critic1 = optax.apply_updates(critic1, critic1_updates)
    critic2 = optax.apply_updates(critic2, critic2_updates)

    policy_actions, policy_log_prob = actor_sample(actor, states, key_actor)

    def policy_loss(policy):
        sampled_actions, sampled_log_prob = actor_sample(policy, states, key_actor)
        q1_policy = critic_value(critic1, states, sampled_actions)
        q2_policy = critic_value(critic2, states, sampled_actions)
        return jnp.mean(alpha * sampled_log_prob - jnp.minimum(q1_policy, q2_policy))

    actor_loss, actor_grads = jax.value_and_grad(policy_loss)(actor)
    actor_updates, actor_optimizer_state = actor_optimizer.update(actor_grads, actor_optimizer_state, actor)
    actor = optax.apply_updates(actor, actor_updates)

    def alpha_loss(raw_log_alpha):
        return -jnp.mean(
            jnp.exp(raw_log_alpha) * jax.lax.stop_gradient(policy_log_prob + target_entropy)
        )

    alpha_loss_value, alpha_grad = jax.value_and_grad(alpha_loss)(log_alpha)
    alpha_updates, alpha_optimizer_state = alpha_optimizer.update(
        alpha_grad, alpha_optimizer_state, log_alpha
    )
    log_alpha = optax.apply_updates(log_alpha, alpha_updates)
    log_alpha = jnp.clip(log_alpha, -20.0, 5.0)

    target1 = jax.tree_util.tree_map(lambda old, new: (1.0 - tau) * old + tau * new, target1, critic1)
    target2 = jax.tree_util.tree_map(lambda old, new: (1.0 - tau) * old + tau * new, target2, critic2)
    metrics = {
        "critic_loss": 0.5 * (critic1_loss + critic2_loss),
        "critic1_loss": critic1_loss,
        "critic2_loss": critic2_loss,
        "actor_loss": actor_loss,
        "alpha_loss": alpha_loss_value,
        "alpha": jnp.exp(log_alpha),
        "entropy": -jnp.mean(policy_log_prob),
        "q1": jnp.mean(q1),
        "q2": jnp.mean(q2),
        "target_q": jnp.mean(q_target),
        "policy_q": jnp.mean(jnp.minimum(
            critic_value(critic1, states, policy_actions),
            critic_value(critic2, states, policy_actions),
        )),
        "actor_grad_norm": tree_l2_norm(actor_grads),
        "critic_grad_norm": 0.5 * (tree_l2_norm(critic1_grads) + tree_l2_norm(critic2_grads)),
    }
    return (
        actor,
        critic1,
        critic2,
        target1,
        target2,
        actor_optimizer_state,
        critic1_optimizer_state,
        critic2_optimizer_state,
        alpha_optimizer_state,
        log_alpha,
        metrics,
    )


_sac_update = jax.jit(_sac_update, static_argnums=(19, 20, 21))


def _numpy_tree(tree):
    return jax.tree_util.tree_map(
        lambda leaf: np.asarray(leaf) if hasattr(leaf, "shape") else leaf,
        tree,
    )


def _device_tree(tree):
    return jax.tree_util.tree_map(
        lambda leaf: jax.device_put(leaf) if isinstance(leaf, (np.ndarray, np.generic)) else leaf,
        tree,
    )


class SACAgent:
    """SAC learner with a stable, pickleable JAX checkpoint."""

    algorithm = "SAC-JAX"

    def __init__(self, hyperparams: SACHyperParams | None = None, seed: int = 0, require_gpu: bool = True):
        from .jax_runtime import require_gpu as verify_gpu

        self.device_report = verify_gpu() if require_gpu else {
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "requested_gpu_memory_fraction": None,
        }
        self.hyperparams = hyperparams or SACHyperParams()
        self.seed = int(seed)
        self.rng = jax.random.PRNGKey(self.seed)
        key_actor, key_critic1, key_critic2 = jax.random.split(self.rng, 3)
        hp = self.hyperparams
        self.actor = init_actor(key_actor, hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.critic1 = init_critic(key_critic1, hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.critic2 = init_critic(key_critic2, hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.target1 = self.critic1
        self.target2 = self.critic2
        self.actor_optimizer = optax.adam(hp.actor_lr)
        self.critic_optimizer = optax.adam(hp.critic_lr)
        self.alpha_optimizer = optax.adam(hp.alpha_lr)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor)
        self.critic1_optimizer_state = self.critic_optimizer.init(self.critic1)
        self.critic2_optimizer_state = self.critic_optimizer.init(self.critic2)
        self.log_alpha = jnp.asarray(0.0, dtype=jnp.float32)
        self.alpha_optimizer_state = self.alpha_optimizer.init(self.log_alpha)
        self.update_step = 0

    @property
    def alpha(self) -> float:
        return float(np.asarray(jnp.exp(self.log_alpha)))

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
        action = actor_deterministic(self.actor, jax.device_put(observation))
        action = np.asarray(action, dtype=np.float32)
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
        ]
        (
            self.actor,
            self.critic1,
            self.critic2,
            self.target1,
            self.target2,
            self.actor_optimizer_state,
            self.critic1_optimizer_state,
            self.critic2_optimizer_state,
            self.alpha_optimizer_state,
            self.log_alpha,
            metrics,
        ) = _sac_update(
            self.actor,
            self.critic1,
            self.critic2,
            self.target1,
            self.target2,
            self.actor_optimizer_state,
            self.critic1_optimizer_state,
            self.critic2_optimizer_state,
            self.alpha_optimizer_state,
            self.log_alpha,
            *values,
            key,
            hp.gamma,
            hp.tau,
            float(hp.target_entropy),
            self.actor_optimizer,
            self.critic_optimizer,
            self.alpha_optimizer,
        )
        self.update_step += 1
        result = {name: float(np.asarray(value)) for name, value in metrics.items()}
        if not np.isfinite(list(result.values())).all():
            raise FloatingPointError(f"Nonfinite SAC update metrics: {result}")
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "hyperparams": self.hyperparams.to_dict(),
            "seed": self.seed,
            "update_step": self.update_step,
            "rng": _numpy_tree(self.rng),
            "actor": _numpy_tree(self.actor),
            "critic1": _numpy_tree(self.critic1),
            "critic2": _numpy_tree(self.critic2),
            "target1": _numpy_tree(self.target1),
            "target2": _numpy_tree(self.target2),
            "actor_optimizer_state": _numpy_tree(self.actor_optimizer_state),
            "critic1_optimizer_state": _numpy_tree(self.critic1_optimizer_state),
            "critic2_optimizer_state": _numpy_tree(self.critic2_optimizer_state),
            "log_alpha": _numpy_tree(self.log_alpha),
            "alpha_optimizer_state": _numpy_tree(self.alpha_optimizer_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != self.algorithm:
            raise ValueError(f"Checkpoint algorithm mismatch: {state.get('algorithm')!r}")
        for name in (
            "actor",
            "critic1",
            "critic2",
            "target1",
            "target2",
            "actor_optimizer_state",
            "critic1_optimizer_state",
            "critic2_optimizer_state",
            "log_alpha",
            "alpha_optimizer_state",
            "rng",
        ):
            if name not in state:
                raise ValueError(f"Checkpoint is missing {name}")
        self.actor = _device_tree(state["actor"])
        self.critic1 = _device_tree(state["critic1"])
        self.critic2 = _device_tree(state["critic2"])
        self.target1 = _device_tree(state["target1"])
        self.target2 = _device_tree(state["target2"])
        self.actor_optimizer_state = _device_tree(state["actor_optimizer_state"])
        self.critic1_optimizer_state = _device_tree(state["critic1_optimizer_state"])
        self.critic2_optimizer_state = _device_tree(state["critic2_optimizer_state"])
        self.log_alpha = _device_tree(state["log_alpha"])
        self.alpha_optimizer_state = _device_tree(state["alpha_optimizer_state"])
        self.rng = _device_tree(state["rng"])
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
        hyperparams = SACHyperParams(**state["hyperparams"])
        agent = cls(hyperparams=hyperparams, seed=int(state["seed"]), require_gpu=require_gpu)
        agent.load_state_dict(state)
        agent.checkpoint_metadata = dict(payload.get("metadata", {}))
        return agent


def checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    return {
        "format": payload.get("format"),
        "algorithm": payload.get("algorithm"),
        "metadata": payload.get("metadata", {}),
        "hyperparams": payload.get("state", {}).get("hyperparams", {}),
    }
