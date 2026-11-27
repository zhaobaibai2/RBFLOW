"""Corrected DASAC-fixed-epsilon MetaDrive port with bounded event-risk semantics.

This module keeps the original port structure (primary SAC actor/critics,
sequence risk critic, safe actor, and delayed dual multiplier) while fixing the
MetaDrive-specific semantic bugs found in the first formal campaign:

1. Q-risk is a bounded event-risk surrogate in [0, 1], so epsilon=0.10 has the
   same units as the constraint signal.
2. The safe actor minimizes risk (the legacy port used the opposite sign for a
   positive-is-bad MetaDrive cost signal).
3. The primary actor risk penalty is evaluated on real temporal sequences from
   the risk replay instead of repeated copies of one state.
4. Training rollout and deterministic evaluation both deploy the primary actor.
5. The dual starts at 1.0 with a 3e-4 learning rate instead of immediately
   saturating at the old high-gain setting.

The risk target is a bounded hazard recursion
    y = c_t + (1-c_t) * gamma_r * (1-done_t) * R_target(s_{t+1}, a_safe)
and is trained with Bernoulli cross-entropy on a sigmoid risk head.  We call it
an event-risk surrogate, not a calibrated probability; calibration is an
empirical property and must be measured separately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import optax

from ..jax_runtime import jax, jnp
from ..jax_sac import (
    _device_tree,
    _init_linear,
    _numpy_tree,
    actor_deterministic,
    actor_sample,
    critic_value,
    init_actor,
    init_critic,
    tree_l2_norm,
)


RISK_DROPOUT = 0.20
RISK_SEMANTICS = "bounded_event_risk_v3"
DEPLOYMENT_POLICY = "primary_actor"
CHECKPOINT_FORMAT = "rbflow-jax-checkpoint-v2"


@dataclass(frozen=True)
class DASACHyperParams:
    obs_dim: int = 50
    action_dim: int = 2
    hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    risk_critic_lr: float = 3e-4
    safe_actor_lr: float = 3e-4
    alpha_lr: float = 3e-4
    lambda_lr: float = 3e-4
    batch_size: int = 256
    risk_sequence_length: int = 5
    risk_channels: tuple[int, int] = (32, 16)
    risk_kernel_size: int = 2
    safe_alpha: float = 1.0
    initial_lambda: float = 1.0
    epsilon: float = 0.10
    dual_update_interval: int = 12
    risk_gamma: float = 1.0
    risk_target_tau: float = 0.005
    target_entropy: float | None = None

    def __post_init__(self) -> None:
        if min(self.obs_dim, self.action_dim, self.hidden_dim, self.batch_size) < 1:
            raise ValueError("DASAC dimensions and batch size must be positive")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("Invalid DASAC reward discount or target-update coefficient")
        if not 0.0 < self.risk_gamma <= 1.0 or not 0.0 < self.risk_target_tau <= 1.0:
            raise ValueError("Invalid bounded-risk discount or target-update coefficient")
        if min(
            self.actor_lr,
            self.critic_lr,
            self.risk_critic_lr,
            self.safe_actor_lr,
            self.alpha_lr,
            self.lambda_lr,
        ) <= 0.0:
            raise ValueError("DASAC learning rates must be positive")
        if self.risk_sequence_length < 1 or self.risk_kernel_size < 1:
            raise ValueError("Risk sequence and kernel sizes must be positive")
        if len(self.risk_channels) != 2 or min(self.risk_channels) < 1:
            raise ValueError("The source TCN has two positive channel widths")
        if self.safe_alpha <= 0.0 or self.initial_lambda < 0.0:
            raise ValueError("Invalid safe entropy or multiplier initialization")
        if abs(float(self.epsilon) - 0.10) > 1e-12:
            raise ValueError("This formal DASAC arm locks fixed epsilon to 0.10")
        if self.dual_update_interval < 1:
            raise ValueError("Dual update interval must be positive")
        if self.target_entropy is None:
            object.__setattr__(self, "target_entropy", -float(self.action_dim))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _init_weight_norm_conv(key, input_channels: int, output_channels: int, kernel_size: int):
    v = jax.random.normal(
        key, (kernel_size, input_channels, output_channels), dtype=jnp.float32
    ) * 0.01
    g = jnp.sqrt(jnp.sum(jnp.square(v), axis=(0, 1)) + 1e-8)
    return {"v": v, "g": g, "b": jnp.zeros((output_channels,), dtype=jnp.float32)}


def _weight_norm(params):
    scale = params["g"] / jnp.sqrt(
        jnp.sum(jnp.square(params["v"]), axis=(0, 1)) + 1e-8
    )
    return params["v"] * scale[None, None, :]


def _init_risk_tcn(
    key, input_channels: int, channels: tuple[int, int], kernel_size: int
):
    key1, key2, skip_key = jax.random.split(key, 3)
    c1, c2 = channels
    return {
        "block1": {
            "conv1": _init_weight_norm_conv(key1, input_channels, c1, kernel_size),
            "conv2": _init_weight_norm_conv(key2, c1, c1, kernel_size),
            "skip": _init_linear(skip_key, input_channels, c1),
        },
        "block2": {
            "conv1": _init_weight_norm_conv(key1, c1, c2, kernel_size),
            "conv2": _init_weight_norm_conv(key2, c2, c2, kernel_size),
            "skip": _init_linear(key1, c1, c2),
        },
        "head": _init_linear(key2, c2, 1),
    }


def _causal_conv(inputs, params, dilation: int):
    kernel = _weight_norm(params)
    length = inputs.shape[1]
    padding = dilation * (kernel.shape[0] - 1)
    padded = jnp.pad(inputs, ((0, 0), (padding, 0), (0, 0)))
    windows = jnp.stack(
        [
            padded[:, offset * dilation : offset * dilation + length, :]
            for offset in range(kernel.shape[0])
        ],
        axis=2,
    )
    return jnp.einsum("blki,kio->blo", windows, kernel) + params["b"]


def _dropout(value, key, training: bool):
    keep = jax.random.bernoulli(key, 1.0 - RISK_DROPOUT, value.shape)
    dropped = value * keep.astype(value.dtype) / (1.0 - RISK_DROPOUT)
    return jnp.where(training, dropped, value)


def _risk_block(inputs, params, dilation: int, key, training: bool):
    key1, key2 = jax.random.split(key)
    value = jax.nn.relu(_causal_conv(inputs, params["conv1"], dilation))
    value = _dropout(value, key1, training)
    value = jax.nn.relu(_causal_conv(value, params["conv2"], dilation))
    value = _dropout(value, key2, training)
    if inputs.shape[-1] == value.shape[-1]:
        residual = inputs
    else:
        residual = inputs @ params["skip"]["w"] + params["skip"]["b"]
    return jax.nn.relu(value + residual)


def risk_tcn_logit(params, states, actions, key=None, training: bool = False):
    if key is None:
        key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    inputs = jnp.concatenate((states, actions), axis=-1)
    value = _risk_block(inputs, params["block1"], 1, key1, training)
    value = _risk_block(value, params["block2"], 2, key2, training)
    last = value[:, -1, :]
    head = params["head"]
    return last @ head["w"] + head["b"]


def risk_tcn_probability(params, states, actions, key=None, training: bool = False):
    return jax.nn.sigmoid(risk_tcn_logit(params, states, actions, key, training))


# Compatibility alias for diagnostics that imported the old helper. The
# public risk value is bounded and positive means more dangerous.
def risk_tcn_value(params, states, actions, key=None, training: bool = False):
    return risk_tcn_probability(params, states, actions, key, training)


def _initial_raw_lambda(value: float) -> float:
    if value <= 0.0:
        return -20.0
    return float(np.log(np.expm1(value)))


def _bernoulli_cross_entropy_with_logits(logits, targets):
    return jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(
        jnp.exp(-jnp.abs(logits))
    )


def _history_actions(actions, last_action, *, next_step=False):
    """Keep observed history fixed; only the current/future action is a decision."""
    history = actions[:, 1:, :] if next_step else actions[:, :-1, :]
    return jnp.concatenate((history, last_action[:, None, :]), axis=1)


def _event_target(cost, done, next_risk, gamma):
    return cost + (1.0 - cost) * gamma * (1.0 - done) * next_risk


def _risk_update(
    risk_critic,
    risk_target,
    safe_actor,
    risk_optimizer_state,
    safe_actor_optimizer_state,
    states_seq,
    actions_seq,
    costs_seq,
    next_states_seq,
    terminated_seq,
    key,
    risk_gamma: float,
    risk_target_tau: float,
    safe_alpha: float,
    risk_optimizer,
    safe_actor_optimizer,
):
    key_target, key_risk, key_safe, key_safe_metric = jax.random.split(key, 4)
    batch_size, sequence_length, obs_dim = states_seq.shape
    action_dim = actions_seq.shape[-1]

    # The risk critic represents bounded event risk under safe-policy
    # continuation.  Current actions remain the replay actions; only the
    # bootstrap continuation uses the safe actor.
    next_action, _ = actor_sample(safe_actor, next_states_seq[:, -1, :], key_target)
    next_actions = _history_actions(actions_seq, next_action, next_step=True)
    next_risk = risk_tcn_probability(
        risk_target, next_states_seq, next_actions, key_target, False
    )
    last_cost = jnp.clip(costs_seq[:, -1, :], 0.0, 1.0)
    last_done = jnp.clip(terminated_seq[:, -1, :], 0.0, 1.0)
    target = _event_target(last_cost, last_done, next_risk, risk_gamma)
    target = jax.lax.stop_gradient(jnp.clip(target, 0.0, 1.0))

    def risk_loss(params):
        logits = risk_tcn_logit(params, states_seq, actions_seq, key_risk, True)
        prediction = jax.nn.sigmoid(logits)
        loss = jnp.mean(_bernoulli_cross_entropy_with_logits(logits, target))
        return loss, prediction

    (risk_loss_value, risk_prediction), risk_grads = jax.value_and_grad(
        risk_loss, has_aux=True
    )(risk_critic)
    risk_updates, risk_optimizer_state = risk_optimizer.update(
        risk_grads, risk_optimizer_state, risk_critic
    )
    risk_critic = optax.apply_updates(risk_critic, risk_updates)

    last_states = states_seq[:, -1, :]

    def safe_loss(params):
        sampled, sampled_log_probs = actor_sample(params, last_states, key_safe)
        sampled_actions = _history_actions(actions_seq, sampled)
        predicted_risk = risk_tcn_probability(
            risk_critic, states_seq, sampled_actions, key_safe, False
        )
        # MetaDrive risk is positive-is-bad, therefore risk must be ADDED to a
        # minimization objective.  The legacy port subtracted it.
        loss = jnp.mean(safe_alpha * sampled_log_probs) + jnp.mean(
            predicted_risk
        )
        return loss, predicted_risk

    (safe_actor_loss_value, safe_policy_risk), safe_actor_grads = jax.value_and_grad(
        safe_loss, has_aux=True
    )(safe_actor)
    safe_updates, safe_actor_optimizer_state = safe_actor_optimizer.update(
        safe_actor_grads, safe_actor_optimizer_state, safe_actor
    )
    safe_actor = optax.apply_updates(safe_actor, safe_updates)

    safe_action, safe_log_probs = actor_sample(
        safe_actor, last_states, key_safe_metric
    )
    safe_actions = _history_actions(actions_seq, safe_action)
    safe_policy_risk_after = risk_tcn_probability(
        risk_critic, states_seq, safe_actions, key_safe_metric, False
    )

    risk_target = jax.tree_util.tree_map(
        lambda old, new: (1.0 - risk_target_tau) * old + risk_target_tau * new,
        risk_target,
        risk_critic,
    )
    metrics = {
        "risk_critic_loss": risk_loss_value,
        "risk_prediction_mean": jnp.mean(risk_prediction),
        "risk_prediction_min": jnp.min(risk_prediction),
        "risk_prediction_max": jnp.max(risk_prediction),
        "risk_target_mean": jnp.mean(target),
        "risk_target_min": jnp.min(target),
        "risk_target_max": jnp.max(target),
        "risk_batch_cost_rate": jnp.mean(last_cost),
        "safe_actor_loss": safe_actor_loss_value,
        "safe_policy_risk_mean": jnp.mean(safe_policy_risk_after),
        "safe_entropy": -jnp.mean(safe_log_probs),
        "risk_critic_grad_norm": tree_l2_norm(risk_grads),
        "safe_actor_grad_norm": tree_l2_norm(safe_actor_grads),
    }
    return (
        risk_critic,
        risk_target,
        safe_actor,
        risk_optimizer_state,
        safe_actor_optimizer_state,
        metrics,
    )


_risk_update = jax.jit(_risk_update, static_argnums=(14, 15))


def _dasac_primary_update(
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
    risk_critic,
    raw_lambda,
    states,
    actions,
    rewards,
    next_states,
    terminated,
    risk_states_seq,
    risk_actions_seq,
    key,
    gamma: float,
    tau: float,
    target_entropy: float,
    epsilon: float,
    actor_optimizer,
    critic_optimizer,
    alpha_optimizer,
):
    key_next, key_actor, key_risk, key_post = jax.random.split(key, 4)
    alpha = jnp.exp(log_alpha)
    multiplier = jax.nn.softplus(raw_lambda)

    next_actions, next_log_prob = actor_sample(actor, next_states, key_next)
    target_q = jnp.minimum(
        critic_value(target1, next_states, next_actions),
        critic_value(target2, next_states, next_actions),
    )
    q_target = jax.lax.stop_gradient(
        rewards + gamma * (1.0 - terminated) * (target_q - alpha * next_log_prob)
    )

    def critic_loss(params):
        prediction = critic_value(params, states, actions)
        return 0.5 * jnp.mean(jnp.square(prediction - q_target)), prediction

    (critic1_loss, q1), critic1_grads = jax.value_and_grad(
        critic_loss, has_aux=True
    )(critic1)
    (critic2_loss, q2), critic2_grads = jax.value_and_grad(
        critic_loss, has_aux=True
    )(critic2)
    updates1, critic1_optimizer_state = critic_optimizer.update(
        critic1_grads, critic1_optimizer_state, critic1
    )
    updates2, critic2_optimizer_state = critic_optimizer.update(
        critic2_grads, critic2_optimizer_state, critic2
    )
    critic1 = optax.apply_updates(critic1, updates1)
    critic2 = optax.apply_updates(critic2, updates2)

    risk_batch_size, sequence_length, obs_dim = risk_states_seq.shape
    risk_last_states = risk_states_seq[:, -1, :]

    def actor_loss(params):
        policy_actions, policy_logs = actor_sample(params, states, key_actor)
        q_value = jnp.minimum(
            critic_value(critic1, states, policy_actions),
            critic_value(critic2, states, policy_actions),
        )
        risk_action, _ = actor_sample(params, risk_last_states, key_risk)
        risk_actions = _history_actions(risk_actions_seq, risk_action)
        risk_value = risk_tcn_probability(
            risk_critic, risk_states_seq, risk_actions, key_risk, False
        )
        sac_objective = jnp.mean(alpha * policy_logs - q_value)
        constraint_penalty = multiplier * jnp.mean(risk_value)
        return sac_objective + constraint_penalty, (q_value, risk_value)

    (actor_loss_value, (policy_reward_q, actor_risk)), actor_grads = jax.value_and_grad(
        actor_loss, has_aux=True
    )(actor)
    actor_updates, actor_optimizer_state = actor_optimizer.update(
        actor_grads, actor_optimizer_state, actor
    )
    actor = optax.apply_updates(actor, actor_updates)

    # Recompute the deployed primary policy risk after the actor update on REAL
    # temporal histories.  This same signal drives the dual update.
    policy_actions, policy_log_prob = actor_sample(actor, states, key_post)
    policy_reward_q_after = jnp.minimum(
        critic_value(critic1, states, policy_actions),
        critic_value(critic2, states, policy_actions),
    )
    risk_action_after, _ = actor_sample(actor, risk_last_states, key_post)
    risk_actions_after = _history_actions(risk_actions_seq, risk_action_after)
    policy_risk = risk_tcn_probability(
        risk_critic, risk_states_seq, risk_actions_after, key_post, False
    )
    residual = jnp.mean(policy_risk) - epsilon

    def alpha_loss(raw):
        return -jnp.mean(
            jnp.exp(raw)
            * jax.lax.stop_gradient(policy_log_prob + target_entropy)
        )

    alpha_loss_value, alpha_grad = jax.value_and_grad(alpha_loss)(log_alpha)
    alpha_updates, alpha_optimizer_state = alpha_optimizer.update(
        alpha_grad, alpha_optimizer_state, log_alpha
    )
    log_alpha = jnp.clip(
        optax.apply_updates(log_alpha, alpha_updates), -20.0, 5.0
    )
    target1 = jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new, target1, critic1
    )
    target2 = jax.tree_util.tree_map(
        lambda old, new: (1.0 - tau) * old + tau * new, target2, critic2
    )
    metrics = {
        "critic_loss": 0.5 * (critic1_loss + critic2_loss),
        "critic1_loss": critic1_loss,
        "critic2_loss": critic2_loss,
        "actor_loss": actor_loss_value,
        "alpha_loss": alpha_loss_value,
        "alpha": jnp.exp(log_alpha),
        "entropy": -jnp.mean(policy_log_prob),
        "q1": jnp.mean(q1),
        "q2": jnp.mean(q2),
        "target_q": jnp.mean(q_target),
        "policy_q": jnp.mean(policy_reward_q_after),
        "policy_risk_mean": jnp.mean(policy_risk),
        "policy_risk_min": jnp.min(policy_risk),
        "policy_risk_max": jnp.max(policy_risk),
        "threshold_residual": residual,
        "dual_loss": -multiplier * jax.lax.stop_gradient(residual),
        "lagrange_multiplier": multiplier,
        "actor_grad_norm": tree_l2_norm(actor_grads),
        "critic_grad_norm": 0.5
        * (tree_l2_norm(critic1_grads) + tree_l2_norm(critic2_grads)),
        "actor_risk_before_step": jnp.mean(actor_risk),
        "actor_policy_q_before_step": jnp.mean(policy_reward_q),
        "actor_risk_penalty": multiplier * jnp.mean(actor_risk),
        "actor_reward_q_abs": jnp.mean(jnp.abs(policy_reward_q)),
        "actor_entropy_term": alpha * jnp.mean(policy_log_prob),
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


_dasac_primary_update = jax.jit(
    _dasac_primary_update, static_argnums=(24, 25, 26)
)


def _dual_update(raw_lambda, optimizer_state, residual, optimizer):
    def loss(raw):
        return -jax.nn.softplus(raw) * jax.lax.stop_gradient(residual)

    loss_value, gradient = jax.value_and_grad(loss)(raw_lambda)
    updates, optimizer_state = optimizer.update(gradient, optimizer_state, raw_lambda)
    # Wide numerical guard only.  Unlike the legacy raw clip of 20, this is not
    # intended as an operating ceiling for the multiplier.
    raw_lambda = jnp.clip(
        optax.apply_updates(raw_lambda, updates), -20.0, 50.0
    )
    return raw_lambda, optimizer_state, loss_value


_dual_update = jax.jit(_dual_update, static_argnums=(3,))


class DASACFixedEpsilonAgent:
    algorithm = "DASAC-fixed-epsilon-JAX"
    risk_semantics = RISK_SEMANTICS
    deployment_policy = DEPLOYMENT_POLICY

    def __init__(
        self,
        hyperparams: DASACHyperParams | None = None,
        seed: int = 0,
        require_gpu: bool = True,
    ):
        from ..jax_runtime import require_gpu as verify_gpu

        self.device_report = (
            verify_gpu()
            if require_gpu
            else {
                "backend": jax.default_backend(),
                "devices": [str(device) for device in jax.devices()],
                "requested_gpu_memory_fraction": None,
            }
        )
        self.hyperparams = hyperparams or DASACHyperParams()
        self.seed = int(seed)
        self.rng = jax.random.PRNGKey(seed)
        keys = jax.random.split(self.rng, 6)
        hp = self.hyperparams
        self.actor = init_actor(keys[0], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.critic1 = init_critic(keys[1], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.critic2 = init_critic(keys[2], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.target1 = self.critic1
        self.target2 = self.critic2
        self.risk_critic = _init_risk_tcn(
            keys[3], hp.obs_dim + hp.action_dim, hp.risk_channels, hp.risk_kernel_size
        )
        self.risk_target = self.risk_critic
        self.safe_actor = init_actor(keys[4], hp.obs_dim, hp.action_dim, hp.hidden_dim)
        self.actor_optimizer = optax.adam(hp.actor_lr)
        self.critic_optimizer = optax.adam(hp.critic_lr)
        self.risk_optimizer = optax.adam(hp.risk_critic_lr)
        self.safe_actor_optimizer = optax.adam(hp.safe_actor_lr)
        self.alpha_optimizer = optax.adam(hp.alpha_lr)
        self.lambda_optimizer = optax.adam(hp.lambda_lr)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor)
        self.critic1_optimizer_state = self.critic_optimizer.init(self.critic1)
        self.critic2_optimizer_state = self.critic_optimizer.init(self.critic2)
        self.risk_optimizer_state = self.risk_optimizer.init(self.risk_critic)
        self.safe_actor_optimizer_state = self.safe_actor_optimizer.init(self.safe_actor)
        self.log_alpha = jnp.asarray(0.0, dtype=jnp.float32)
        self.alpha_optimizer_state = self.alpha_optimizer.init(self.log_alpha)
        self.raw_lambda = jnp.asarray(
            _initial_raw_lambda(hp.initial_lambda), dtype=jnp.float32
        )
        self.lambda_optimizer_state = self.lambda_optimizer.init(self.raw_lambda)
        self.update_step = 0
        self.dual_updates = 0

    @property
    def alpha(self) -> float:
        return float(np.asarray(jnp.exp(self.log_alpha)))

    @property
    def lagrange_multiplier(self) -> float:
        return float(np.asarray(jax.nn.softplus(self.raw_lambda)))

    @property
    def epsilon(self) -> float:
        return float(self.hyperparams.epsilon)

    def act_batch(self, observations: np.ndarray, stochastic: bool = True) -> np.ndarray:
        observations = jax.device_put(np.asarray(observations, dtype=np.float32))
        self.rng, key = jax.random.split(self.rng)
        actions, _ = actor_sample(
            self.actor, observations, key, deterministic=not stochastic
        )
        actions = np.asarray(actions, dtype=np.float32)
        if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1.00001:
            raise FloatingPointError("DASAC produced invalid rollout action")
        return actions

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> np.ndarray:
        # Formal evaluation must deploy exactly the same primary actor used for
        # environment interaction during training.  The safe actor is auxiliary.
        observation = np.asarray(observation, dtype=np.float32)
        single = observation.ndim == 1
        if single:
            observation = observation[None, :]
        if deterministic:
            actions = actor_deterministic(self.actor, jax.device_put(observation))
        else:
            self.rng, key = jax.random.split(self.rng)
            actions, _ = actor_sample(
                self.actor, jax.device_put(observation), key, deterministic=False
            )
        actions = np.asarray(actions, dtype=np.float32)
        if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1.00001:
            raise FloatingPointError("DASAC produced invalid evaluation action")
        return actions[0] if single else actions

    def update(self, batch, risk_batch=None) -> dict[str, float]:
        if risk_batch is None:
            raise ValueError("DASAC requires a populated risk sequence batch")
        hp = self.hyperparams
        states_seq_np = np.asarray(risk_batch.states, dtype=np.float32)
        if states_seq_np.ndim != 3 or states_seq_np.shape[1] != hp.risk_sequence_length:
            raise ValueError(
                f"Expected real risk sequences [B,{hp.risk_sequence_length},{hp.obs_dim}], "
                f"got {states_seq_np.shape}"
            )

        self.rng, risk_key, primary_key = jax.random.split(self.rng, 3)
        risk_values = [
            jax.device_put(states_seq_np),
            jax.device_put(np.asarray(risk_batch.actions, dtype=np.float32)),
            jax.device_put(np.asarray(risk_batch.costs, dtype=np.float32)),
            jax.device_put(np.asarray(risk_batch.next_states, dtype=np.float32)),
            jax.device_put(np.asarray(risk_batch.terminated, dtype=np.float32)),
        ]
        (
            self.risk_critic,
            self.risk_target,
            self.safe_actor,
            self.risk_optimizer_state,
            self.safe_actor_optimizer_state,
            risk_metrics,
        ) = _risk_update(
            self.risk_critic,
            self.risk_target,
            self.safe_actor,
            self.risk_optimizer_state,
            self.safe_actor_optimizer_state,
            *risk_values,
            risk_key,
            hp.risk_gamma,
            hp.risk_target_tau,
            hp.safe_alpha,
            self.risk_optimizer,
            self.safe_actor_optimizer,
        )

        primary_values = [
            jax.device_put(np.asarray(batch.states, dtype=np.float32)),
            jax.device_put(np.asarray(batch.actions, dtype=np.float32)),
            jax.device_put(np.asarray(batch.rewards, dtype=np.float32)),
            jax.device_put(np.asarray(batch.next_states, dtype=np.float32)),
            jax.device_put(np.asarray(batch.terminated, dtype=np.float32)),
            jax.device_put(states_seq_np),
        ]
        primary_values.append(risk_values[1])
        result = _dasac_primary_update(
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
            self.risk_critic,
            self.raw_lambda,
            *primary_values,
            primary_key,
            hp.gamma,
            hp.tau,
            float(hp.target_entropy),
            hp.epsilon,
            self.actor_optimizer,
            self.critic_optimizer,
            self.alpha_optimizer,
        )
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
            primary_metrics,
        ) = result

        self.update_step += 1
        dual_updated = 0.0
        dual_loss_value = float(np.asarray(primary_metrics["dual_loss"]))
        if self.update_step % hp.dual_update_interval == 0:
            residual = primary_metrics["threshold_residual"]
            (
                self.raw_lambda,
                self.lambda_optimizer_state,
                dual_loss,
            ) = _dual_update(
                self.raw_lambda,
                self.lambda_optimizer_state,
                residual,
                self.lambda_optimizer,
            )
            dual_loss_value = float(np.asarray(dual_loss))
            self.dual_updates += 1
            dual_updated = 1.0

        metrics = {
            name: float(np.asarray(value)) for name, value in risk_metrics.items()
        }
        metrics.update(
            {name: float(np.asarray(value)) for name, value in primary_metrics.items()}
        )
        raw_lambda_value = float(np.asarray(self.raw_lambda))
        metrics.update(
            {
                "lagrange_multiplier": self.lagrange_multiplier,
                "lambda_raw": raw_lambda_value,
                "lambda_guard_fraction": float(raw_lambda_value >= 49.0),
                "dual_loss": dual_loss_value,
                "epsilon": self.epsilon,
                "risk_gamma": float(hp.risk_gamma),
                "dual_updated": dual_updated,
                "dual_update_count": float(self.dual_updates),
                "risk_replay_safe_fraction": float(
                    np.mean(np.asarray(risk_batch.costs) <= 0.0)
                ),
                "risk_replay_event_fraction": float(
                    np.mean(np.asarray(risk_batch.costs) > 0.0)
                ),
            }
        )
        finite = np.isfinite(np.asarray(list(metrics.values()), dtype=np.float64)).all()
        bounded_keys = (
            "risk_prediction_mean",
            "risk_prediction_min",
            "risk_prediction_max",
            "risk_target_mean",
            "risk_target_min",
            "risk_target_max",
            "safe_policy_risk_mean",
            "policy_risk_mean",
            "policy_risk_min",
            "policy_risk_max",
        )
        bounded = all(-1e-6 <= metrics[key] <= 1.0 + 1e-6 for key in bounded_keys)
        if not finite or self.lagrange_multiplier < 0.0 or not bounded:
            raise FloatingPointError(f"Invalid bounded-risk DASAC update: {metrics}")
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "risk_semantics": self.risk_semantics,
            "deployment_policy": self.deployment_policy,
            "hyperparams": self.hyperparams.to_dict(),
            "seed": self.seed,
            "update_step": self.update_step,
            "dual_updates": self.dual_updates,
            "rng": _numpy_tree(self.rng),
            "actor": _numpy_tree(self.actor),
            "critic1": _numpy_tree(self.critic1),
            "critic2": _numpy_tree(self.critic2),
            "target1": _numpy_tree(self.target1),
            "target2": _numpy_tree(self.target2),
            "risk_critic": _numpy_tree(self.risk_critic),
            "risk_target": _numpy_tree(self.risk_target),
            "safe_actor": _numpy_tree(self.safe_actor),
            "actor_optimizer_state": _numpy_tree(self.actor_optimizer_state),
            "critic1_optimizer_state": _numpy_tree(self.critic1_optimizer_state),
            "critic2_optimizer_state": _numpy_tree(self.critic2_optimizer_state),
            "risk_optimizer_state": _numpy_tree(self.risk_optimizer_state),
            "safe_actor_optimizer_state": _numpy_tree(
                self.safe_actor_optimizer_state
            ),
            "log_alpha": _numpy_tree(self.log_alpha),
            "alpha_optimizer_state": _numpy_tree(self.alpha_optimizer_state),
            "raw_lambda": _numpy_tree(self.raw_lambda),
            "lambda_optimizer_state": _numpy_tree(self.lambda_optimizer_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != self.algorithm:
            raise ValueError(f"Checkpoint algorithm mismatch: {state.get('algorithm')!r}")
        if state.get("risk_semantics") != self.risk_semantics:
            raise ValueError(
                "Legacy/unbounded DASAC checkpoint rejected. Rerun training with "
                f"risk_semantics={self.risk_semantics!r}."
            )
        if state.get("deployment_policy") != self.deployment_policy:
            raise ValueError("DASAC checkpoint deployment-policy identity mismatch")
        if DASACHyperParams(**state["hyperparams"]) != self.hyperparams:
            raise ValueError("DASAC checkpoint hyperparameters mismatch")
        names = (
            "actor",
            "critic1",
            "critic2",
            "target1",
            "target2",
            "risk_critic",
            "risk_target",
            "safe_actor",
            "actor_optimizer_state",
            "critic1_optimizer_state",
            "critic2_optimizer_state",
            "risk_optimizer_state",
            "safe_actor_optimizer_state",
            "log_alpha",
            "alpha_optimizer_state",
            "raw_lambda",
            "lambda_optimizer_state",
            "rng",
        )
        for name in names:
            if name not in state:
                raise ValueError(f"Checkpoint is missing {name}")
            setattr(self, name, _device_tree(state[name]))
        self.update_step = int(state.get("update_step", 0))
        self.dual_updates = int(state.get("dual_updates", 0))
        if abs(self.epsilon - 0.10) > 1e-12:
            raise ValueError("DASAC-fixed-epsilon checkpoint has a different epsilon")

    def save(
        self, path: str | Path, metadata: Mapping[str, Any] | None = None
    ) -> None:
        payload = {
            "format": CHECKPOINT_FORMAT,
            "algorithm": self.algorithm,
            "risk_semantics": self.risk_semantics,
            "deployment_policy": self.deployment_policy,
            "state": self.state_dict(),
            "metadata": {
                **dict(metadata or {}),
                "risk_semantics": self.risk_semantics,
                "deployment_policy": self.deployment_policy,
                "epsilon": self.epsilon,
            },
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_checkpoint(cls, path: str | Path, require_gpu: bool = True):
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                "Legacy DASAC checkpoint format rejected by bounded-risk v3. "
                "Use the historical source commit to inspect old diagnostic runs."
            )
        state = payload.get("state", {})
        if state.get("risk_semantics") != RISK_SEMANTICS:
            raise ValueError("DASAC checkpoint does not use bounded event-risk v3")
        agent = cls(
            hyperparams=DASACHyperParams(**state["hyperparams"]),
            seed=int(state["seed"]),
            require_gpu=require_gpu,
        )
        agent.load_state_dict(state)
        agent.checkpoint_metadata = dict(payload.get("metadata", {}))
        return agent
