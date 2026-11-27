"""Direct endpoint-distribution M-step proposal on a frozen Raw bank.

This module proposes actor parameters. It neither accepts a policy for driving
nor updates Q/Risk. The target probabilities come from the existing p-star.
"""
from __future__ import annotations

from functools import partial
import numpy as np
import jax
import jax.numpy as jnp


def frozen_kernel_scales(actions):
    """Three fixed RBF length scales from the original TRAIN action support."""
    a = np.asarray(actions, np.float64)
    if a.ndim != 3 or a.shape[-1] != 2 or a.shape[1] < 2 or not np.isfinite(a).all():
        raise ValueError('Expected finite [parent,candidate,2] actions')
    d2 = np.sum((a[:, :, None] - a[:, None, :])**2, axis=-1)
    upper = d2[:, np.triu_indices(a.shape[1], 1)[0], np.triu_indices(a.shape[1], 1)[1]]
    positive = upper[upper > 0]
    # All-identical supports have no identifiable reweighting target.
    if not len(positive):
        return np.asarray([1e-6, 2e-6, 4e-6], np.float32)
    median = max(float(np.median(positive)), 1e-8)
    return np.asarray([.5 * median, median, 2. * median], np.float32)


def weighted_mmd2(generated, target, weights, scale2):
    """Biased per-parent MMD²; identical uniform empirical measures are zero."""
    g = jnp.asarray(generated)
    y = jnp.asarray(target)
    p = jnp.asarray(weights)
    if g.ndim != 3 or g.shape != y.shape or p.shape != g.shape[:2]:
        raise ValueError('MMD shapes must be [parent,candidate,2] and [parent,candidate]')
    dgg = jnp.sum((g[:, :, None] - g[:, None, :])**2, axis=-1)
    dyy = jnp.sum((y[:, :, None] - y[:, None, :])**2, axis=-1)
    dgy = jnp.sum((g[:, :, None] - y[:, None, :])**2, axis=-1)
    uniform = 1. / g.shape[1]
    def per_scale(s2):
        kgg = jnp.exp(-dgg / (2. * s2))
        kyy = jnp.exp(-dyy / (2. * s2))
        kgy = jnp.exp(-dgy / (2. * s2))
        return (uniform**2 * jnp.sum(kgg, axis=(1, 2)) +
                jnp.einsum('bi,bij,bj->b', p, kyy, p) -
                2. * uniform * jnp.einsum('bij,bj->b', kgy, p))
    return jnp.mean(jax.vmap(per_scale)(jnp.asarray(scale2)), axis=0)


@partial(jax.jit, static_argnames=('cfg',))
def _fit(state, x, noise, target, probabilities, scale2, cfg):
    from . import kernels as K
    old_actor = jax.tree_util.tree_map(jax.lax.stop_gradient, state['actor'])
    target = jax.lax.stop_gradient(target)
    probabilities = jax.lax.stop_gradient(probabilities)
    def per_chunk(actor, x_chunk, noise_chunk, target_chunk, p_chunk):
        xx = jnp.broadcast_to(x_chunk[:, None], noise_chunk.shape[:-1] + (cfg.obs_dim,))
        generated = K.c.flow(actor, xx, noise_chunk, cfg)
        mmd = jnp.mean(weighted_mmd2(generated, target_chunk, p_chunk, scale2))
        anchor = jnp.mean(jnp.sum((generated - target_chunk)**2, axis=-1))
        return mmd + cfg.cfm_reference_weight * anchor, (mmd, anchor)
    if len(x) > 32:
        # A full-batch reverse pass on 128 parents needs >7 GiB. Different
        # parents have additive losses, so aggregate exact chunk gradients
        # without retaining a graph over all parents.
        if len(x) % 16:
            raise ValueError('Large endpoint banks need a multiple of 16 parents')
        n_chunks = len(x) // 16
        chunks = (x.reshape(n_chunks, 16, cfg.obs_dim),
                  noise.reshape(n_chunks, 16, *noise.shape[1:]),
                  target.reshape(n_chunks, 16, *target.shape[1:]),
                  probabilities.reshape(n_chunks, 16, *probabilities.shape[1:]))
        def objective(actor):
            def step(carry, data):
                value, terms = per_chunk(actor, *data)
                return (carry[0] + value, (carry[1][0] + terms[0],
                                           carry[1][1] + terms[1])), None
            (total, sums), _ = jax.lax.scan(
                step, (jnp.array(0., jnp.float32),
                       (jnp.array(0., jnp.float32), jnp.array(0., jnp.float32))), chunks)
            return total / n_chunks, (sums[0] / n_chunks, sums[1] / n_chunks)
        def value_gradient(actor):
            zero_gradient = jax.tree_util.tree_map(jnp.zeros_like, actor)
            def step(carry, data):
                (value, terms), gradient = jax.value_and_grad(
                    per_chunk, has_aux=True)(actor, *data)
                total, mmd, anchor, accum = carry
                accum = jax.tree_util.tree_map(lambda old, new: old + new,
                                                accum, gradient)
                return (total + value, mmd + terms[0], anchor + terms[1], accum), None
            (total, mmd, anchor, gradient), _ = jax.lax.scan(
                step, (jnp.array(0., jnp.float32), jnp.array(0., jnp.float32),
                       jnp.array(0., jnp.float32), zero_gradient), chunks)
            return ((total / n_chunks, (mmd / n_chunks, anchor / n_chunks)),
                    jax.tree_util.tree_map(lambda g: g / n_chunks, gradient))
    else:
        def objective(actor):
            return per_chunk(actor, x, noise, target, probabilities)
        value_gradient = jax.value_and_grad(objective, has_aux=True)
    def update(actor, _):
        (value, terms), gradient = value_gradient(actor)
        norm2 = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(gradient))
        def condition(carry):
            attempt, _, accepted, _ = carry
            return (attempt < 16) & ~accepted
        def try_step(carry):
            attempt, rate, _, accepted_actor = carry
            trial = jax.tree_util.tree_map(lambda a, g: a - rate * g, actor, gradient)
            trial_value, _ = objective(trial)
            accepted = jnp.isfinite(trial_value) & (trial_value <= value - 1e-4 * rate * norm2)
            accepted_actor = jax.tree_util.tree_map(
                lambda old, new: jnp.where(accepted, new, old), accepted_actor, trial)
            return attempt + 1, rate * .5, accepted, accepted_actor
        _, final_half_rate, accepted, new_actor = jax.lax.while_loop(
            condition, try_step, (jnp.array(0), jnp.asarray(cfg.actor_lr),
                                  jnp.array(False), actor))
        selected_rate = jnp.where(accepted, final_half_rate * 2., 0.)
        new_value, _ = objective(new_actor)
        return new_actor, jnp.asarray([value, terms[0], terms[1], jnp.sqrt(norm2),
                                       selected_rate, new_value, accepted.astype(jnp.float32)])
    actor, logs = jax.lax.scan(update, old_actor, None, length=cfg.actor_steps)
    return actor, logs


def propose(state, target, cfg):
    """One objective-isolated proposal; exact neutral p-star returns full state."""
    from . import kernels as K
    target.verify(state, cfg, mode=target.mode, round_index=target.round_index)
    bank = target.arrays
    p = np.asarray(bank['p'], np.float64)
    y = np.asarray(bank['target'], np.float32)
    x = np.asarray(bank['x'], np.float32)
    noise = np.asarray(bank['noise'], np.float32)
    if (p.shape != y.shape[:2] or noise.shape != y.shape or x.shape != (len(y), cfg.obs_dim)
            or not np.isfinite(p).all() or not np.isfinite(y).all() or not np.isfinite(noise).all()
            or np.any(p < 0) or not np.allclose(p.sum(1), 1., atol=1e-6)):
        raise ValueError('Invalid frozen endpoint target')
    if np.array_equal(p, np.full_like(p, 1. / p.shape[1])):
        return state, np.zeros((0, 7), np.float32), dict(
            rule='exact_neutral_endpoint_target', actor_changed=False,
            optimizer_reset=False, updates=0)
    scales = frozen_kernel_scales(y)
    frozen_hash = K.critic_hash(state)
    actor, logs = _fit(state, jnp.asarray(x), jnp.asarray(noise),
                       jnp.asarray(y), jnp.asarray(p, jnp.float32),
                       jnp.asarray(scales), cfg)
    proposed = dict(state, actor=actor, actor_opt=K.c.adam_init(actor))
    K.finite(proposed)
    if K.critic_hash(proposed) != frozen_hash:
        raise AssertionError('Endpoint M-step changed frozen evaluators')
    changed = K.c.digest(actor) != K.c.digest(state['actor'])
    if not changed:
        proposed = state
    return proposed, np.asarray(logs), dict(
        rule='endpoint_mmd_proposal', actor_changed=changed,
        optimizer_reset=changed, optimizer_for_proposal='full_batch_gradient_descent_armijo',
        updates=cfg.actor_steps, accepted_gradient_steps=int(np.asarray(logs[:, 6]).sum()),
        kernel_scale2=scales.tolist(), anchor_weight=cfg.cfm_reference_weight,
        training_objective='weighted_multiscale_rbf_mmd2_plus_paired_endpoint_anchor',
        proposal_only=True, driving_improvement_certified=False)
