"""Online adapter for the unchanged, GPU-validated common MMD solver."""
import time
import numpy as np
import jax.numpy as jnp

LOG_COLUMNS = ('objective', 'mmd2', 'paired_anchor', 'gradient_norm',
    'accepted_rate', 'objective_after', 'armijo_accepted', 'line_search_attempts',
    'forward_expansion_accepted', 'max_fit_parent_rms', 'normalized_q_error2',
    'normalized_priority_error2', 'parameter_changed', 'endpoint_step_rms',
    'direction_projected', 'directional_derivative')


def propose(state, target, cfg, *, steps=256, backend='host'):
    from . import kernels as K
    from .endpoint_mstep import frozen_kernel_scales
    from tools.fixed_target_mstep_sufficiency import solve_chunk_expanding
    from tools.constrained_mstep import mean_reachability
    if backend not in ('host', 'jax_cached'):
        raise ValueError('Unknown common solver backend')
    implementation = ('common_constrained_jax_cached_v3' if backend == 'jax_cached'
                      else 'common_constrained_offline_v2')
    target.verify(state, cfg, mode=target.mode, round_index=target.round_index)
    bank = target.arrays
    x, noise, y, p = (jnp.asarray(bank[k]) for k in ('x', 'noise', 'target', 'p'))
    reachability = mean_reachability(y, p, cfg.max_actor_rms)
    if np.array_equal(np.asarray(p), np.full_like(np.asarray(p), 1 / p.shape[1])):
        return state, np.zeros((0, 16)), dict(rule='exact_neutral_endpoint_target',
            solver_implementation=implementation,
            stop_reason='exact_neutral_endpoint_target', effective_updates=0,
            reachability=reachability, optimizer_reset=False)
    frozen = K.critic_hash(state)
    scales = frozen_kernel_scales(y)
    started = time.monotonic()
    if backend == 'jax_cached':
        from tools.jax_constrained_mstep import solve_mmd
        solve_chunk_expanding = solve_mmd
    actor, _, logs, receipt = solve_chunk_expanding(state['actor'], x, noise, y, p,
        jnp.asarray(scales), jnp.asarray(cfg.actor_lr), cfg, steps)
    if receipt['reason'] == 'nonfinite_objective_or_gradient':
        raise FloatingPointError('Common online M-step: nonfinite_objective_or_gradient')
    changed = K.c.digest(actor) != K.c.digest(state['actor'])
    result = dict(state, actor=actor, actor_opt=K.c.adam_init(actor)) if changed else state
    K.finite(result)
    if K.critic_hash(result) != frozen:
        raise AssertionError('Common online M-step changed frozen evaluators')
    return result, logs, dict(receipt, stop_reason=receipt['reason'],
        rule='common_endpoint_mmd', solver_implementation=implementation,
        elapsed_seconds=time.monotonic()-started, kernel_scale2=scales.tolist(),
        reachability=reachability, optimizer_reset=changed,
        training_objective='weighted_multiscale_rbf_mmd2_plus_paired_endpoint_anchor',
        anchor_weight=cfg.cfm_reference_weight, scoring_alignment=False,
        reference_actor_hash=target.actor_hash, target_hash=target.array_hash,
        proposal_only=True, driving_improvement_certified=False)
