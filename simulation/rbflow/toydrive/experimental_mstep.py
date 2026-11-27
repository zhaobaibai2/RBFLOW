"""Explicit bounded-study M-step and early-base migration interfaces.

No default training recipe is changed by importing this module. The offline
matrix uses raw proposals; guarded CFM variants retain distinct names.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from .common_endpoint_mstep import LOG_COLUMNS as COMMON_COLUMNS


LOG_COLUMNS = {
    'endpoint_mmd_common': COMMON_COLUMNS,
    'cfm_raw': ('objective', 'gradient_norm', 'cfm', 'reference'),
    'cfm_production_guarded': ('objective', 'gradient_norm', 'cfm', 'reference'),
    'cfm_independent_guarded': ('objective', 'gradient_norm', 'cfm', 'reference'),
    'endpoint_mmd': ('objective', 'mmd2', 'paired_anchor', 'gradient_norm',
                     'accepted_rate', 'objective_after', 'armijo_accepted'),
}


def policy_identity(state, cfg, observation):
    from . import kernels as K
    from .config import identity
    return identity(dict(actor=K.c.digest(state['actor']), observation=observation,
        action_semantics='steering,throttle_brake; tanh ODE endpoint',
        velocity_nfe=cfg.nfe, initial_std=cfg.initial_std,
        initial_mean=cfg.initial_mean, solver_method=cfg.flow_solver_method,
        solver_steps=cfg.flow_solver_steps, obs_dim=cfg.obs_dim))


def warm_start_experiment(path, cfg, *, allowed_training_changes=('parents', 'actor_steps'), source_bridge=None,
                          allow_external=False):
    """Validate legacy Euler identity first, then register the RK4 identity.

    This is a weights-only initialization. It never imports old replay,
    follow-up labels, actor credit, optimizer readiness or a resume cursor.
    """
    from . import kernels as K
    from .config import Algorithm, Environment
    from .replay_checkpoint import warm_start
    from .replay_kernels import validate_replay_state
    from .storage import read, sha

    path = Path(path).resolve()
    old = read(path / 'contract.json')
    original = Algorithm(**old['algorithm'])
    env = Environment(**old['environment'])
    observation = old['observation']
    allow = set(allowed_training_changes) | {
        'flow_solver_steps', 'flow_solver_method', 'replay_cfm_cross_particle_guard'}
    before, after = asdict(original), asdict(cfg)
    changed = {name: [before[name], after[name]] for name in before if before[name] != after[name]}
    if set(changed) - allow:
        raise ValueError('Experimental initialization changed unaudited base fields: '
                         + ','.join(sorted(set(changed) - allow)))
    if cfg.flow_solver_steps != 32 or cfg.flow_solver_method != 'rk4' or cfg.nfe != 16:
        raise ValueError('Bounded study requires RK4/32 with original nfe=16')
    state, source_receipt = warm_start(path, original, env, observation, migrate=True,
                                     source_bridge=source_bridge, allow_external=allow_external)
    validate_replay_state(state, cfg)
    with np.load(path / 'action_identity.npz', allow_pickle=False) as bank:
        x, z = bank['x'].copy(), bank['noise'].copy()
        source_actions = bank['actions'].copy()
    old_actions = K.endpoints(state['actor'], x, z, original)
    new_actions = K.endpoints(state['actor'], x, z, cfg)
    delta = np.asarray(new_actions - old_actions)
    receipt = dict(source=source_receipt, source_contract_sha256=sha(path / 'contract.json'),
        source_actor_hash=K.c.digest(state['actor']),
        source_critic_hash=K.critic_hash(state), changed_algorithm_fields=changed,
        original_policy_identity=policy_identity(state, original, observation),
        experimental_policy_identity=policy_identity(state, cfg, observation),
        solver_action_rms=float(np.sqrt(np.mean(delta**2))),
        solver_action_max_abs=float(np.abs(delta).max()),
        source_precision_to_training_max_abs=float(np.abs(np.asarray(old_actions)-source_actions).max()),
        training_matmul_precision='highest_float32',
        source_to_registered_RK4_action_max_abs=float(np.abs(np.asarray(new_actions)-source_actions).max()),
        old_followup_labels_compatible=False,
        old_actor_credit_imported=False, old_replay_imported=False,
        old_evaluator_readiness_imported=False)
    return state, env, observation, receipt


def fit_mstep(state, target, cfg, recipe, round_index, kind, *, common_solver_backend='host'):
    """Return proposal/guarded result with explicit stage and column contract."""
    from . import kernels as K
    from .endpoint_mstep import propose as endpoint_propose
    from .replay_kernels import fit_replay_policy

    if kind not in LOG_COLUMNS:
        raise ValueError('Unknown explicit M-step kind')
    target.verify(state, cfg, mode=K.mode_of(recipe), round_index=round_index)
    actor_before = K.c.digest(state['actor'])
    frozen = K.critic_hash(state)
    if kind == 'endpoint_mmd_common':
        from .common_endpoint_mstep import propose as common_propose
        result, logs, receipt = common_propose(state, target, cfg, backend=common_solver_backend)
    elif kind == 'endpoint_mmd':
        result, logs, receipt = endpoint_propose(state, target, cfg)
    elif kind == 'cfm_raw':
        p = np.asarray(target.arrays['p'])
        if np.array_equal(p, np.full_like(p, 1 / p.shape[-1])):
            result, logs, receipt = state, np.zeros((0, 4), np.float32), {
                'rule': 'uniform_pstar_no_improvement', 'costs': {'proposed_steps': 0}}
        else:
            reference = K.make_cfm_reference(state, target, cfg, round_index)
            bank = {name: jnp.asarray(target.arrays[name]) for name in ('x', 'target', 'p')}
            bank['reference_target'] = jnp.asarray(reference.arrays['reference_target'])
            result, logs = K._fit_weighted_cfm(state, bank, cfg,
                                                reference_actor=reference.actor)
            K.finite(result)
            reference.verify(target, cfg)
            receipt = dict(rule='cfm_raw_unvetoed',
                           reference_actor_hash=reference.actor_hash,
                           reference_target_hash=reference.target_hash,
                           costs={'proposed_steps': cfg.actor_steps},
                           external_veto_applied=False)
    elif kind == 'cfm_production_guarded':
        if cfg.replay_cfm_cross_particle_guard:
            raise ValueError('Production-only CFM path requires independent guard disabled')
        result, logs, receipt = fit_replay_policy(state, target, cfg, recipe, round_index)
    else:
        if not cfg.replay_cfm_cross_particle_guard:
            raise ValueError('Independent CFM path requires guard enabled')
        result, logs, receipt = fit_replay_policy(state, target, cfg, recipe, round_index)
    if K.critic_hash(result) != frozen:
        raise AssertionError('M-step changed fixed Q/Risk/prior')
    actor_after = K.c.digest(result['actor'])
    data = np.asarray(logs)
    if data.ndim != 2 or data.shape[1] != len(LOG_COLUMNS[kind]):
        raise ValueError('M-step learner log schema mismatch')
    standardized = dict(receipt, mstep_kind=kind, log_columns=LOG_COLUMNS[kind],
        actor_before=actor_before, actor_after=actor_after,
        actor_changed=actor_before != actor_after,
        proposal_gradient_steps=int(len(data)),
        armijo_steps_accepted=int(data[:, 6].sum()) if kind in ('endpoint_mmd', 'endpoint_mmd_common') else None,
        external_acceptance='none' if kind in ('cfm_raw', 'endpoint_mmd', 'endpoint_mmd_common') else kind,
        risk_or_driving_certificate=False)
    return result, data, standardized
