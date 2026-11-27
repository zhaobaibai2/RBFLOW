"""Transition-replay evaluator kernels with an opt-in M-step projection gate.

Probability backups use individual target heads, not conservative U. The only
reward discount is in Q. This is bootstrap distribution learning, not a claim
that predicted targets are observed survival follow-up labels.
"""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from .transitions import (NUMERIC_FIELDS, TARGET_PROTOCOL, validate_transitions,
                          episode_bootstrap_weights)


def cdf_to_mass(cdf):
    """A legal CDF -> first-event masses and the >H survival category."""
    zero = jnp.zeros_like(cdf[..., :1])
    return jnp.concatenate((jnp.diff(jnp.concatenate((zero, cdf), -1), axis=-1),
                            1. - cdf[..., -1:]), axis=-1)


def first_event_target(next_cdf, event, safe_terminal, bootstrap_allowed):
    """next_cdf has (batch, SAME action samples, member, horizon).

    Keep the member axis. Averaging legal CDFs over a shared action bank keeps
    every resulting curve monotone; do not average hazards or sample per bin.
    Censored rows have a placeholder CDF; the loss must use first-step survival
    instead of interpreting that placeholder as all-horizon safety.
    """
    if next_cdf.ndim != 4 or next_cdf.shape[1] < 1 or next_cdf.shape[-1] < 1:
        raise ValueError('Expected (B,A,M,H) next-action CDF bank')
    if any(np.shape(mask) != (next_cdf.shape[0],) for mask in (event, safe_terminal, bootstrap_allowed)):
        raise ValueError('Event/terminal/continuation masks must have shape (B,)')
    continuation = jnp.mean(next_cdf, axis=1)
    shifted = jnp.concatenate((jnp.zeros_like(continuation[..., :1]),
                               continuation[..., :-1]), axis=-1)
    e = jnp.asarray(event, bool)[:, None, None]
    goal = jnp.asarray(safe_terminal, bool)[:, None, None]
    can = jnp.asarray(bootstrap_allowed, bool)[:, None, None]
    # where prevents a masked NaN at a censored/final state contaminating y.
    y = jnp.where(e, 1., jnp.where(~goal & can, shifted, 0.))
    return jax.lax.stop_gradient(y)


def first_event_loss(logits, target_cdf, complete, weights):
    """Soft first-event CE, or one observed survival step for censored rows.

    logits/target_cdf: (B,M,H), weights: (B,M) trajectory bootstrap weights.
    No CDF is used as a hazard label; terminal tail mass is an explicit class.
    """
    if (logits.ndim != 3 or target_cdf.shape != logits.shape or weights.shape != logits.shape[:-1]
            or np.shape(complete) != (logits.shape[0],)):
        raise ValueError('Inconsistent first-event distribution/loss shapes')
    log_survive = jax.nn.log_sigmoid(-logits)
    cumulative = jnp.cumsum(log_survive, axis=-1)
    before = jnp.concatenate((jnp.zeros_like(cumulative[..., :1]), cumulative[..., :-1]), -1)
    log_mass = jnp.concatenate((before + jax.nn.log_sigmoid(logits), cumulative[..., -1:]), -1)
    mass = jax.lax.stop_gradient(cdf_to_mass(target_cdf))
    full = -(mass * log_mass).sum(-1)
    censored = jax.nn.softplus(logits[..., 0])
    per_row = jnp.where(jnp.asarray(complete, bool)[:, None], full, censored)
    weights = jax.lax.stop_gradient(weights)
    totals = weights.sum(0)
    per_head = (weights * per_row).sum(0) / jnp.maximum(totals, 1.)
    active = totals > 0
    return (jnp.where(active, per_head, 0.).sum() / jnp.maximum(active.sum(), 1), active)


def initialize_replay_state(state, cfg):
    """Explicit objective-boundary initialization, not implicit resume migration."""
    from . import kernels as K
    out = dict(state,
        target_risk=jax.tree_util.tree_map(lambda x: jnp.array(x), state['risk']),
        target_q=jax.tree_util.tree_map(lambda x: jnp.array(x), state['q']),
        risk_opt=K.c.adam_init(state['risk'], cfg.heads), q_opt=K.c.adam_init(state['q']),
        actor_opt=K.c.adam_init(state['actor']), risk_calibration=jnp.asarray(0., jnp.float32),
        risk_target_version=jnp.asarray(1, jnp.int32),
        replay_key=jax.random.PRNGKey(cfg.seed + 291901), replay_updates=jnp.asarray(0, jnp.int32))
    # Explicit dtypes also remove weak scalar types before the first JIT;
    # values/digests are unchanged and the first update need not recompile.
    out = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.asarray(x).dtype), out)
    validate_replay_state(out, cfg)
    return out


def validate_replay_state(state, cfg):
    from . import kernels as K
    if not {'target_risk', 'target_q', 'risk_target_version', 'replay_key', 'replay_updates'} <= set(state):
        raise ValueError('Explicit replay-state initialization/migration required')
    if np.shape(state['risk_target_version']) != () or int(state['risk_target_version']) != 1:
        raise ValueError('Unknown first-event target semantics')
    if (np.shape(state['replay_key']) != (2,) or np.asarray(state['replay_key']).dtype != np.dtype('uint32')
            or np.shape(state['replay_updates']) != () or int(state['replay_updates']) < 0):
        raise ValueError('Invalid replay RNG/update counter')
    for target, live in (('target_risk', 'risk'), ('target_q', 'q')):
        if jax.tree_util.tree_structure(state[target]) != jax.tree_util.tree_structure(state[live]):
            raise ValueError('Target/live parameter structures differ')
        if any(np.shape(a) != np.shape(b) for a, b in zip(jax.tree_util.tree_leaves(state[target]),
                                                         jax.tree_util.tree_leaves(state[live]))):
            raise ValueError('Target/live parameter shapes differ')
    if np.shape(state['risk_opt'][2]) != (cfg.heads,):
        raise ValueError('Risk optimizer must keep a separate clock per head')
    K.finite(state)


@partial(jax.jit, static_argnames=('cfg', 'next_actions'))
def _fit_minibatches(state, batches, cfg, next_actions):
    # Input size depends on update chunk/minibatch, not on growing replay size.
    from . import kernels as K
    frozen_actor = jax.tree_util.tree_map(jax.lax.stop_gradient, state['actor'])
    def update(carry, b):
        risk, ro, q, qo, tr, tq, key = carry
        key, nk = jax.random.split(key)
        can = b['bootstrap_allowed'].astype(bool)
        complete = b['event'].astype(bool) | b['safe_terminal'].astype(bool) | can
        # No invalid/reset observation is passed through a target network.
        nx = jnp.where(can[:, None], b['next_x'], 0.)
        xx = jnp.broadcast_to(nx[:, None], (len(nx), next_actions, cfg.obs_dim))
        noise = jax.random.normal(nk, (len(nx), next_actions, 2))
        actions = K.c.flow(frozen_actor, xx, noise, cfg)
        next_cdf = K.cumulative_members(tr, state['prior'], xx, actions, cfg, state['risk_calibration'])
        y = first_event_target(next_cdf, b['event'], b['safe_terminal'], can)
        def risk_objective(params):
            logits = K.a.supported_logits(params, state['prior'], b['x'], b['action'], cfg, state['risk_calibration'])
            return first_event_loss(logits, y, complete, b['weights'])
        (rl, active), rg = jax.value_and_grad(risk_objective, has_aux=True)(risk)
        risk, ro, rn = K.c.adam(risk, rg, ro, cfg.lr, active)
        next_q = K.c.q_score(tq, xx, actions).mean(axis=1)
        qy = jax.lax.stop_gradient(b['reward'] + cfg.gamma * jnp.where(can, next_q, 0.))
        def q_objective(params):
            xa = jnp.concatenate((b['x'], b['action']), -1)
            pred = jax.vmap(lambda pp: K.c.mlp(pp, xa))(params)[..., 0]
            losses = K.huber(pred - qy[None], cfg.q_huber_delta)
            return jnp.where(complete[None], losses, 0.).sum() / jnp.maximum(complete.sum() * pred.shape[0], 1)
        ql, qg = jax.value_and_grad(q_objective)(q)
        q, qo, qn = jax.lax.cond(complete.any(), lambda _: K.c.adam(q, qg, qo, cfg.lr),
                                  lambda _: (q, qo, jnp.asarray(0.)), operand=None)
        polyak = lambda old, new: (1. - cfg.target_tau) * old + cfg.target_tau * new
        tr = jax.tree_util.tree_map(polyak, tr, risk)
        tq = jax.tree_util.tree_map(polyak, tq, q)
        logs = jnp.asarray([rl, ql, rn, qn, complete.mean(), active.mean()])
        return (risk, ro, q, qo, tr, tq, key), logs
    carry = (state['risk'], state['risk_opt'], state['q'], state['q_opt'],
             state['target_risk'], state['target_q'], state['replay_key'])
    (risk, ro, q, qo, tr, tq, key), logs = jax.lax.scan(update, carry, batches)
    return dict(state, risk=risk, risk_opt=ro, q=q, q_opt=qo, target_risk=tr,
        target_q=tq, replay_key=key, replay_updates=state['replay_updates'] + len(batches['x'])), logs


def fit_replay_evaluators(state, replay, cfg, *, updates, batch_size, next_actions=4):
    from . import kernels as K
    n = validate_transitions(replay, cfg.obs_dim)
    validate_replay_state(state, cfg)
    if type(updates) is not int or updates < 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError('Nonnegative updates and positive minibatch size required')
    if type(next_actions) is not int or next_actions < 1:
        raise ValueError('Positive shared next-action count required')
    if updates == 0:
        return state, np.zeros((0, 6), np.float32)
    before = K.c.digest((state['actor'], state['actor_opt'], state['prior'], state['key']))
    sample_key, update_key = jax.random.split(state['replay_key'])
    ids = np.asarray(jax.random.randint(sample_key, (updates, batch_size), 0, n))
    batches = {k: jnp.asarray(np.asarray(replay[k])[ids], jnp.float32) for k in NUMERIC_FIELDS}
    # Generate only the sampled rows' masks; labels never affect sampling.
    weights = episode_bootstrap_weights(np.asarray(replay['episode_id'])[ids].reshape(-1), cfg.heads, cfg.seed)
    batches['weights'] = jnp.asarray(weights.reshape(updates, batch_size, cfg.heads))
    new, logs = _fit_minibatches(dict(state, replay_key=update_key), batches, cfg, next_actions)
    if K.c.digest((new['actor'], new['actor_opt'], new['prior'], new['key'])) != before:
        raise AssertionError('Replay evaluation changed actor/optimizer/prior/actor RNG')
    validate_replay_state(new, cfg); K.finite(logs)
    return new, np.asarray(logs)


def build_target_from_states(state, x, cfg, recipe, round_index):
    """Direct state API; no fabricated branch Batch or follow-up labels.

    Reuse the deployed scorer, fixed risk_price and the registered temperature
    solver. Only the source of states changes. Candidates are never observations.
    """
    from . import kernels as K
    from .learning import temperature_target
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != cfg.obs_dim or not np.isfinite(x).all():
        raise ValueError('Finite nonempty replay-state bank required')
    if type(round_index) is not int or round_index < 0 or not K.uses_cfm(cfg, recipe):
        raise ValueError('Explicit weighted-CFM round required')
    mode = K.mode_of(recipe)
    key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 911), round_index)
    z = jax.random.normal(key, (len(x), cfg.particles, 2))
    actions = K.endpoints(state['actor'], x, z, cfg)
    xx = jnp.broadcast_to(jnp.asarray(x)[:, None], actions.shape[:-1] + (cfg.obs_dim,))
    q = np.asarray(K.c.q_score(state['q'], xx, jnp.asarray(actions)))
    u, mean, std = map(np.asarray, K.a.risk_components(state['risk'], state['prior'], xx,
        jnp.asarray(actions), cfg, state['risk_calibration']))
    full_priority = np.asarray(K.a.priority_from_curve(u, cfg))
    # Explicit target-only ablation: keep the ensemble and kappa unchanged.
    # The full and mean curves use exactly the same registered time reduction.
    priority = (np.asarray(K.a.priority_from_curve(mean, cfg))
                if mode == 'mean_risk' else full_priority)
    score = np.asarray(q, float) - cfg.risk_price * (0. if mode == 'no_risk' else priority)
    if recipe == 'uniform_refit_cfm':
        prob = np.full(q.shape, 1. / cfg.particles, dtype=np.float64); eta = 0.
    elif cfg.target_solver == 'kl' and mode != 'no_reshape':
        prob, solver = temperature_target(score, cfg.target_kl, cfg.target_min_temperature)
        eta = solver['temperature'] or 0.
    else:
        prob = K.c.pstar(q, priority, cfg, mode); eta = cfg.temperature
    order = np.broadcast_to(np.arange(cfg.particles), (len(x), cfg.particles)).copy()
    bank = dict(x=x.copy(), noise=np.asarray(z), target=actions.copy(), old_actions=actions,
        p=prob, q=q, risk_priority=priority, u=u[..., -1], mean=mean[..., -1], std=std[..., -1],
        indices=order, permutations=order.copy(), temperature=np.asarray(eta),
        empirical_kl=np.sum(prob * np.log(np.maximum(prob, 1e-300) * cfg.particles), axis=1),
        predicted_utility_gain=np.sum((prob - 1. / cfg.particles) * (score - score.mean(1, keepdims=True)), axis=1))
    if mode == 'mean_risk':
        bank.update(risk_priority_full=full_priority,
                    risk_priority_mean=priority.copy(),
                    risk_priority_disagreement=full_priority-priority)
    K.finite(bank)
    return K.Target(bank, K.c.digest(state['actor']), K.critic_hash(state), K.a.cfg_hash(cfg),
                    K.c.digest(bank), round_index, mode)


def fit_replay_policy(state, target, cfg, recipe, round_index):
    """One frozen E->M block, using the existing fixed-solve acceptance rule.

    The explicit uniform_refit arm differs only in p, not in optimizer/guard.
    Unlike the legacy 'no_reshape' no-op, it really proposes a CFM fit. This
    routine uses the original CFM gradient and reference. The optional second
    TRAIN particle bank can veto a proposal; it is not a safety certificate.
    """
    from . import kernels as K
    from .learning import weighted_energy
    target.verify(state, cfg, mode=K.mode_of(recipe), round_index=round_index)
    if cfg.cfm_reference_weight > 0 and cfg.actor_steps < 2:
        raise ValueError('A squared reference penalty needs a multi-step fixed-reference block')
    p = np.asarray(target.arrays['p'])
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(-1), 1., atol=1e-6):
        raise ValueError('Invalid probability bank')
    if cfg.replay_cfm_cross_particle_guard and recipe not in ('full_cfm', 'no_risk_cfm'):
        raise ValueError('Independent-particle guard supports current full/Q-only targets only')
    uniform_refit = recipe == 'uniform_refit_cfm'
    if not uniform_refit:
        # The old acceptance path is exact when the guard remains disabled.
        reference = K.make_cfm_reference(state, target, cfg, round_index)
        candidate, logs, receipt = K.fit_policy(state, target, cfg, recipe, round_index,
                                                cfm_reference=reference)
        if not cfg.replay_cfm_cross_particle_guard or K.c.digest(candidate['actor']) == K.c.digest(state['actor']):
            return candidate, logs, receipt
        # Score a second fixed TRAIN candidate bank under the OLD evaluator.
        # It shares states but has independent particles and an independent
        # sampling probe. No DEV labels or post-update critic enter this gate.
        holdout = build_target_from_states(state, np.asarray(target.arrays['x']), cfg,
                                           recipe, round_index + 1000003)
        key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 71017), round_index)
        probe = jax.random.normal(key, holdout.arrays['noise'].shape)
        x = holdout.arrays['x']; y = holdout.arrays['target']; weights = holdout.arrays['p']
        before = float(weighted_energy(y, weights, K.endpoints(state['actor'], x, probe, cfg)).mean())
        after = float(weighted_energy(y, weights, K.endpoints(candidate['actor'], x, probe, cfg)).mean())
        cross = dict(independent_target_hash=holdout.array_hash,
                     independent_probe_hash=K.c.digest(probe),
                     energy_before=before, energy_after=after,
                     same_train_states_independent_particles=True,
                     frozen_evaluator=True, validation_data_used=False)
        if np.isfinite(after) and after < before - 1e-12:
            return candidate, logs, dict(receipt, independent_particle_gate=cross)
        costs = dict(receipt.get('costs', {}), accepted_steps=0,
                     partial_parameter_acceptances=0)
        return state, logs, dict(receipt, rule='independent_particle_projection_rejected',
                                 original_same_bank_rule=receipt['rule'],
                                 independent_particle_gate=cross, costs=costs)
    if not np.allclose(p, 1. / p.shape[-1], atol=0., rtol=0.):
        raise ValueError('uniform_refit requires exactly uniform empirical weights')
    reference = K.make_cfm_reference(state, target, cfg, round_index)
    reference.verify(target, cfg)
    bank = {key: jnp.asarray(target.arrays[key]) for key in ('x', 'target', 'p')}
    bank['reference_target'] = jnp.asarray(reference.arrays['reference_target'])
    proposed, logs = K._fit_weighted_cfm(state, bank, cfg, reference_actor=reference.actor)
    K.finite(proposed)
    x = target.arrays['x']; anchor = reference.arrays['anchor_noise']; probe = reference.arrays['probe']
    origin = reference.arrays['origin_actions']
    before_distance = weighted_energy(target.arrays['target'], p, K.endpoints(state['actor'], x, probe, cfg))
    attempts = []
    # Exact motion + energy-descent rule from kernels.fit_weighted_cfm; the
    # sole baseline exception is bypassing its uniform-target early no-op.
    for i in range(9):
        fraction = 2. ** (-i)
        actor = jax.tree_util.tree_map(lambda old, new: old + fraction * (new - old), state['actor'], proposed['actor'])
        after = K.endpoints(actor, x, anchor, cfg)
        rms = float(np.sqrt(np.mean((after - origin) ** 2, axis=(1, 2))).max())
        motion_ok = bool(np.isfinite(rms) and rms <= cfg.max_actor_rms)
        distance = weighted_energy(target.arrays['target'], p, K.endpoints(actor, x, probe, cfg)) if motion_ok else None
        energy = None if distance is None else float(distance.mean())
        descent = energy is not None and np.isfinite(energy) and energy < float(before_distance.mean()) - 1e-12
        attempts.append(dict(fraction=fraction, max_parent_rms=rms, energy_distance=energy,
                              motion_ok=motion_ok, energy_descent=bool(descent)))
        if motion_ok and descent:
            new = dict(proposed, actor=actor, actor_opt=proposed['actor_opt'] if i == 0 else K.c.adam_init(actor))
            if K.critic_hash(new) != K.critic_hash(state):
                raise AssertionError('Uniform CFM changed evaluators')
            reference.verify(target, cfg)
            return new, np.asarray(logs), dict(rule='uniform_refit_fixed_solve', attempts=attempts,
                reference_actor_hash=reference.actor_hash, reference_scope='whole_target_solve',
                reference_weight=cfg.cfm_reference_weight, fraction=fraction,
                energy_distance_before=float(before_distance.mean()), energy_distance_after=energy,
                costs=dict(proposed_steps=cfg.actor_steps, accepted_steps=cfg.actor_steps if i == 0 else 0,
                           partial_parameter_acceptances=int(i > 0)), safety_or_improvement_certificate=False)
    return state, np.asarray(logs), dict(rule='uniform_refit_motion_or_projection_rejected', attempts=attempts,
        reference_actor_hash=reference.actor_hash, reference_scope='whole_target_solve',
        costs=dict(proposed_steps=cfg.actor_steps, accepted_steps=0), safety_or_improvement_certificate=False)
