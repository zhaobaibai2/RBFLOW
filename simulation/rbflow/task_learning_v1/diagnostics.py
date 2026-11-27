"""Time-matched target, actor and frozen-trajectory Risk evidence."""
from functools import lru_cache
import numpy as np
from toydrive.storage import save_npz, write_json, save_state


@lru_cache(maxsize=1)
def scorer():
    import jax
    from toydrive import kernels as K
    def score(state, x, actions, cfg):
        _, mean, _ = K.a.risk_components(state['risk'], state['prior'], x,
            actions, cfg, state['risk_calibration'])
        return K.c.q_score(state['q'], x, actions), mean, K.a.priority_from_curve(mean, cfg)
    return jax.jit(score, static_argnames=('cfg',))


def score_actions(state, x, actions, cfg):
    return tuple(np.asarray(v) for v in scorer()(state, x, actions, cfg))


def block_evidence(before, after, target_c, target_d, cfg, directory):
    """Same candidate bank; all pre/post actions scored by this block's critic."""
    import jax
    from toydrive import kernels as K
    c, d = target_c.arrays, target_d.arrays
    for key in ('x', 'noise', 'target', 'q', 'mean', 'std'):
        if not np.array_equal(c[key], d[key]):
            raise AssertionError('Counterfactual targets do not share candidate bank: ' + key)
    x = c['x']; n = cfg.particles
    xx = np.broadcast_to(x[:, None], (len(x), n, cfg.obs_dim))
    key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 71309), target_c.round_index)
    noise = np.asarray(jax.random.normal(key, c['noise'].shape))
    pre = K.endpoints(before['actor'], x, noise, cfg)
    post = K.endpoints(after['actor'], x, noise, cfg)
    q0, r0, p0 = score_actions(before, xx, pre, cfg)
    q1, r1, p1 = score_actions(before, xx, post, cfg)
    dp = d['p'] - c['p']; risk = d['risk_priority_mean']
    save_npz(directory / 'risk_effect.npz', p_q_only=c['p'], p_mean_risk=d['p'],
        q=c['q'], risk_priority=risk, probe_noise=noise, actions_before=pre,
        actions_after=post, q_before=q0, q_after=q1,
        risk_curve_before=r0, risk_curve_after=r1,
        risk_priority_before=p0, risk_priority_after=p1)
    # Retain the historical evaluator and reference, not a later final critic.
    save_state(directory / 'reference_state.npz', before,
               dict(schema='task-learning-block-reference-v1', block=target_c.round_index))
    save_state(directory / 'actor_after.npz', {'actor': after['actor']}, dict(block=target_c.round_index))
    result = dict(block=target_c.round_index, frozen_critic_hash=K.critic_hash(before),
        reference_actor_hash=K.c.digest(before['actor']), actor_after_hash=K.c.digest(after['actor']),
        target_weight_total_variation=float(np.abs(dp).sum(axis=1).mean() / 2),
        target_delta_q=float(np.sum(dp * c['q'], axis=1).mean()),
        target_delta_risk_priority=float(np.sum(dp * risk, axis=1).mean()),
        target_delta_terminal_risk=float(np.sum(dp * d['mean'], axis=1).mean()),
        actor_delta_q=float((q1 - q0).mean()),
        actor_delta_risk_priority=float((p1 - p0).mean()),
        actor_delta_terminal_risk=float((r1[..., -1] - r0[..., -1]).mean()),
        actor_action_rms=float(np.sqrt(np.mean((post - pre) ** 2))),
        scope='descriptive independent-noise probe under same block evaluator; no acceptance gate')
    write_json(directory / 'risk_effect.json', result)
    return result


def recovery(trace, dt):
    scene = trace['scene']; infos = trace['infos']
    actors = scene['actors']
    # Registered speed-profile endpoints define the end of the scripted recovery.
    end_s = max((a['speed_profile'][-1][0] for a in actors), default=0.)
    start = min(len(infos), int(np.ceil(end_s / dt)))
    observed = start < len(infos)
    before_progress = trace['frames'][start]['progress']
    delta = float(infos[-1]['route_completion'] - before_progress) if observed else 0.
    relevant = scene['family'] in ('yield_recover', 'follow_brake')
    return dict(relevant=relevant, scripted_recovery_end_s=float(end_s),
        post_recovery_observed=bool(observed),
        post_recovery_steps=max(0, len(infos) - start),
        post_recovery_route_progress=delta,
        resumed_route_advance=bool(relevant and observed and delta >= .02),
        recovery_and_safe_completion=bool(relevant and observed and delta >= .02
            and infos[-1]['safe_terminal']),
        criterion='>=0.02 route progress after NPC profile end; speed alone is not completion')


def trajectory_evidence(state, cfg, trace, directory):
    from toydrive import kernels as K
    x, actions = trace['data']['x'], trace['data']['action']
    parts = []
    # Pad the final chunk to keep one compiled scoring shape for every episode.
    for start in range(0, len(x), 128):
        length = min(128, len(x) - start)
        xx = np.pad(x[start:start + length], ((0, 128 - length), (0, 0)), mode='edge')
        aa = np.pad(actions[start:start + length], ((0, 128 - length), (0, 0)), mode='edge')
        parts.append(tuple(v[:length] for v in score_actions(state, xx, aa, cfg)))
    q, curve, priority = (np.concatenate([p[i] for p in parts]) for i in range(3))
    events = np.asarray([i['unsafe'] for i in trace['infos']], bool)
    event_ids = np.flatnonzero(events); event_step = int(event_ids[0]) if len(event_ids) else None
    safe_terminal = bool(trace['infos'][-1]['safe_terminal'])
    windows = []
    for start in range(0, len(x), cfg.horizon):
        observed = min(cfg.horizon, len(x) - start)
        event = bool(events[start:start + observed].any())
        complete = event or observed == cfg.horizon or safe_terminal
        windows.append(dict(start_step=start, observed_steps=observed,
            event_within_horizon=event, fully_labelled=complete,
            predicted_terminal_risk=float(curve[start, -1]),
            category='pre_event' if event else 'survived_horizon' if complete else 'censored'))
    save_npz(directory / 'risk_predictions.npz', q=q, mean_cumulative_risk=curve,
             mean_risk_priority=priority, event=events)
    result = dict(episode_unit=True, overlapping_windows_are_not_independent=True,
        nonoverlapping_windows=windows, event_step=event_step,
        event_time_s=None if event_step is None else (event_step + 1) * .05,
        actor_hash=K.c.digest(state['actor']), critic_hash=K.critic_hash(state),
        difficulty=trace['scene']['difficulty'], family=trace['scene']['family'],
        recovery=recovery(trace, .05),
        interpretation='executed action followed by this same frozen raw policy; predictions retain time-matched model')
    write_json(directory / 'risk_analysis.json', result)
    return result
