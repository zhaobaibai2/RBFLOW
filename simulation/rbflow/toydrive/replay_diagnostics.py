"""Descriptive diagnostics only: never used to accept an actor or select data."""
import numpy as np


def describe(values):
    a = np.asarray(values, dtype=float).reshape(-1)
    if not len(a):
        return dict(count=0, mean=None, min=None, max=None, p10=None, p50=None, p90=None)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite diagnostic input')
    return dict(count=len(a), mean=float(a.mean()), min=float(a.min()), max=float(a.max()),
                **{f'p{q}': float(np.percentile(a, q)) for q in (10, 50, 90)})


def target_diagnostics(bank, risk_price):
    p, q, risk = (np.asarray(bank[k], float) for k in ('p', 'q', 'risk_priority'))
    if (p.ndim != 2 or p.shape != q.shape or q.shape != risk.shape or not p.size
            or not all(np.isfinite(v).all() for v in (p, q, risk))
            or np.any(p < 0) or not np.allclose(p.sum(-1), 1., atol=1e-6)):
        raise ValueError('Invalid target diagnostic bank')
    qr = np.ptp(q, axis=-1); rr = risk_price * np.ptp(risk, axis=-1)
    ratio_known = qr > 1e-8
    return dict(scope='frozen_training_target; predicted_not_realized',
        parents=len(p), particles=p.shape[1], temperature=float(bank['temperature']),
        q_action_range=describe(qr), priced_risk_action_range=describe(rr),
        priced_risk_to_q_range=describe(rr[ratio_known] / qr[ratio_known]),
        zero_q_range_parents=int((~ratio_known).sum()),
        entropy=describe(-(p * np.log(np.maximum(p, 1e-300))).sum(-1)),
        effective_candidates=describe(1. / (p * p).sum(-1)),
        tv_from_uniform=describe(.5 * np.abs(p - 1. / p.shape[1]).sum(-1)),
        empirical_kl=describe(bank['empirical_kl']),
        predicted_utility_gain=describe(bank['predicted_utility_gain']),
        weighted_q_change=describe(((p - 1. / p.shape[1]) * q).sum(-1)),
        weighted_risk_priority_change=describe(((p - 1. / p.shape[1]) * risk).sum(-1)))


def actor_transaction(trace, actor_before, actor_after):
    """Separate attempts, full accepts, partial accepts, rejections and no-ops."""
    costs = trace.get('costs', {})
    changed = actor_before != actor_after
    proposed = int(costs.get('proposed_steps', 0))
    fraction = trace.get('fraction')
    if changed:
        outcome = 'partial_accept' if (fraction is not None and fraction < 1.) or costs.get('partial_parameter_acceptances', 0) else 'full_accept'
    else:
        outcome = 'rejected' if proposed else 'no_op'
    return dict(outcome=outcome, actor_changed=changed, actor_before=actor_before,
        actor_after=actor_after, proposed_gradient_steps=proposed,
        full_accepted_gradient_steps=int(costs.get('accepted_steps', 0)),
        partial_parameter_acceptances=int(outcome == 'partial_accept'),
        fraction=fraction, rule=trace.get('rule'),
        total_max_parent_rms=trace.get('total_max_parent_rms'))


def projection_diagnostics(before, after, target, cfg, block):
    """Independent NOISE on TRAIN states, not an unseen-state DEV certificate.

    A separate deterministic stream leaves actor/replay RNG untouched. These
    values are recorded after the unchanged acceptance rule has already run.
    """
    import jax
    from . import kernels as K
    from .learning import weighted_energy
    x = target.arrays['x']; p = target.arrays['p']
    key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 529901), block)
    noise = np.asarray(jax.random.normal(key, (len(x), 32, 2)))
    old = K.endpoints(before['actor'], x, noise, cfg)
    new = K.endpoints(after['actor'], x, noise, cfg)
    e0 = weighted_energy(target.arrays['target'], p, old)
    e1 = weighted_energy(target.arrays['target'], p, new)
    return dict(scope='independent_noise_on_training_target_states', used_for_acceptance=False,
        noise_hash=K.c.digest(noise), energy_before=describe(e0), energy_after=describe(e1),
        energy_change=describe(e1 - e0), parent_rms=describe(np.sqrt(np.mean((new - old)**2, axis=(1, 2)))),
        brake_probability_before=float((old[..., 1] < 0).mean()),
        brake_probability_after=float((new[..., 1] < 0).mean()))


def probability_diagnostics(prediction, actual, known):
    """No fitted-on-evaluation constant or independent-window uncertainty claim."""
    p = np.asarray(prediction, float); y = np.asarray(actual); k = np.asarray(known, bool)
    if p.shape != y.shape or y.shape != k.shape or not np.isfinite(p).all():
        raise ValueError('Invalid probability diagnostic shapes/values')
    if np.any((p < -1e-6) | (p > 1.000001)) or not np.isin(y, (0, 1)).all():
        raise ValueError('Probability diagnostics take mean CDF, not conservative U')
    p = p[k]; y = y[k].astype(bool)
    result = dict(known=int(len(p)), positive=int(y.sum()), negative=int((~y).sum()),
        brier=float(np.mean((p-y)**2)) if len(p) else None,
        always_zero_brier=float(y.mean()) if len(p) else None,
        mean_prediction_positive=float(p[y].mean()) if y.any() else None,
        mean_prediction_negative=float(p[~y].mean()) if (~y).any() else None,
        scope='descriptive; correlated_windows_or_branches; no_calibration_certificate')
    ids = np.minimum((np.clip(p, 0, 1) * 10).astype(int), 9)
    result['reliability_bins'] = [dict(lower=i/10, upper=(i+1)/10, count=int((ids == i).sum()),
        predicted=float(p[ids == i].mean()) if (ids == i).any() else None,
        observed=float(y[ids == i].mean()) if (ids == i).any() else None) for i in range(10)]
    return result


def paired_evaluations(left, right):
    """Exact scene pairing; no silent intersection of mismatched evaluations."""
    def index(result):
        rows = result['rows']; mapping = {(r['family'], int(r['scene_seed'])): r for r in rows}
        if len(mapping) != len(rows) or result.get('episodes', len(rows)) != len(rows) or not rows:
            raise ValueError('Duplicate, empty or incomplete evaluation scene list')
        return mapping
    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError('Evaluation scene sets differ; do not pair by position or intersect')
    def metrics(keys):
        result = dict(episodes=len(keys))
        for name in ('safe_success', 'collision', 'offroad', 'timeout', 'return'):
            if not all(name in a[k] and name in b[k] for k in keys):
                raise ValueError('Missing paired metric ' + name)
            av = np.asarray([a[k][name] for k in keys], float)
            bv = np.asarray([b[k][name] for k in keys], float)
            if not np.isfinite(av).all() or not np.isfinite(bv).all():
                raise ValueError('Nonfinite paired metric ' + name)
            result[name] = dict(left_mean=float(av.mean()), right_mean=float(bv.mean()),
                mean_difference=float((av-bv).mean()), left_greater=int((av>bv).sum()),
                right_greater=int((bv>av).sum()), equal=int((av==bv).sum()))
        # Count the union from each scenario, never add marginal accident rates.
        au = np.asarray([bool(a[k]['collision'] or a[k]['offroad']) for k in keys])
        bu = np.asarray([bool(b[k]['collision'] or b[k]['offroad']) for k in keys])
        result['unsafe'] = dict(left_count=int(au.sum()), right_count=int(bu.sum()),
                               mean_difference=float(au.mean()-bu.mean()))
        return result
    keys = sorted(a)
    return dict(scope='paired_scenes_for_this_training_seed; descriptive_not_seed_generalization',
        overall=metrics(keys), by_family={f: metrics([k for k in keys if k[0] == f]) for f in sorted({k[0] for k in keys})})
