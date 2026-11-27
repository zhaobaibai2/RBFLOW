"""Small numerical/data helpers for policy-versioned evaluator alignment.

No simulator, network, or optimizer is created on import. All probabilities are
empirical quantities; no function here certifies real-world safety.
"""
from dataclasses import dataclass
import numpy as np


def temperature_target(scores, kl_budget, temperature_floor):
    """One shared temperature, mean KL to equally weighted Raw particles.

    Select the smallest eta >= floor with mean KL <= budget. The floor is a
    deliberate entropy penalty: this is NOT the unconstrained dual optimum when
    that bound is active. Never amplify arbitrarily small score differences to
    force consumption of the KL budget. Finite float64 inputs are required.
    """
    s = np.asarray(scores, np.float64)
    if s.ndim != 2 or not all(s.shape) or not np.isfinite(s).all():
        raise ValueError('Expected finite nonempty [parent,candidate] scores')
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError('KL budget must be finite and nonnegative')
    if not np.isfinite(temperature_floor) or temperature_floor <= 0:
        raise ValueError('A strictly positive temperature floor is required')
    shifted = s - s.max(axis=1, keepdims=True)
    if not np.isfinite(shifted).all():
        raise FloatingPointError('Score range overflow')
    n = s.shape[1]

    def at(eta):
        logits = shifted / eta
        w = np.exp(logits)
        p = w / w.sum(axis=1, keepdims=True)
        kl = np.sum(p * (np.log(np.maximum(p, np.finfo(float).tiny)) + np.log(n)), axis=1)
        return p, np.maximum(kl, 0.)

    if kl_budget == 0 or np.all(shifted == 0):
        p = np.full_like(s, 1. / n)
        eta = None
        kl = np.zeros(len(s))
        status = 'zero_budget' if kl_budget == 0 else 'constant_scores'
    else:
        low = high = float(temperature_floor)
        p, kl = at(high)
        status = 'temperature_floor'
        if kl.mean() > kl_budget:
            for _ in range(1024):
                high *= 2.
                if not np.isfinite(high):
                    raise FloatingPointError('Cannot bracket the KL temperature')
                p, kl = at(high)
                if kl.mean() <= kl_budget:
                    break
            else:
                raise RuntimeError('KL temperature did not bracket')
            for _ in range(80):
                middle = low + (high - low) / 2.
                pp, kk = at(middle)
                if kk.mean() > kl_budget:
                    low = middle
                else:
                    high, p, kl = middle, pp, kk
            status = 'kl_boundary'
        eta = high
    # Centered arithmetic avoids a large state-only value offset in this check.
    gain = np.sum((p - 1. / n) * shifted, axis=1)
    tolerance = 1e-10 * max(1., float(np.abs(shifted).max()))
    if kl.mean() > kl_budget + 1e-10 or gain.mean() < -tolerance:
        raise FloatingPointError('Empirical target feasibility/utility check failed')
    return p, dict(temperature=eta, status=status, mean_kl=float(kl.mean()),
                  max_parent_kl=float(kl.max()), kl_budget=float(kl_budget),
                  temperature_floor=float(temperature_floor),
                  predicted_utility_gain=float(gain.mean()),
                  effective_candidates=float(np.mean(1. / np.sum(p * p, axis=1))),
                  safety_certificate=False)


def weighted_energy(support, weights, samples):
    """Empirical energy distance, not a matched-noise endpoint error or W2."""
    a, p, b = map(lambda v: np.asarray(v, np.float64), (support, weights, samples))
    if a.ndim != 3 or b.ndim != 3 or p.shape != a.shape[:2] or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[2]:
        raise ValueError('Invalid distribution diagnostic shapes')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1):
        raise ValueError('Invalid support/probabilities')
    result = []
    for aa, pp, bb in zip(a, p, b):
        cross = np.linalg.norm(aa[:, None] - bb[None], axis=-1)
        within_a = np.linalg.norm(aa[:, None] - aa[None], axis=-1)
        within_b = np.linalg.norm(bb[:, None] - bb[None], axis=-1)
        result.append(max(0., 2 * np.sum(pp * cross.mean(1)) - pp @ within_a @ pp - within_b.mean()))
    return np.asarray(result)


def choose_parent(observations, native_dim, slots, rng, challenge=False):
    """Challenge eligibility uses only PRESENT detected-object slots.

    No event, future reward, future action or collision outcome is consulted.
    Challenge fallback remains challenge-tagged, not relabelled natural.
    """
    x = np.asarray(observations)
    if x.ndim != 2 or not len(x) or x.shape[1] < native_dim + 9 * slots + 1:
        raise ValueError('Observation contract does not match parent sampler')
    eligible = np.arange(len(x))
    if challenge:
        neighbors = x[:, native_dim:native_dim + 9 * slots].reshape(len(x), slots, 9)
        present = neighbors[..., 0] > .5
        forward = 50. * neighbors[..., 1]
        lateral = 50. * neighbors[..., 2]
        relative_speed = 20. * neighbors[..., 3]
        close = present & (forward > -5.) & (forward < 25.) & (np.abs(lateral) < 8.)
        closing = present & (forward > 0.) & (relative_speed < -.5) & (forward / np.maximum(-relative_speed, .5) < 4.) & (np.abs(lateral) < 8.)
        eligible = np.flatnonzero((close | closing).any(axis=1))
    found = bool(len(eligible))
    if not found:
        eligible = np.arange(len(x))
    return int(rng.choice(eligible)), found


def occupancy_windows(trace, horizon, count, rng):
    """A fixed number of uniformly sampled windows per Raw trajectory.

    Padding is masked. All windows from one trajectory share its bootstrap
    membership. Short administratively censored tails are never labelled safe.
    """
    from .labels import branch_labels
    n = len(trace['actions'])
    if n < 1 or count < 1:
        raise ValueError('Positive trajectory/window count required')
    ages = np.sort(rng.choice(n, min(n, count), replace=False))
    ids = np.pad(ages, (0, count - len(ages)), mode='edge')
    labels = [branch_labels(trace['rewards'][t:], trace['events'][t:],
              trace['terminated'], trace['truncated'], trace['infos'][-1]['arrive_dest'],
              horizon, 1., None) for t in ids]
    result = dict(x=np.asarray(trace['observations'])[ids], actions=np.asarray(trace['actions'])[ids],
                  valid=np.arange(count) < len(ages), age=ids)
    for key in ('has_event', 'event_time', 'observed', 'cdf_known'):
        result[key] = np.asarray([v[key] for v in labels])
    return result


@dataclass
class EvaluatorPool:
    """Only labels from one continuation actor AND one frozen Q-tail teacher.

    Repeated continuations retain the original parent bootstrap weights. No FIFO
    across actor versions; callers create a fresh pool after an actor change.
    """
    actor_hash: str
    tail_hash: str
    arrays: dict | None = None
    auxiliary: dict | None = None

    def add(self, batch):
        if batch.actor_hash != self.actor_hash or batch.tail_hash != self.tail_hash:
            raise ValueError('Cannot pool different continuation/tail-teacher versions')
        b = batch.arrays
        keys = list(zip(b['group_id'].tolist(), b['repeat_index'].tolist()))
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate branch rows in incoming batch')
        if self.arrays is not None:
            old = set(zip(self.arrays['group_id'].tolist(), self.arrays['repeat_index'].tolist()))
            if old.intersection(keys):
                raise ValueError('A branch was inserted twice into the evaluator pool')
        self.arrays = self._join(self.arrays, b)
        if batch.auxiliary is not None:
            self.auxiliary = self._join(self.auxiliary, batch.auxiliary)

    @staticmethod
    def _join(previous, incoming):
        n = len(incoming['x'])
        if not n or any(len(v) != n for v in incoming.values()):
            raise ValueError('Inconsistent or empty pool arrays')
        if previous is not None and set(previous) != set(incoming):
            raise ValueError('Evaluator data schema changed')
        return {k: np.asarray(v).copy() if previous is None else np.concatenate((previous[k], v))
                for k, v in incoming.items()}

    @property
    def parents(self):
        return 0 if self.arrays is None else len(np.unique(self.arrays['group_id']))

    def batch(self, round_index):
        from .kernels import Batch
        if self.arrays is None:
            raise ValueError('Empty evaluator pool')
        return Batch(self.arrays, self.actor_hash, round_index, self.tail_hash, self.auxiliary)

    def baseline(self):
        """All natural parents, Raw half only, frozen BEFORE held-out collection."""
        b = self.arrays
        if b is None:
            raise ValueError('Cannot calibrate a baseline on no training data')
        natural = b['sampling_kind'] == 0
        half = b['actions'].shape[1] // 2
        known = b['cdf_known'][natural, :half]
        y = b['has_event'][natural, :half, None] & (np.arange(1, known.shape[-1] + 1) >= b['event_time'][natural, :half, None])
        count = known.sum(axis=(0, 1))
        if np.any(count == 0):
            raise ValueError('Natural training Raw labels cannot establish all-bin baseline')
        prevalence = (y * known).sum(axis=(0, 1)) / count
        return dict(curve=prevalence.tolist(), known_per_bin=count.tolist(),
                    parents=int(len(np.unique(b['group_id'][natural]))),
                    source='cumulative_natural_training_parents_raw_actions_only',
                    actor_hash=self.actor_hash, tail_hash=self.tail_hash)


def curve_diagnostics(batch, mean, baseline):
    """Time/CDF and mean-risk-utility diagnostics; never labels ensemble std.

    Repeats are averaged within a parent/action. Natural and challenge summaries
    remain separate. Terminal pair admission thresholds are NOT relaxed here.
    """
    b = batch.arrays
    pred = np.asarray(mean, float)
    known = np.asarray(b['cdf_known'], bool)
    if pred.shape != known.shape:
        raise ValueError('Risk curve shape mismatch')
    y = b['has_event'][..., None] & (np.arange(1, pred.shape[-1] + 1) >= b['event_time'][..., None])
    group = b.get('group_id', np.arange(len(pred)))
    kind = b.get('sampling_kind', np.zeros(len(pred), int))
    reference = np.asarray(baseline['curve'], float)
    output = {}
    for name, mask in (('natural', kind == 0), ('challenge', kind == 1)):
        if not mask.any():
            continue
        k = known[mask]; error = pred[mask] - y[mask]
        half = pred.shape[1] // 2
        raw_known = k[:, :half]
        raw_error = error[:, :half]
        base_error = y[mask, :half] - reference
        brier = float(np.sum(raw_error**2 * raw_known) / max(int(raw_known.sum()), 1))
        constant = float(np.sum(base_error**2 * raw_known) / max(int(raw_known.sum()), 1))
        terminal_known = raw_known[..., -1]
        tb = float(np.sum(raw_error[..., -1]**2 * terminal_known) / max(int(terminal_known.sum()), 1))
        cb = float(np.sum(base_error[..., -1]**2 * terminal_known) / max(int(terminal_known.sum()), 1))
        pairs = 0; parents = set(); utility_error = []; utility_truth = []; utility_order = []
        for gid in np.unique(group[mask]):
            select = mask & (group == gid)
            # A repeated outcome is only compared where EVERY repeat is known.
            kk = known[select].all(axis=0)
            truth = y[select].mean(axis=0); prediction = pred[select].mean(axis=0)
            informative = False
            for j in range(pred.shape[1]):
                for i in range(j):
                    common = kk[i] & kk[j]
                    if np.any(common & (np.abs(truth[i] - truth[j]) > 1e-8)):
                        pairs += 1; informative = True
                    if common.all():
                        d = float((truth[i, -1] - truth[j, -1]) + (truth[i] - truth[j]).mean())
                        dp = float((prediction[i, -1] - prediction[j, -1]) + (prediction[i] - prediction[j]).mean())
                        utility_error.append((dp - d)**2); utility_truth.append(d**2)
                        if abs(d) > 1e-8:
                            utility_order.append(dp * d > 0)
            if informative:
                parents.add(int(gid))
        output[name] = dict(parents=int(len(np.unique(group[mask]))),
            integrated_raw_brier=brier, integrated_raw_constant_brier=constant,
            integrated_raw_skill=1 - brier / constant if constant > 1e-12 else None,
            terminal_raw_brier=tb, terminal_raw_constant_brier=cb,
            terminal_raw_skill=1 - tb / cb if cb > 1e-12 else None,
            informative_cdf_pairs=pairs, informative_cdf_parents=len(parents),
            mean_utility_pair_accuracy=float(np.mean(utility_order)) if utility_order else None,
            mean_utility_difference_rmse=float(np.sqrt(np.mean(utility_error))) if utility_error else None,
            mean_utility_relative_rmse=float(np.sqrt(sum(utility_error) / sum(utility_truth))) if sum(utility_truth) > 1e-12 else None,
            repeats_are_not_independent_parents=True,
            challenge_skill_is_distribution_shift_diagnostic_only=name == 'challenge')
    return output


def masked_cdf_contrast(error, known, weights, xp=np):
    """Known-action centering, shared NumPy/JAX algebra without pair matrices."""
    known = xp.asarray(known, dtype=error.dtype)[:, :, None, :]
    count = known.sum(axis=1, keepdims=True)
    center = (error * known).sum(axis=1, keepdims=True) / xp.maximum(count, 1.)
    per_bin = (xp.square(error - center) * known).sum(axis=1) / xp.maximum(count[:, 0], 1.)
    valid = count[:, 0] >= 2
    per = (per_bin * valid).sum(-1) / xp.maximum(valid.sum(-1), 1.)
    w = weights * valid.any(-1)
    counts = w.sum(0)
    per_head = (per * w).sum(0) / xp.maximum(counts, 1.)
    return xp.where(counts > 0, per_head, 0.).sum() / xp.maximum((counts > 0).sum(), 1.)
