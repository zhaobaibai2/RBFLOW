"""Read existing run evidence; no JAX import, training, environment or mutation.

Usage: python -m toydrive.replay_audit --source runs/... --out runs/diagnostics/...
Outputs are new, never written inside an input run/checkpoint/evaluation seal.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from .replay_diagnostics import (describe, target_diagnostics, probability_diagnostics,
                                 paired_evaluations)
from .storage import write_json


def _read(path, manifest):
    path = Path(path); raw = path.read_bytes()
    manifest[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def _arrays(path, manifest):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    manifest[str(path)] = h.hexdigest()
    with np.load(path, allow_pickle=False) as f: return {k: f[k] for k in f.files}


def _outcome(trace):
    costs = trace.get('costs', {})
    if costs.get('partial_parameter_acceptances', 0): return 'partial_accept'
    if costs.get('accepted_steps', 0): return 'full_accept'
    if costs.get('proposed_steps', 0): return 'rejected'
    return 'no_op'


def _risk_windows(evaluation, manifest, expected_episodes):
    reports = []; predictions = []; actual = []; families = {}
    for path in sorted(evaluation.glob('episode_*/trajectory.npz')):
        d = _arrays(path, manifest)
        required = {'risk_predictions', 'risk_actual', 'risk_known'}
        if not required <= set(d):
            raise ValueError('Missing recorded Risk evidence in ' + str(path))
        meta = _read(path.parent / 'metadata.json', manifest)
        p = d['risk_predictions'][:, 0]; y = d['risk_actual']; k = d['risk_known'].astype(bool)
        row = probability_diagnostics(p, y, k)
        row.update(episode=path.parent.name, family=meta['scene']['family'])
        reports.append(row); predictions.append(p[k]); actual.append(y[k])
        families.setdefault(row['family'], []).append(len(reports)-1)
    if len(reports) != expected_episodes:
        raise ValueError('Saved Risk episode count differs from final evaluation denominator')
    def merged(ids):
        p = np.concatenate([predictions[i] for i in ids]); y = np.concatenate([actual[i] for i in ids])
        report = probability_diagnostics(p, y, np.ones(len(y), bool))
        vals = [reports[i]['brier'] for i in ids if reports[i]['brier'] is not None]
        report['equal_episode_mean_brier'] = float(np.mean(vals)) if vals else None
        report['episodes'] = len(ids)
        return report
    return dict(available=True, overall=merged(list(range(len(reports)))),
                by_family={f: merged(ids) for f, ids in families.items()}, episodes=reports,
                warning='Policy-dependent overlapping windows; not candidate-action calibration or independent samples')


def audit_job(job, manifest, include_windows=False):
    reg = _read(job/'registration.json', manifest); result = _read(job/'result.json', manifest)
    if result.get('status') != 'FINISHED_NOT_METHOD_CERTIFIED':
        raise ValueError('Only completed runs are compared: ' + str(job))
    final = _read(job/'final_evaluation/results.json', manifest)
    paired_evaluations(final, final)  # Validate uniqueness/completeness before any aggregation.
    history = _read(job/'learning_curve.json', manifest) if (job/'learning_curve.json').exists() else []
    outcomes = Counter(); steps = Counter(); rms = []; block_rows = []; round_rows = []
    for rd in sorted((job/'updates').glob('*')):
        if not (rd/'receipt.json').is_file(): continue
        receipt = _read(rd/'receipt.json', manifest)
        steps['critic_updates'] += receipt.get('critic_updates', 0)
        if 'actor_block_records' in receipt:
            records = receipt['actor_block_records']
            paths = [job/r['path'] for r in records]
            if any(not p.resolve().is_relative_to(job.resolve()) for p in paths):
                raise ValueError('Escaped actor block path')
        else:
            records = [receipt] if receipt.get('target') is not None else []
            paths = [rd] * len(records)
        for row, block_path in zip(records, paths):
            trace = row.get('optimizer', {}); txn = row.get('transaction', {})
            outcome = txn.get('outcome', _outcome(trace)); outcomes[outcome] += 1
            costs = trace.get('costs', {})
            for key in ('proposed_steps', 'accepted_steps', 'partial_parameter_acceptances'):
                steps[key] += int(costs.get(key, 0))
            if trace.get('total_max_parent_rms') is not None: rms.append(trace['total_max_parent_rms'])
            tp = block_path/'target.npz'
            stats = target_diagnostics(_arrays(tp, manifest), reg['algorithm']['risk_price']) if tp.exists() else None
            block_rows.append(dict(path=str(block_path.relative_to(job)), outcome=outcome,
                method_steps=row.get('method_steps', receipt.get('method_steps')), optimizer=trace,
                target=stats, projection=row.get('projection'),
                inference='legacy_outcome_from_trace' if not txn else 'recorded_actor_hash_change'))
        round_rows.append(dict(method_steps=receipt.get('method_steps'), replay=receipt.get('replay'),
                               exploration=receipt.get('exploration'), actor_credit=receipt.get('actor_credit')))
    if result.get('actor_blocks') is not None and sum(outcomes.values()) != result['actor_blocks']:
        raise ValueError('Actor receipt count differs from result; include predecessor outputs for a resumed job')
    before_after = None; monitor_note = None
    first = job/'initial_evaluation/results.json'
    monitors = [job/row['name']/'results.json' for row in history if row.get('name', '').startswith('monitor_')]
    if first.is_file() and monitors and monitors[-1].is_file():
        before_after = paired_evaluations(_read(monitors[-1], manifest), _read(first, manifest))
    else:
        monitor_note = 'Missing initial/matching last monitor evidence; no initial-to-final comparison inferred'
    return dict(seed=reg['seed'], method=reg['method'], result=result, learning_curve=history,
        actor_outcomes=dict(outcomes), optimizer_counts=dict(steps), total_parent_rms=describe(rms),
        actor_blocks=block_rows, collection_rounds=round_rows,
        last_monitor_minus_initial=before_after, monitor_note=monitor_note,
        risk_windows=_risk_windows(job/'final_evaluation', manifest, final['episodes']) if include_windows else
                    dict(available=False, reason='Use --risk-windows for streaming saved predictions'),
        final=final)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--risk-windows', action='store_true')
    args = parser.parse_args(argv)
    source, out = args.source.resolve(), args.out.resolve()
    runs = Path(__file__).resolve().parents[1]/'runs'
    if not source.is_dir() or not out.is_relative_to(runs.resolve()) or out.is_relative_to(source):
        raise ValueError('Use an existing input and a new sibling output under ToyDrive/runs')
    out.mkdir(parents=True, exist_ok=False)
    manifest = {}; jobs = []; errors = []
    paths = [source] if (source/'registration.json').is_file() else sorted(p.parent for p in source.glob('*/*/registration.json'))
    if not paths: raise ValueError('No run registrations found')
    for job in paths:
        try:
            report = audit_job(job, manifest, args.risk_windows); jobs.append(report)
            write_json(out/f"{report['seed']}_{report['method']}.json", report)
        except Exception as exc:
            errors.append(dict(job=str(job), error=f'{type(exc).__name__}: {exc}'))
    index = {}
    for j in jobs:
        key = (j['seed'], j['method'])
        if key in index: raise ValueError('Duplicate seed/method job')
        index[key] = j
    pairs = []; missing = []
    for seed in sorted({j['seed'] for j in jobs}):
        for other in ('no_risk_cfm', 'uniform_refit_cfm', 'frozen_target_cfm'):
            if (seed, 'full_cfm') not in index or (seed, other) not in index:
                missing.append(dict(seed=seed, comparison='full_cfm-minus-'+other)); continue
            try:
                pair = paired_evaluations(index[seed, 'full_cfm']['final'], index[seed, other]['final'])
                pairs.append(dict(seed=seed, comparison='full_cfm-minus-'+other, **pair))
            except ValueError as exc: errors.append(dict(seed=seed, comparison=other, error=str(exc)))
    write_json(out/'summary.json', dict(schema='replay-audit-v2', source=str(source), jobs=len(jobs),
        comparisons=pairs, missing_comparisons=missing, errors=errors,
        environment_steps=0, optimizer_steps=0, inputs_modified=False,
        inference='Descriptive within-seed pairing only; no pooled-window or three-seed stability certificate'))
    write_json(out/'input_sha256.json', manifest)
    return 1 if errors or missing else 0


if __name__ == '__main__': raise SystemExit(main())
