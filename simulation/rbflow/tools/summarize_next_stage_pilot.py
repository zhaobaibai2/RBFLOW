"""Summarize one completed next-stage pilot from its sealed evaluation rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


SEEDS = (8107, 8209, 8311)
GROUPS = ('P0', 'P1', 'P2')
METRICS = ('safe_success', 'collision', 'offroad', 'unsafe', 'timeout',
           'return', 'route_completion', 'net_route_completion',
           'brake_fraction', 'mean_speed_mps', 'steps')
PAIRS = (('P1', 'P0'), ('P1', 'P2'), ('P0', 'base'),
         ('P1', 'base'), ('P2', 'base'))


def read(path):
    return json.loads(Path(path).read_text())


def rows(path, expected):
    data = read(path)
    if data['status'] != 'EVALUATION_COMPLETE_NOT_METHOD_CERTIFICATION' or data['episodes'] != expected:
        raise ValueError(f'Incomplete evaluation: {path}')
    keyed = {}
    for row in data['rows']:
        key = (row['family'], row['scene_seed'])
        if key in keyed:
            raise ValueError(f'Duplicate evaluation scene {key}: {path}')
        keyed[key] = row
    if len(keyed) != expected:
        raise ValueError(f'Evaluation row count mismatch: {path}')
    return keyed, [row['family'] + ':' + str(row['scene_seed']) for row in data['rows']]


def means(records):
    records = list(records)
    return {metric: statistics.fmean(float(row[metric]) for row in records)
            for metric in METRICS}


def pair(records, left, right):
    result = {'scenes': len(records)}
    for metric in METRICS:
        diffs = [float(row[left][metric]) - float(row[right][metric]) for row in records]
        result[metric] = statistics.fmean(diffs)
        if metric in ('safe_success', 'collision', 'offroad', 'unsafe', 'timeout'):
            result[metric + '_positive_count'] = sum(d > 0 for d in diffs)
            result[metric + '_negative_count'] = sum(d < 0 for d in diffs)
            result[metric + '_equal_count'] = sum(d == 0 for d in diffs)
    return result


def summarize(root, out):
    root = Path(root)
    out = Path(out)
    pilot_result = read(root / 'result.json')
    if pilot_result['status'] != 'COMPLETE' or pilot_result['jobs'] != 9 \
            or pilot_result['driving_improvement_certified'] is not False \
            or not 0 < pilot_result['attempted_environment_steps'] <= 814800:
        raise ValueError('Pilot completion result differs from registered nine-job run')
    ledger = read(root / 'budget_ledger.json')
    if not ledger['exact'] or ledger['attempted_environment_steps_lower'] != pilot_result['attempted_environment_steps'] \
            or ledger['attempted_environment_steps_upper'] != pilot_result['attempted_environment_steps'] \
            or ledger['max_environment_steps'] != 814800:
        raise ValueError('Pilot attempted-step ledger is not exact and within registration')
    matrix = read(root / 'matrix.json')
    if {(r['seed'], r['group']) for r in matrix} != {(s, g) for s in SEEDS for g in GROUPS} \
            or len(matrix) != 9 or any(r['exit_code'] for r in matrix):
        raise ValueError('Pilot matrix is not nine successful registered jobs')

    records = []
    jobs = {}
    mid = {}
    final_prefix16 = {}
    base = {}
    for seed in SEEDS:
        base_rows, base_order = rows(root / str(seed) / 'P0' / 'initial_evaluation' / 'results.json', 64)
        base[seed] = means(base_rows.values())
        arms = {}
        for group in GROUPS:
            job = root / str(seed) / group
            result = read(job / 'result.json')
            final_rows, final_order = rows(job / 'final_evaluation' / 'results.json', 64)
            monitor_rows, monitor_order = rows(job / 'monitor_25000' / 'results.json', 16)
            if set(final_rows) != set(base_rows) or final_order != base_order \
                    or monitor_order != final_order[:16] or not set(monitor_rows).issubset(final_rows):
                raise ValueError(f'Evaluation scene pairing/prefix mismatch: {job}')
            changed = sum(int(block['transaction']['actor_changed'])
                          for receipt in (job / 'updates').glob('*/receipt.json')
                          for block in read(receipt)['actor_block_records'])
            if result['method_steps'] != 50000 or result['actor_blocks'] != 32 \
                    or changed != 32 or result['critic_updates'] != 15552 \
                    or result['pretrain_completed'] != (0 if group == 'P0' else 3072) \
                    or result['tail_completed'] != (3072 if group == 'P0' else 0):
                raise ValueError(f'Pilot training/update counters differ: {job}')
            jobs[f'{seed}_{group}'] = dict(method_steps=50000,
                evaluation_steps=result['evaluation_steps'], actor_blocks=32,
                changed_actor_blocks=changed, critic_updates=15552,
                critic_pretrain=result['pretrain_completed'], critic_tail=result['tail_completed'],
                final_checkpoint=result['final_checkpoint'], final_policy_identity=result['final_policy_identity'])
            mid[f'{seed}_{group}'] = means(monitor_rows.values())
            final_prefix16[f'{seed}_{group}'] = means(final_rows[key] for key in monitor_rows)
            arms[group] = final_rows
        for key in base_rows:
            records.append(dict(seed=seed, family=key[0], scene_seed=key[1],
                                base=base_rows[key], **{group: arms[group][key] for group in GROUPS}))

    flat = []
    for row in records:
        item = {k: row[k] for k in ('seed', 'family', 'scene_seed')}
        for group in ('base',) + GROUPS:
            item.update({group + '_' + metric: int(row[group][metric]) if isinstance(row[group][metric], bool)
                         else row[group][metric] for metric in METRICS})
        flat.append(item)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'paired_final.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=flat[0].keys(), lineterminator='\n')
        writer.writeheader(); writer.writerows(flat)
    summary = dict(status='DEVELOPMENT_PILOT_ANALYSIS', source=str(root),
        attempted_environment_steps=pilot_result['attempted_environment_steps'], scenes_per_seed=64, total_scene_keys=192,
        mid_scenes_per_seed=16, mid_is_final_prefix=True, jobs=jobs,
        baseline_by_seed=base, monitor_by_seed_group=mid,
        final_prefix16_by_seed_group=final_prefix16,
        final_by_seed_group={f'{seed}_{group}': means([r[group] for r in records if r['seed'] == seed])
                             for seed in SEEDS for group in GROUPS},
        final_pooled={group: means([r[group] for r in records]) for group in ('base',) + GROUPS},
        paired_by_seed={f'{seed}_{left}_minus_{right}': pair([r for r in records if r['seed'] == seed], left, right)
                        for seed in SEEDS for left, right in PAIRS},
        paired_pooled={left + '_minus_' + right: pair(records, left, right) for left, right in PAIRS},
        paired_by_family={family: {left + '_minus_' + right:
            pair([r for r in records if r['family'] == family], left, right)
            for left, right in PAIRS} for family in sorted({r['family'] for r in records})},
        interpretation='Paired on (seed,family,scene_seed); methods follow distinct trajectories. '
                       'Monitor 16 is a prefix of final 64 and is not an extra independent sample.')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run, args.out)
    print(json.dumps({'status': result['status'], 'scene_keys': result['total_scene_keys'],
                      'attempted_environment_steps': result['attempted_environment_steps']}))


if __name__ == '__main__':
    main()
