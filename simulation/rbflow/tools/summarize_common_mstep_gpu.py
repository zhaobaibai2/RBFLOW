"""Matched GPU MMD/score-alignment results, with all fixed parents retained."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


BANKS = ('fit', 'same_state_independent_noise', 'heldout_scenes')
GROUPS = ('all', 'violates_mean_necessary_bound', 'not_excluded_by_mean_necessary_bound')


def read(path):
    return json.loads(path.read_text())


def csv_write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(mmd, aligned, out):
    if out.exists():
        raise FileExistsError(out)
    runs = dict(mmd=mmd, aligned=aligned)
    registrations = {name: read(root / 'registration.json') for name, root in runs.items()}
    a_config, b_config = (registrations[name]['config'] for name in ('mmd', 'aligned'))
    if (a_config['solver'] != 'expanding_armijo_with_parent_rms'
            or b_config['solver'] != 'score_aligned_expanding_armijo'
            or b_config['lambda_q'] != .1 or b_config['lambda_c'] != .1
            or any(c['candidate_count'] != 64 or c['max_gradient_steps_per_boundary'] != 256
                   or c['max_fit_parent_action_rms_from_checkpoint'] != .03
                   for c in (a_config, b_config))):
        raise ValueError('Objective, radius or budget registration differs')
    if registrations['mmd']['solver_source_sha256'] != registrations['aligned']['solver_source_sha256']:
        raise ValueError('Two objectives did not use identical solver code')
    for root in runs.values():
        if read(root / 'summary.json')['status'] != 'COMPLETE':
            raise ValueError('Incomplete matrix')
        for seed in (8107, 8209, 8311):
            if read(root / str(seed) / 'runtime.json')['jax_backend'] != 'gpu':
                raise ValueError('Non-GPU runtime')
    rows, health, checks = [], [], []
    for seed in (8107, 8209, 8311):
        for boundary in ('25k', '50k'):
            results = {name: read(root / str(seed) / boundary / 'result.json')
                       for name, root in runs.items()}
            frozen = {name: read(root / str(seed) / boundary / 'frozen_boundary.json')
                      for name, root in runs.items()}
            for key in ('checkpoint', 'actor_before_hash', 'critic_hash', 'target_hash'):
                if results['mmd'][key] != results['aligned'][key]:
                    raise ValueError(f'Unmatched {key}: {seed}/{boundary}')
            for key in ('fit_scene_groups', 'heldout_scene_groups', 'target_summaries', 'kernel_scale2'):
                if frozen['mmd'][key] != frozen['aligned'][key]:
                    raise ValueError(f'Unmatched {key}: {seed}/{boundary}')
            if (len(frozen['mmd']['fit_scene_groups']) != 128
                    or len(frozen['mmd']['heldout_scene_groups']) != 64):
                raise ValueError('State bank size changed')
            if results['mmd']['target_mean_reachability'] != results['aligned']['target_mean_reachability']:
                raise ValueError('Target mean strata changed between objectives')
            checks.append(dict(seed=seed, boundary=boundary,
                actor_hash=results['mmd']['actor_before_hash'], critic_hash=results['mmd']['critic_hash'],
                target_hash=results['mmd']['target_hash'],
                fit_parent_count=len(frozen['mmd']['fit_scene_groups']),
                violates_mean_necessary_bound_count=results['mmd']['target_mean_reachability']['violating_parent_count']))
            for name, result in results.items():
                if (result['status'] != 'COMPLETE' or result['environment_steps'] != 0
                        or result['critic_updates'] != 0 or result['target_refreshed']
                        or result['heldout_used_for_step_selection']
                        or result['stop_diagnostic']['reason'].startswith('nonfinite')):
                    raise ValueError('Invalid result')
                folder = runs[name] / str(seed) / boundary
                with (folder / 'solver_steps.csv').open() as stream:
                    steps = list(csv.DictReader(stream))
                if len(steps) != result['total_actor_copy_steps']:
                    raise ValueError('Step count differs from trace')
                accepted = [r for r in steps if float(r['armijo_accepted']) > 0]
                for step in accepted:
                    value_before, value_after = (float(step[k]) for k in ('objective_before', 'objective_after'))
                    drop_floor = result['stop_diagnostic']['controls']['objective_relative_tolerance'] * max(abs(value_before), 1e-3)
                    if (float(step['parameter_changed']) != 1
                            or float(step['endpoint_step_rms']) <= 8 * np.finfo(np.float32).eps
                            or not np.isfinite([value_before, value_after]).all()
                            or value_before - value_after < drop_floor
                            or float(step['max_fit_parent_rms']) > .03):
                        raise ValueError('Accepted update lacks valid progress or violates radius')
                work = result['computational_work']
                health.append(dict(solver=name, seed=seed, boundary=boundary,
                    outer_iterations=len(steps), effective_updates=len(accepted),
                    parameter_unchanged_accepted_steps=sum(float(r['parameter_changed']) == 0 for r in accepted),
                    projected_direction_iterations=sum(float(r['direction_projected']) for r in steps),
                    objective_before=float(steps[0]['objective_before']),
                    objective_after=float(steps[-1]['objective_after']),
                    minimum_accepted_endpoint_step_rms=min((float(r['endpoint_step_rms']) for r in accepted), default=0.),
                    maximum_fit_parent_rms=max(float(r['max_fit_parent_rms']) for r in steps),
                    stop_reason=result['stop_diagnostic']['reason'],
                    elapsed_seconds=result['elapsed_seconds'],
                    **{k: v for k, v in work.items() if k != 'outer_iterations'}))
                final = result['milestones'][-1]
                for bank in BANKS:
                    groups = final['metrics'][bank]['by_mean_necessary_bound']
                    if groups[GROUPS[0]]['parents'] != sum(groups[g]['parents'] for g in GROUPS[1:]):
                        raise ValueError('Strata dropped or duplicated states')
                    for group in GROUPS:
                        row = dict(solver=name, seed=seed, boundary=boundary, bank=bank, group=group,
                                   final_step=final['step'], **groups[group])
                        rows.append(row)
    pooled = []
    for name in runs:
        for bank in BANKS:
            for group in GROUPS:
                members = [r for r in rows if (r['solver'], r['bank'], r['group']) == (name, bank, group)]
                count = sum(r['parents'] for r in members)
                row = dict(solver=name, bank=bank, group=group, parents=count)
                if count:
                    for key in dict.fromkeys(k for r in members for k in r):
                        if key in ('solver', 'bank', 'group', 'parents', 'seed', 'boundary', 'final_step'):
                            continue
                        present = [r for r in members if r['parents']]
                        if key.startswith('opposite_direction_count'):
                            row[key] = sum(r[key] for r in present)
                        elif key == 'max_parent_action_rms':
                            row[key] = max(r[key] for r in present)
                        elif 'rmse' in key or key == 'action_rms':
                            row[key] = float(np.sqrt(sum(r[key] ** 2 * r['parents'] for r in present) / count))
                        else:
                            row[key] = sum(r[key] * r['parents'] for r in present) / count
                pooled.append(row)
    out.mkdir(parents=True)
    # Empty strata receive explicit blank metrics, rather than zero residuals.
    fields = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k, '') for k in fields} for r in rows]
    fields = list(dict.fromkeys(k for r in pooled for k in r))
    pooled = [{k: r.get(k, '') for k in fields} for r in pooled]
    csv_write(out / 'boundary_strata.csv', rows)
    csv_write(out / 'pooled_strata.csv', pooled)
    csv_write(out / 'solver_health.csv', health)
    result = dict(status='COMPLETE', sources={k: str(v.resolve()) for k, v in runs.items()},
        matched_boundaries=checks, computational_work_totals={name: {
            key: sum(r[key] for r in health if r['solver'] == name)
            for key in results['mmd']['computational_work']} for name in runs},
        total_outer_iterations=sum(r['outer_iterations'] for r in health),
        total_effective_updates=sum(r['effective_updates'] for r in health),
        accepted_without_parameter_change=sum(r['parameter_unchanged_accepted_steps'] for r in health),
        solver_source_sha256=registrations['mmd']['solver_source_sha256'],
        environment_steps=0, critic_updates=0, online_training_started=False,
        sample_exclusion=False, strata_used_for_optimization=False,
        strata_definition='Necessary mean bound computed separately on each fixed bank; holdout/probe banks only evaluated',
        computational_work_scope='Top-level result computational_work sums every solver call; nested stop_diagnostic work describes last call only',
        not_excluded_group_is_not_proven_feasible=True, constrained_stationarity_certified=False)
    if result['total_outer_iterations'] > 3072:
        raise ValueError('Outer iteration budget exceeded')
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mmd', type=Path, required=True)
    parser.add_argument('--aligned', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.mmd, args.aligned, args.out), indent=2))


if __name__ == '__main__':
    main()
