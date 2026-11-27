"""Compact, complete 12-cell outcome table from immutable local run evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Compact summary directory must be new')
    registration = json.loads(args.registration.read_text())
    manifest = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True)
    result = dict(schema='next-stage-offline-2x2-compact-v1',
        registration_sha256=sha(args.registration), manifest_sha256=sha(args.manifest),
        scope='frozen historical TRAIN, no environment steps; development evidence only',
        cells=[], environment_steps=0, online_training_steps=0,
        driving_improvement='UNTESTED')
    for seed in registration['seeds']:
        reference_actor = reference_source = None
        for cell in 'ABCD':
            directory = args.runs / str(seed) / cell
            file = directory / 'result.json'
            grouped_file = directory / 'scene_grouped.json'
            r, g = json.loads(file.read_text()), json.loads(grouped_file.read_text())
            cell_spec = registration['cells'][cell]
            if r['status'] != 'COMPLETE' or len(g['train_blocks']) != registration['actor_blocks']:
                raise ValueError('Incomplete registered cell: ' + str(directory))
            counts = r['counts']
            if (counts['critic_updates'] != registration['critic_updates_total']
                    or counts['actor_blocks'] != registration['actor_blocks']
                    or (counts['critic_pretrain_updates'] if cell_spec['schedule']=='critic_first'
                        else counts['critic_tail_updates']) != registration['critic_pretrain_or_tail_updates']
                    or r['new_environment_steps'] != 0):
                raise ValueError('Changed budget in ' + str(directory))
            identity = json.loads((directory / 'registration.json').read_text())
            source = identity['source']
            if reference_actor is None:
                reference_actor = source['source_actor_hash']
                reference_source = source['source']['seal_sha256']
            elif (source['source_actor_hash'] != reference_actor or
                  source['source']['seal_sha256'] != reference_source):
                raise ValueError('Four cells did not start from the same sealed base')
            actors = [event for event in r['events'] if event['kind']=='actor']
            first_index = actors[0]['step_index']
            first_critic = next(event['evaluator'] for event in reversed(r['events'][:first_index])
                                if event.get('evaluator'))
            train_mmd = [b['metrics']['mmd2']['mean'] for b in g['train_blocks']]
            train_energy = [b['metrics']['energy']['mean'] for b in g['train_blocks']]
            dev_mmd = g['final_dev_eight_banks']['mmd2']
            dev_energy = g['final_dev_eight_banks']['energy']
            row = dict(seed=seed, cell=cell, schedule=cell_spec['schedule'],
                mstep=cell_spec['mstep_kind'], source_actor_hash=reference_actor,
                source_seal_sha256=reference_source,
                result_sha256=sha(file), scene_grouped_sha256=sha(grouped_file),
                critic_updates=counts['critic_updates'],
                pretrain_updates=counts['critic_pretrain_updates'],
                tail_updates=counts['critic_tail_updates'],
                actor_blocks=counts['actor_blocks'],
                actor_changed_blocks=sum(e['actor_receipt']['actor_changed'] for e in actors),
                proposed_gradient_steps=sum(e['actor_receipt']['proposal_gradient_steps']
                                            for e in actors),
                internal_armijo_accepted=sum(e['actor_receipt']['armijo_steps_accepted'] or 0
                                             for e in actors),
                external_acceptance=actors[0]['actor_receipt']['external_acceptance'],
                mean_target_tv=float(np.mean([e['target_diagnostics']['tv_from_uniform']['mean']
                                              for e in actors])),
                mean_endpoint_rms=float(np.mean([e['endpoint_rms'] for e in actors])),
                first_actor_critic_brier=first_critic['brier'],
                first_actor_critic_nll=first_critic['nll'],
                initial_brier=r['initial_evaluator']['brier'],
                final_brier=r['final_evaluator']['brier'],
                final_nll=r['final_evaluator']['nll'],
                dev_one_step_positives=r['final_evaluator']['positive'],
                dev_one_step_negatives=r['final_evaluator']['negative'],
                always_zero_brier=r['final_evaluator']['always_zero_brier'],
                train_scene_mmd2_mean_over_blocks=float(np.mean(train_mmd)),
                train_scene_energy_mean_over_blocks=float(np.mean(train_energy)),
                train_scene_mmd2_block_values=train_mmd,
                train_scene_counts=[b['metrics']['mmd2']['scenes'] for b in g['train_blocks']],
                final_dev_mmd2=dev_mmd['mean'],
                final_dev_mmd2_scene_ci95=dev_mmd['ci95'],
                final_dev_energy=dev_energy['mean'],
                final_dev_energy_scene_ci95=dev_energy['ci95'],
                final_dev_scenes=dev_mmd['scenes'],
                output_bytes=r['output_bytes'],
                historical_multistep_followup='UNAVAILABLE_POLICY_MISMATCH',
                environment_steps=0)
            result['cells'].append(row)
    result['total_output_bytes'] = sum(row['output_bytes'] for row in result['cells'])
    if result['total_output_bytes'] > registration['max_new_output_bytes']:
        raise ValueError('Registered new-output budget exceeded')
    (args.out / 'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    columns = [name for name in result['cells'][0] if name not in (
        'train_scene_mmd2_block_values','train_scene_counts')]
    with (args.out / 'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows({name:row[name] for name in columns} for row in result['cells'])
    print('cells',len(result['cells']),'bytes',result['total_output_bytes'])


if __name__ == '__main__':
    main()
