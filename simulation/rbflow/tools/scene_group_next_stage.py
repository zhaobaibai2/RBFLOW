"""Recompute per-scene offline M-step diagnostics from saved actor blocks.

No critic/actor updates and no environment steps. This corrects the original
TRAIN state-level intervals when multiple sampled states share a scene.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from run_next_stage_offline_cell import load_episodes, parent_interval, sha


def grouped(values, keys, seed):
    by_scene = {}
    for value, key in zip(values, keys):
        by_scene.setdefault(key, []).append(float(value))
    means = np.asarray([np.mean(by_scene[key]) for key in sorted(by_scene)])
    return dict(**parent_interval(means, seed), scenes=len(by_scene),
                observations=len(values), scene_keys=sorted(by_scene),
                scene_values=means.tolist())


def metrics(before, after, bank, scales, probe_round, cfg):
    import jax
    from toydrive import kernels as K
    from toydrive.endpoint_mstep import weighted_mmd2
    from toydrive.learning import weighted_energy
    x = bank.arrays['x']
    z = jax.random.normal(jax.random.fold_in(
        jax.random.PRNGKey(cfg.seed + 81673), probe_round),
        bank.arrays['noise'].shape)
    output = {}
    for label, state in (('before', before), ('after', after)):
        actions = K.endpoints(state['actor'], x, z, cfg)
        output[label] = dict(mmd2=np.asarray(weighted_mmd2(
            actions, bank.arrays['target'], bank.arrays['p'], scales)),
            energy=np.asarray(weighted_energy(
                bank.arrays['target'], bank.arrays['p'], actions)))
    return {name: output['after'][name] - output['before'][name]
            for name in ('mmd2', 'energy')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--cell', choices='ABCD', required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    from toydrive.runtime import configure
    configure('cuda')
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.endpoint_mstep import frozen_kernel_scales
    from toydrive.experimental_mstep import warm_start_experiment
    from toydrive.replay_kernels import build_target_from_states
    from toydrive.storage import read, load_state, write_json

    root = Path(__file__).resolve().parents[1]
    reg = read(args.registration)
    manifest = read(args.manifest)
    run = args.run.resolve()
    if (run / 'scene_grouped.json').exists():
        raise FileExistsError('Scene grouping is an immutable new result')
    result = read(run / 'result.json')
    if result['status'] != 'COMPLETE':
        raise ValueError('Only complete actor blocks can be regrouped')
    source = root / 'runs' / reg['source'].replace('<seed>', str(args.seed))
    original = Algorithm(**read(source / 'contract.json')['algorithm'])
    cfg = replace(original, parents=reg['actor_states_per_block'],
        actor_steps=reg['actor_gradient_steps_per_block'],
        flow_solver_steps=reg['solver_steps'], flow_solver_method=reg['solver_method'])
    initial, _, _, _ = warm_start_experiment(source, cfg)
    listed = manifest['seeds'][str(args.seed)]
    train, _ = load_episodes(listed['train'], cfg.obs_dim)
    _, dev_blocks = load_episodes(listed['dev'], cfg.obs_dim)
    dev_states = np.asarray([b['x'][len(b['x']) // 2] for b in dev_blocks], np.float32)
    scene_for_episode = {row['episode_id']: f"{row['family']}:{row['scene_seed']}"
                         for row in listed['train']}
    train_blocks = []
    previous_actor = initial['actor']
    actor_events = [event for event in result['events'] if event['kind'] == 'actor']
    if len(actor_events) != reg['actor_blocks']:
        raise ValueError('Missing actor block')
    final_dev = []
    for block, event in enumerate(actor_events):
        path = run / 'actor_blocks' / f'{block:02d}'
        after, metadata = load_state(path / 'state.npz')
        if metadata['block'] != block or K.c.digest(after['actor']) != event['actor_receipt']['actor_after']:
            raise ValueError('Saved actor block identity mismatch')
        before = dict(after, actor=previous_actor)
        ids = np.random.default_rng(np.random.SeedSequence(
            [args.seed, block, 0x535441])).choice(len(train['x']), cfg.parents,
                                                        replace=False)
        x = np.asarray(train['x'][ids], np.float32)
        with np.load(path / 'target.npz', allow_pickle=False) as archived:
            fit = {name: archived[name] for name in archived.files}
        np.testing.assert_array_equal(x, fit['x'])
        if K.c.digest(fit) != event['target_hash']:
            raise ValueError('Frozen target archive hash mismatch')
        scales = frozen_kernel_scales(fit['target'])
        target = build_target_from_states(before, x, cfg, 'full_cfm', 1000 + block)
        delta = metrics(before, after, target, scales, 3000 + block, cfg)
        keys = [scene_for_episode[str(v)] for v in train['episode_id'][ids]]
        per_metric = {name: grouped(values, keys, args.seed + block + 100)
                      for name, values in delta.items()}
        for name in delta:
            if not np.isclose(delta[name].mean(),
                    event['train_independent'][name]['mean'], atol=2e-6, rtol=0):
                raise ValueError('Recomputed independent TRAIN metric disagrees')
        train_blocks.append(dict(block=block, metrics=per_metric,
                                 target_hash=target.array_hash))
        if block == reg['actor_blocks'] - 1:
            for index in range(reg['dev_candidate_banks_final']):
                bank = build_target_from_states(before, dev_states, cfg,
                                                'full_cfm', 2000 + 100 * block + index)
                final_dev.append(metrics(before, after, bank, scales,
                                         4000 + 100 * block + index, cfg))
        previous_actor = after['actor']
    dev_keys = [f"{row['family']}:{row['scene_seed']}" for row in listed['dev']]
    final_grouped = {}
    for name in ('mmd2', 'energy'):
        values = np.mean([bank[name] for bank in final_dev], axis=0)
        expected = np.mean([bank[name]['mean'] for bank in actor_events[-1]['historical_dev']])
        if not np.isclose(values.mean(), expected, atol=2e-6, rtol=0):
            raise ValueError('Recomputed final DEV metric disagrees')
        final_grouped[name] = grouped(values, dev_keys, args.seed + 900)
    write_json(run / 'scene_grouped.json', dict(
        schema='next-stage-scene-grouped-v1', source_result_sha256=sha(run/'result.json'),
        environment_steps=0, network_updates=0, train_blocks=train_blocks,
        final_dev_eight_banks=final_grouped,
        note='Average candidate banks within each scene, then bootstrap scenes; development data only'))
    print(args.seed, args.cell, 'scene grouped',
          final_grouped['mmd2']['mean'], flush=True)


if __name__ == '__main__':
    main()
