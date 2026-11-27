"""Pre-registered, zero-environment-step endpoint M-step comparison."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from diagnose_mstep_solver import load_checked_checkpoint


def choose_states(rows, split, count, seed, evidence, *, balanced=False):
    choices = {}
    for row in rows:
        if row['split'] == split:
            choices.setdefault((row['family'], int(row['scene_seed'])), row)
    keys = sorted(choices)
    if len(keys) < count:
        raise ValueError(f'{split} has {len(keys)} distinct scenes, needs {count}')
    rng = np.random.default_rng(seed + 3107 + (0 if split == 'train' else 100000))
    if balanced:
        families = ('clear', 'static', 'dynamic', 'mixed')
        if count % len(families):
            raise ValueError('Balanced count must divide four families')
        selected_keys = []
        for family in families:
            family_keys = [key for key in keys if key[0] == family]
            if len(family_keys) < count // 4:
                raise ValueError('Too few unique scenes in ' + family)
            selected_keys.extend(family_keys[i] for i in
                                 rng.choice(len(family_keys), count // 4, replace=False))
        selected = [choices[key] for key in selected_keys]
    else:
        selected = [choices[keys[i]] for i in rng.choice(len(keys), count, replace=False)]
    observations = []
    provenance = []
    for row in selected:
        with np.load(evidence.touch(row['path']), allow_pickle=False) as archived:
            x = archived['x']
            age = len(x) // 2
            observations.append(x[age].copy())
        provenance.append(dict(family=row['family'], scene_seed=row['scene_seed'],
                               age=age, trajectory=row['path']))
    return np.asarray(observations, np.float32), provenance


def interval(values, seed):
    """Resample parent scenes; banks and candidates remain paired within parent."""
    v = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(v), size=(2000, len(v)))
    lo, hi = np.quantile(v[picks].mean(1), [.025, .975])
    return dict(mean=float(v.mean()), ci95=[float(lo), float(hi)],
                improved_parents=int(np.sum(v < 0)), parents=len(v))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    from offline_lab.common import Evidence, configure, install_guard, write
    install_guard()
    runtime = configure(args.platform)
    import jax
    from toydrive import kernels as K
    from toydrive.endpoint_mstep import propose, frozen_kernel_scales, weighted_mmd2
    from toydrive.learning import weighted_energy
    from toydrive.replay_kernels import build_target_from_states, fit_replay_policy

    registration = json.loads(args.registration.read_text())
    if (registration['schema'] not in ('endpoint-mstep-study-v1', 'endpoint-mstep-balanced-v1') or
        registration['environment_steps'] != 0 or args.out.exists()):
        raise ValueError('Registration mismatch or output already exists')
    ev = Evidence()
    ev.touch(args.registration)
    root = Path(__file__).resolve().parents[1]
    result = dict(schema='endpoint-mstep-study-result-v1', registration=registration,
                  runtime=runtime, seeds={}, environment_steps=0, online_updates=0,
                  model_promoted=False, driving_improvement_certified=False)
    for seed in registration['seeds']:
        checkpoint = root / 'runs' / 'replay_v1_full_20260929_v1' / str(seed) / 'full_cfm' / 'final_checkpoint'
        inventory = root / 'runs' / 'offline_lab_20260929_v1' / str(seed) / 'full_cfm' / 'inventory_01' / 'inventory.json'
        state, cfg = load_checked_checkpoint(checkpoint, ev)
        cfg = replace(cfg, flow_solver_steps=registration['solver']['steps'],
                      flow_solver_method=registration['solver']['method'],
                      replay_cfm_cross_particle_guard=False,
                      actor_steps=registration.get('actor_steps_override', cfg.actor_steps))
        records = ev.json(inventory)
        if records['errors']:
            raise ValueError('Archived inventory has errors')
        states, provenance = {}, {}
        for split, n in [('train', registration['train_parents']),
                         ('validation', registration['dev_parents'])]:
            states[split], provenance[split] = choose_states(
                records['rows'], split, n, seed, ev,
                balanced=registration['schema'] == 'endpoint-mstep-balanced-v1')
        source_hash = K.c.digest(state)
        fit_target = build_target_from_states(state, states['train'], cfg,
                                              registration['recipe'], registration['fit_round'])
        scales = frozen_kernel_scales(fit_target.arrays['target'])
        endpoint, endpoint_log, endpoint_receipt = propose(state, fit_target, cfg)
        actors = dict(unchanged=state, endpoint_mmd_raw_proposal=endpoint)
        cfm_log = cfm_receipt = None
        if 'weighted_cfm_raw_proposal' in registration['comparators']:
            cfm, cfm_log, cfm_receipt = fit_replay_policy(
                state, fit_target, cfg, registration['recipe'], registration['fit_round'])
            actors['weighted_cfm_raw_proposal'] = cfm
        if K.c.digest(state) != source_hash:
            raise AssertionError('Frozen source state mutated')

        def evaluate(split, rounds):
            x = states[split]
            rows = []
            for round_index in rounds:
                bank = build_target_from_states(state, x, cfg, registration['recipe'], round_index)
                key = jax.random.fold_in(jax.random.PRNGKey(seed + 88671), round_index)
                noise = jax.random.normal(key, bank.arrays['noise'].shape)
                item = dict(round=round_index, target_hash=bank.array_hash,
                            mean_target_tv=float(np.mean(.5 * np.abs(
                                np.asarray(bank.arrays['p']) - 1 / cfg.particles).sum(1))), models={})
                for name, model in actors.items():
                    generated = K.endpoints(model['actor'], x, noise, cfg)
                    mmd = np.asarray(weighted_mmd2(generated, bank.arrays['target'],
                                                   bank.arrays['p'], scales))
                    energy = weighted_energy(bank.arrays['target'], bank.arrays['p'], generated)
                    item['models'][name] = dict(mmd2=mmd.tolist(), energy=energy.tolist())
                rows.append(item)
            summary = {}
            for name in (name for name in registration['comparators'] if name != 'unchanged'):
                summary[name] = {}
                for metric in ('mmd2', 'energy'):
                    delta = np.asarray([
                        np.asarray(row['models'][name][metric]) -
                        np.asarray(row['models']['unchanged'][metric]) for row in rows])
                    summary[name][metric] = dict(
                        **interval(delta.mean(0), seed + (0 if split == 'train' else 9000)
                                   + (0 if metric == 'mmd2' else 100)),
                        improved_banks=int(np.sum(delta.mean(1) < 0)), banks=len(rows),
                        bank_means=delta.mean(1).tolist())
            return dict(rounds=rows, summary=summary)

        result['seeds'][str(seed)] = dict(
            source_checkpoint=str(checkpoint), source_state_hash=source_hash,
            source_actor_hash=K.c.digest(state['actor']),
            candidate_actor_hashes={k:K.c.digest(v['actor']) for k,v in actors.items()},
            train_target_hash=fit_target.array_hash,
            fit_target_tv=float(np.mean(.5 * np.abs(np.asarray(fit_target.arrays['p'])
                                                - 1 / cfg.particles).sum(1))),
            provenance=provenance, kernel_scale2=scales.tolist(),
            endpoint_receipt=endpoint_receipt, cfm_receipt=cfm_receipt,
            endpoint_loss=dict(first=np.asarray(endpoint_log[0]).tolist(),
                               last=np.asarray(endpoint_log[-1]).tolist()),
            cfm_loss=None if cfm_log is None else dict(
                first=np.asarray(cfm_log[0]).tolist(), last=np.asarray(cfm_log[-1]).tolist()),
            independent_train=evaluate('train', registration['independent_train_rounds']),
            historical_dev=evaluate('validation', registration['held_out_dev_rounds']),
            source_state_unchanged=K.c.digest(state) == source_hash)
        write(args.out, result)
        print(seed, 'TRAIN', result['seeds'][str(seed)]['independent_train']['summary'], flush=True)
        print(seed, 'DEV', result['seeds'][str(seed)]['historical_dev']['summary'], flush=True)
    ev.finish(args.out.with_name(args.out.stem + '_inputs.json'))


if __name__ == '__main__':
    main()
