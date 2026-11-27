"""Frozen 8209 p-star: endpoint MMD proposal vs old CFM and no update."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np

from diagnose_mstep_solver import load_checked_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--refit-result', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    from offline_lab.common import Evidence, configure, install_guard, write
    install_guard()
    runtime = configure(args.platform)
    import jax
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.endpoint_mstep import propose, frozen_kernel_scales, weighted_mmd2
    from toydrive.learning import weighted_energy
    from toydrive.replay_kernels import build_target_from_states, fit_replay_policy

    ev = Evidence()
    state, cfg = load_checked_checkpoint(args.checkpoint, ev)
    cfg = replace(cfg, flow_solver_steps=32, flow_solver_method='rk4',
                  replay_cfm_cross_particle_guard=False)
    selected = ev.json(args.refit_result)['chosen_trajectory_paths']
    states = {}
    for split, paths in selected.items():
        rows = []
        for path in paths:
            with np.load(ev.touch(path), allow_pickle=False) as source:
                rows.append(source['x'][len(source['x']) // 2])
        states[split] = np.asarray(rows, np.float32)
    source_hash = K.c.digest(state)
    train = build_target_from_states(state, states['train'], cfg, 'full_cfm', 0)
    scales = frozen_kernel_scales(train.arrays['target'])
    mmd_actor, mmd_logs, mmd_receipt = propose(state, train, cfg)
    cfm_actor, cfm_logs, cfm_receipt = fit_replay_policy(state, train, cfg, 'full_cfm', 0)
    models = {'unchanged': state, 'weighted_cfm': cfm_actor, 'endpoint_mmd': mmd_actor}

    def evaluate(split, round_index, probe_index):
        x = states[split]
        bank = build_target_from_states(state, x, cfg, 'full_cfm', round_index)
        key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 88671), probe_index)
        noise = jax.random.normal(key, bank.arrays['noise'].shape)
        reports = {}
        for name, model in models.items():
            generated = K.endpoints(model['actor'], x, noise, cfg)
            mmd = np.asarray(weighted_mmd2(generated, bank.arrays['target'],
                                           bank.arrays['p'], scales))
            energy = weighted_energy(bank.arrays['target'], bank.arrays['p'], generated)
            reports[name] = dict(mmd2=mmd.tolist(), energy=energy.tolist(),
                                 longitudinal_std=np.std(generated[..., 1], axis=1).tolist())
        return dict(split=split, target_round=round_index, probe_index=probe_index,
                    target_hash=bank.array_hash, same_frozen_scorer=True,
                    models=reports)

    # Registration is fixed in code: one fit bank, four independent TRAIN
    # candidate banks, four DEV banks; every model sees the same probe noise.
    comparisons = [evaluate('train', 0, 0)]
    comparisons += [evaluate('train', 100 + i, 100 + i) for i in range(4)]
    comparisons += [evaluate('validation', 200 + i, 200 + i) for i in range(4)]
    if K.c.digest(state) != source_hash:
        raise AssertionError('Old checkpoint state mutated')
    result = dict(schema='endpoint-mstep-offline-v1', source_checkpoint=str(args.checkpoint.resolve()),
                  source_actor_hash=K.c.digest(state['actor']), fixed_velocity_nfe=cfg.nfe,
                  solver=dict(method='rk4', steps=32), runtime=runtime,
                  train_states=len(states['train']), dev_states=len(states['validation']),
                  candidates_per_state=cfg.particles, train_objective_scales2=scales.tolist(),
                  objective_anchor_weight=cfg.cfm_reference_weight, actor_updates=cfg.actor_steps,
                  source_state_unchanged=True, environment_steps=0,
                  model_promoted=False, driving_improvement_certified=False,
                  recipes=dict(endpoint_mmd=mmd_receipt, weighted_cfm=cfm_receipt),
                  losses=dict(endpoint_mmd_first=mmd_logs[0].tolist(),
                              endpoint_mmd_last=mmd_logs[-1].tolist(),
                              cfm_first=cfm_logs[0].tolist(), cfm_last=cfm_logs[-1].tolist()),
                  comparisons=comparisons,
                  caveat='Developer-time frozen-model distribution proxy; no executed policy outcomes')
    write(args.out, result)
    ev.finish(args.out.with_name(args.out.stem + '_inputs.json'))
    for name in models:
        deltas = []
        for item in comparisons[1:5]:
            current = np.asarray(item['models'][name]['mmd2'])
            baseline = np.asarray(item['models']['unchanged']['mmd2'])
            deltas.append(current-baseline)
        print(name, 'independent TRAIN MMD delta', float(np.mean(deltas)), flush=True)


if __name__ == '__main__':
    main()
