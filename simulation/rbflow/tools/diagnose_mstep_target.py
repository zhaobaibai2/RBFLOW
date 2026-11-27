"""One frozen real-p-star projection with legacy and explicit ODE solvers."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from diagnose_mstep_solver import load_checked_checkpoint


def exact_discrete_w2(actions, probabilities):
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    n = actions.shape[1]
    matrix = lil_matrix((2*n, n*n), dtype=np.float64)
    for i in range(n):
        matrix[i, i*n:(i+1)*n] = 1.
        matrix[n+i, i::n] = 1.
    matrix = matrix.tocsr()
    results = []
    for support, p in zip(actions, probabilities):
        cost = np.sum((support[:, None] - support[None])**2, axis=-1).ravel()
        solve = linprog(cost, A_eq=matrix, b_eq=np.r_[np.full(n, 1/n), p],
                        bounds=(0, None), method='highs')
        if not solve.success:
            raise RuntimeError('Discrete transport failed: ' + solve.message)
        results.append(np.sqrt(max(solve.fun, 0.)))
    return np.asarray(results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--refit-result', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--platform', choices=('cpu','cuda'), default='cuda')
    args = p.parse_args()
    from offline_lab.common import Evidence, configure, install_guard, write
    install_guard()
    runtime = configure(args.platform)
    from offline_lab.experiments import projection_measure, freeze_dev_dual
    from toydrive import kernels as K
    from toydrive.replay_kernels import build_target_from_states, fit_replay_policy

    ev = Evidence()
    base, cfg = load_checked_checkpoint(args.checkpoint, ev)
    refit = ev.json(args.refit_result)
    states = {}
    for split, paths in refit['chosen_trajectory_paths'].items():
        selected = []
        for path in paths:
            with np.load(ev.touch(path), allow_pickle=False) as source:
                selected.append(source['x'][len(source['x']) // 2])
        states[split] = np.asarray(selected, np.float32)
    original_hash = K.c.digest(base)
    arms = {}
    for method, steps, guarded in (('euler',16,False), ('euler',16,True),
                                    ('rk4',32,False), ('rk4',32,True)):
        arm_cfg = replace(cfg,flow_solver_steps=steps,flow_solver_method=method,
                          replay_cfm_cross_particle_guard=guarded)
        train = build_target_from_states(base,states['train'],arm_cfg,'full_cfm',0)
        heldout_particles = build_target_from_states(base,states['train'],arm_cfg,'full_cfm',1)
        dev = build_target_from_states(base,states['validation'],arm_cfg,'full_cfm',0)
        dev = freeze_dev_dual(dev,train,arm_cfg,'full_cfm')
        before_train = projection_measure(base,base,train,arm_cfg,820971)
        before_heldout = projection_measure(base,base,heldout_particles,arm_cfg,820973)
        before_dev = projection_measure(base,base,dev,arm_cfg,820972)
        after, logs, trace = fit_replay_policy(base,train,arm_cfg,'full_cfm',0)
        if K.critic_hash(after) != K.critic_hash(base):
            raise AssertionError('M-step changed frozen evaluators')
        after_train = projection_measure(base,after,train,arm_cfg,820971)
        after_heldout = projection_measure(base,after,heldout_particles,arm_cfg,820973)
        after_dev = projection_measure(base,after,dev,arm_cfg,820972)
        pstar=np.asarray(train.arrays['p'])
        w2 = exact_discrete_w2(np.asarray(train.arrays['target']), pstar)
        same_noise_before = K.endpoints(base['actor'],states['train'],train.arrays['noise'],arm_cfg)
        same_noise_after = K.endpoints(after['actor'],states['train'],train.arrays['noise'],arm_cfg)
        paired_motion = np.sqrt(np.mean(np.sum((same_noise_after-same_noise_before)**2,-1),-1))
        key = f'{method}{steps}_cross_guard' if guarded else f'{method}{steps}_old_guard'
        arms[key] = dict(
            actor_changed=K.c.digest(after['actor'])!=K.c.digest(base['actor']),
            optimizer_trace=trace, updates=len(logs),
            mean_target_tv_from_uniform=float(np.mean(.5*np.abs(pstar-1/pstar.shape[1]).sum(1))),
            median_exact_empirical_target_w2=float(np.median(w2)),
            max_exact_empirical_target_w2=float(w2.max()),
            max_paired_action_motion=float(paired_motion.max()),
            parents_paired_motion_above_w2=int(np.sum(paired_motion>w2+1e-9)),
            train_energy_before=before_train['energy']['mean'],train_energy_after=after_train['energy']['mean'],
            independent_train_particle_energy_before=before_heldout['energy']['mean'],
            independent_train_particle_energy_after=after_heldout['energy']['mean'],
            dev_energy_before=before_dev['energy']['mean'],dev_energy_after=after_dev['energy']['mean'],
            dev_predicted_utility_delta=after_dev['predicted_utility_delta']['mean'],
            train_coverage_before=before_train['coverage'],train_coverage_after=after_train['coverage'],
            dev_coverage_before=before_dev['coverage'],dev_coverage_after=after_dev['coverage'])
        print(key, arms[key]['actor_changed'], flush=True)
    if K.c.digest(base)!=original_hash:
        raise AssertionError('Source checkpoint mutated')
    write(args.out, dict(schema='mstep-real-pstar-solver-v1',source_checkpoint=str(args.checkpoint.resolve()),
                         original_actor_hash=K.c.digest(base['actor']),runtime=runtime,
                         train_states=len(states['train']),dev_states=len(states['validation']),
                         environment_steps=0,diagnostic_only=True,model_promoted=False,
                         score_truth='frozen_Q_and_Risk_predictions_not_executed_outcomes',arms=arms))
    ev.finish(args.out.with_name(args.out.stem+'_inputs.json'))


if __name__ == '__main__':
    main()
