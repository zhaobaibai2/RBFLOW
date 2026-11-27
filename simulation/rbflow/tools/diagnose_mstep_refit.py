"""Small unguarded self-refit probe on archived TRAIN/DEV states; no simulator."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from diagnose_mstep_solver import load_checked_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    from offline_lab.common import Evidence, configure, install_guard, write
    install_guard()
    runtime = configure(args.platform)
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.flow_solver import actions
    from toydrive.learning import weighted_energy

    ev = Evidence()
    base, cfg = load_checked_checkpoint(args.checkpoint, ev)
    inventory = ev.json(args.inventory)
    rng = np.random.default_rng(8209)
    chosen = {}
    for split, count in (('train', 16), ('validation', 8)):
        rows = [r for r in inventory['rows'] if r['split'] == split]
        if len(rows) < count:
            raise ValueError('Insufficient distinct archived trajectories')
        indices = rng.choice(len(rows), count, replace=False)
        picked = [rows[int(i)] for i in indices]
        states = []
        for row in picked:
            with np.load(ev.touch(row['path']), allow_pickle=False) as archive:
                states.append(archive['x'][row['rows'] // 2])
        chosen[split] = dict(x=np.asarray(states, np.float32),
                             paths=[row['path'] for row in picked])
    z = {}
    for split in chosen:
        shape = (len(chosen[split]['x']), cfg.particles, 2)
        z[split] = dict(target=jax.random.normal(jax.random.PRNGKey(2101 if split == 'train' else 2102), shape),
                        reference=jax.random.normal(jax.random.PRNGKey(2201 if split == 'train' else 2202), shape),
                        probe=jax.random.normal(jax.random.PRNGKey(2301 if split == 'train' else 2302), shape))

    def endpoint(actor, split, noise, steps, method):
        xx = jnp.broadcast_to(jnp.asarray(chosen[split]['x'])[:, None],
                              noise.shape[:-1] + (cfg.obs_dim,))
        return np.asarray(actions(actor, xx, noise, cfg, steps=steps, method=method))

    def metrics(actor, split, steps, method, teacher):
        sample = endpoint(actor, split, z[split]['probe'], steps, method)
        reference = teacher[split]
        p = np.full(reference.shape[:2], 1. / cfg.particles)
        return dict(energy_to_initial_teacher=float(weighted_energy(reference, p, sample).mean()),
                    median_longitudinal_std=float(np.median(sample[:, :, 1].std(1))),
                    median_steering_std=float(np.median(sample[:, :, 0].std(1))),
                    mean_action=float(sample.mean()))

    before_hash = K.c.digest(base)
    arms = {}
    for method, steps in (('euler', 16), ('heun', 64), ('rk4', 32)):
        initial = {split: endpoint(base['actor'], split, z[split]['target'], steps, method)
                   for split in chosen}
        for teacher_mode in ('fixed', 'refreshed'):
            work = base
            trace = [dict(block=0, train=metrics(work['actor'], 'train', steps, method, initial),
                          dev=metrics(work['actor'], 'validation', steps, method, initial),
                          actor_hash=K.c.digest(work['actor']))]
            for block in range(1, 4):
                target = (initial['train'] if teacher_mode == 'fixed' else
                          endpoint(work['actor'], 'train', z['train']['target'], steps, method))
                reference_target = endpoint(work['actor'], 'train', z['train']['reference'], steps, method)
                p = np.full(target.shape[:2], 1. / cfg.particles, np.float32)
                bank = dict(x=jnp.asarray(chosen['train']['x']), target=jnp.asarray(target),
                            p=jnp.asarray(p), reference_target=jnp.asarray(reference_target))
                proposed, logs = K._fit_weighted_cfm(work, bank, cfg, reference_actor=work['actor'])
                K.finite(proposed)
                work = proposed
                trace.append(dict(block=block,
                    train=metrics(work['actor'], 'train', steps, method, initial),
                    dev=metrics(work['actor'], 'validation', steps, method, initial),
                    actor_hash=K.c.digest(work['actor']),
                    updates=len(logs), last_cfm_loss=float(logs[-1, 2])))
            arms[f'{method}{steps}_{teacher_mode}'] = trace
            print(f'{method}{steps} {teacher_mode} done', flush=True)
    if K.c.digest(base) != before_hash:
        raise AssertionError('Input checkpoint mutated')
    result = dict(schema='mstep-self-refit-v1', source_checkpoint=str(args.checkpoint.resolve()),
        source_actor_hash=K.c.digest(base['actor']), source_inventory=str(args.inventory.resolve()),
        fixed_field_nfe=cfg.nfe, actor_steps_per_block=cfg.actor_steps,
        train_trajectory_count=16, dev_trajectory_count=8, candidates_per_state=cfg.particles,
        chosen_trajectory_paths={s:v['paths'] for s,v in chosen.items()},
        environment_steps=0, source_checkpoint_unchanged=True, runtime=runtime,
        scope='Unguarded numerical projection probe; no online outcomes, no deployment acceptance',
        arms=arms)
    write(args.out, result)
    ev.finish(args.out.with_name(args.out.stem + '_inputs.json'))


if __name__ == '__main__':
    main()
