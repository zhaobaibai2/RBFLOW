"""Read-only, fixed-field M-step sampler check on archived 8209 parents."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def load_checked_checkpoint(path, ev):
    import json
    from toydrive import handoff as H
    from toydrive.config import Algorithm, Environment
    from toydrive.replay_checkpoint import audited_replay_sources
    from toydrive.replay_kernels import validate_replay_state
    from toydrive.storage import load_state

    ev.seal(path)
    contract = ev.json(path / 'contract.json')
    cfg = Algorithm(**contract['algorithm'])
    expected = json.loads(json.dumps(H.contract(cfg, Environment(**contract['environment']),
                                                contract['observation'])))
    if contract == expected:
        pass
    else:
        # The old boundary predates this solver. Check its exact baseline Git
        # source tree plus the archived replay audit mapping; only the two new
        # solver config defaults may be absent from its algorithm contract.
        baseline = '89b5ec1236b6ee3f8c27846e2757f5a47fea3cc0'
        repo = Path(__file__).resolve().parents[2]
        paths = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', baseline,
                                         '--', 'ToyDrive/toydrive'], cwd=repo, text=True).splitlines()
        sources = {}
        for name in paths:
            rel = name.removeprefix('ToyDrive/toydrive/')
            if rel.endswith('.py') or rel.endswith('.py.txt'):
                blob = subprocess.check_output(['git', 'show', f'{baseline}:{name}'], cwd=repo)
                sources[rel] = hashlib.sha256(blob).hexdigest()
        old_expected = dict(expected)
        old_expected['algorithm'] = dict(old_expected['algorithm'])
        old_expected['algorithm'].pop('flow_solver_steps')
        old_expected['algorithm'].pop('flow_solver_method')
        old_expected['algorithm'].pop('replay_cfm_cross_particle_guard')
        old_expected['sources'] = contract['sources']
        if (cfg.flow_solver_steps is not None or contract != old_expected or
            contract['sources'] not in (sources, audited_replay_sources(sources))):
            raise ValueError('Archived checkpoint contract mismatch')
    if contract['algorithm'].get('nfe') != cfg.nfe:
        raise ValueError('Archived checkpoint contract mismatch')
    state, _ = load_state(ev.touch(path / 'state.npz'))
    validate_replay_state(state, cfg)
    return state, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--parents', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    from offline_lab.common import Evidence, configure, install_guard, write
    install_guard()
    runtime = configure(args.platform)
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.flow_solver import actions

    ev = Evidence()
    state, cfg = load_checked_checkpoint(args.checkpoint, ev)
    registration = ev.json(args.parents / 'registration.json')
    parents = [ev.arrays(p, ('x', 'noise', 'actions'))
               for p in sorted(args.parents.glob('parent_*.npz'))]
    if len(parents) != 6 or any(p['noise'].shape != (64, 2) or p['x'].shape != (cfg.obs_dim,)
                                for p in parents):
        raise ValueError('Expected six original 64-candidate parents')
    x = np.stack([p['x'] for p in parents])
    z = np.stack([p['noise'] for p in parents])
    saved = np.stack([p['actions'] for p in parents])
    xx = jnp.broadcast_to(jnp.asarray(x)[:, None], (len(x), 64, cfg.obs_dim))
    zz = jnp.asarray(z)
    reference = np.asarray(actions(state['actor'], xx, zz, cfg, steps=512, method='heun'))
    if not np.isfinite(reference).all():
        raise FloatingPointError('Nonfinite reference endpoints')
    base = np.asarray(K.c.flow(state['actor'], xx, zz, cfg))
    if not np.allclose(base, saved, atol=2e-6, rtol=0):
        raise ValueError('Frozen checkpoint/parent actions do not match')
    results = {}
    for method, steps in (('euler', 16), ('euler', 64), ('euler', 256),
                          ('heun', 16), ('heun', 64), ('heun', 256),
                          ('rk4', 16), ('rk4', 32)):
        value = np.asarray(actions(state['actor'], xx, zz, cfg, steps=steps, method=method))
        diff = value-reference
        results[f'{method}_{steps}'] = dict(
            rms_vs_heun512=float(np.sqrt(np.mean(diff**2))),
            max_abs_vs_heun512=float(np.abs(diff).max()),
            median_parent_steering_std=float(np.median(value[:, :, 0].std(1))),
            median_parent_longitudinal_std=float(np.median(value[:, :, 1].std(1))),
            per_parent_rms=np.sqrt(np.mean(diff**2, axis=(1, 2))).tolist(),
            mean_abs_action_shift_from_legacy=float(np.abs(value-base).mean()))
    if not np.array_equal(np.asarray(actions(state['actor'], xx, zz, cfg,
                                             steps=cfg.nfe, method='euler')), base):
        raise AssertionError('Explicit Euler changed the legacy map')
    result = dict(schema='mstep-fixed-field-solver-v1', checkpoint=str(args.checkpoint.resolve()),
        parents=str(args.parents.resolve()), actor_hash=K.c.digest(state['actor']),
        frozen_velocity_cfg_nfe=cfg.nfe, fixed_initial_std=cfg.initial_std,
        parent_registration_sha=ev.files[str((args.parents / 'registration.json').resolve())]['sha256'],
        runtime=runtime, environment_steps=0, parameter_updates=0,
        reference='heun_512_same_velocity_field_and_noise', results=results,
        saved_legacy_actions_match=True, legacy_euler_bitwise_match=True,
        caveat='Numerical convergence on six archived parents; no driving or distribution-fit claim')
    write(args.out, result)
    ev.finish(args.out.with_name(args.out.stem + '_inputs.json'))
    print(json.dumps({'out': str(args.out), 'rms_euler16': results['euler_16']['rms_vs_heun512'],
                      'rms_heun64': results['heun_64']['rms_vs_heun512']}))


if __name__ == '__main__':
    main()
