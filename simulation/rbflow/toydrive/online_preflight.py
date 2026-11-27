"""Exercise the real restored-policy probe before starting any environment.

Executed by smoke/pilot launchers on their registered CUDA lanes. It creates no
RoadEnv, performs no optimizer updates, and cannot certify driving performance.
"""
from __future__ import annotations

import argparse
import importlib.abc
import json
import os
from pathlib import Path
import sys
import traceback


class NoEnvironment(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'toydrive.environment' or fullname.split('.')[0] in ('metadrive', 'panda3d'):
            raise ImportError('Environment import forbidden in online preflight: ' + fullname)
        return None


def run(args):
    sys.meta_path.insert(0, NoEnvironment())
    if os.environ.get('JAX_RANDOM_SEED_OFFSET', '0') != '0':
        raise ValueError('Unexpected JAX_RANDOM_SEED_OFFSET')
    cpus = {int(v) for v in args.cpu_affinity.split(',')}
    if not cpus <= os.sched_getaffinity(0):
        raise ValueError('Preflight CPU affinity is unavailable')
    os.sched_setaffinity(0, cpus)
    import jax
    from dataclasses import replace
    from .step_train import read_plan
    from .config import Algorithm, Environment
    from .experimental_mstep import warm_start_experiment, policy_identity
    from .transitions import restore_training_manifest, validate_transitions
    from . import kernels as K
    from .storage import sha
    from .online_safety import evaluator_probe, atomic_json
    for name, value in (('jax_default_prng_impl', 'threefry2x32'),
                        ('jax_threefry_partitionable', False), ('jax_enable_x64', False),
                        ('jax_default_matmul_precision', 'highest')):
        jax.config.update(name, value)
    if jax.default_backend() != 'gpu':
        raise RuntimeError('Preflight requires registered CUDA, no CPU fallback')
    plan = read_plan(args.config)
    original = json.loads((args.base_source / 'contract.json').read_text())
    if not plan.get('next_stage') or args.seed not in plan['seeds']:
        raise ValueError('Preflight needs a registered next-stage seed/plan')
    cfg = replace(Algorithm(**plan['algorithm']), seed=args.seed,
                  obs_dim=original['algorithm']['obs_dim'])
    state, env_cfg, observation, receipt = warm_start_experiment(args.base_source, cfg)
    if env_cfg != Environment(**plan.get('environment', {})):
        raise ValueError('Preflight environment contract mismatch')
    replay, _ = restore_training_manifest(args.training_manifest, plan['steps']['replay_capacity'])
    validate_transitions(replay, cfg.obs_dim)
    before = K.c.digest(state)
    probe = evaluator_probe(state, replay, cfg)
    if K.c.digest(state) != before:
        raise AssertionError('Read-only evaluator probe changed the state')
    report = dict(status='PREFLIGHT_PASS', seed=args.seed, environment_steps=0,
        optimizer_updates=0, backend=jax.default_backend(), cpu_affinity=sorted(cpus),
        config_sha256=sha(args.config), training_manifest_sha256=sha(args.training_manifest),
        source_actor_hash=receipt['source_actor_hash'], state_hash=before,
        policy_identity=policy_identity(state, cfg, observation), probe=probe,
        driving_certified=False)
    atomic_json(args.out, report)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'base-source', 'training-manifest', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--cpu-affinity', required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Preflight output must be new')
    try:
        return run(args)
    except BaseException:
        from .online_safety import atomic_json
        atomic_json(args.out, dict(status='PREFLIGHT_FAILED', error=traceback.format_exc(),
                                  environment_steps=0, optimizer_updates=0))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
