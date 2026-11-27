"""Restore complete fork and check checkpoint round-trip without interaction."""
import argparse
import os
from pathlib import Path


def run(args):
    import jax
    from dataclasses import replace
    from .step_train import read_plan
    from .config import Algorithm, Environment, identity
    from .online_preflight import NoEnvironment
    from .online_continuation import fork_checkpoint, baseline
    from .online_safety import evaluator_probe, atomic_json
    from .storage import read
    from .replay_checkpoint import save_checkpoint, load_checkpoint
    from .transitions import REPLAY_PROTOCOL, TARGET_PROTOCOL
    from .replay_schedule import SCHEDULE_PROTOCOL
    from . import kernels as K
    import sys
    sys.meta_path.insert(0, NoEnvironment())
    os.sched_setaffinity(0, {int(x) for x in args.cpu_affinity.split(',')})
    for name, value in (('jax_default_prng_impl','threefry2x32'),
                       ('jax_threefry_partitionable',False),('jax_enable_x64',False),
                       ('jax_default_matmul_precision','highest')):
        jax.config.update(name,value)
    if jax.default_backend() != 'gpu':
        raise RuntimeError('Continuation preflight requires CUDA')
    plan = read_plan(args.config)
    old = read(args.fork_checkpoint/'contract.json')
    cfg = replace(Algorithm(**plan['algorithm']),seed=args.seed)
    env_cfg = Environment(**plan.get('environment',{}))
    plan_id = identity(dict(plan=plan,protocol=REPLAY_PROTOCOL,
        target_protocol=TARGET_PROTOCOL,schedule_protocol=SCHEDULE_PROTOCOL))
    state,replay,progress,r = fork_checkpoint(args.fork_checkpoint,cfg,env_cfg,
        old['observation'],plan,args.method,plan_id)
    before = K.c.digest(state)
    reused = baseline(r,args.seed,state,cfg,old['observation'])
    probe = evaluator_probe(state,replay,cfg)
    assert K.c.digest(state) == before
    checkpoint = args.out.parent/(args.out.stem+'_checkpoint')
    save_checkpoint(checkpoint,state,replay,cfg,env_cfg,old['observation'],progress)
    restored,restored_replay,restored_progress,_ = load_checkpoint(checkpoint,cfg,env_cfg,
        old['observation'],method=args.method,plan_identity=plan_id)
    assert K.c.digest(restored)==before
    assert K.c.digest(restored_replay)==K.c.digest(replay)
    assert restored_progress==progress
    atomic_json(args.out,dict(status='PREFLIGHT_PASS',seed=args.seed,group=plan['continuation']['group'],
        environment_steps=0,optimizer_updates=0,state_hash=before,replay_hash=K.c.digest(replay),
        baseline=reused,probe=probe,checkpoint_round_trip_verified=True,
        inherited_actor_credit=progress['actor_credit'],inherited_gradient_credit=progress['gradient_credit'],
        backend=jax.default_backend(),cpu_affinity=sorted(os.sched_getaffinity(0))))


def main():
    import traceback
    from .online_safety import atomic_json
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','fork-checkpoint','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--method',required=True)
    parser.add_argument('--cpu-affinity',required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError('No automatic preflight retry')
    try:
        run(args)
    except BaseException:
        atomic_json(args.out,dict(status='FAILED',environment_steps=0,error=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
