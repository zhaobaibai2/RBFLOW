"""Zero-environment, three-lane original/optimized full-scale GPU comparison."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def identity_worker(args,plan):
    """Reconstruct saved foundation actions; no environment or learning."""
    os.sched_setaffinity(0,set(map(int,args.cpu_affinity.split(','))))
    from toydrive.online_preflight import NoEnvironment
    sys.meta_path.insert(0,NoEnvironment())
    import jax
    import numpy as np
    from toydrive.storage import read,load_state,sha,verify,write_json
    from toydrive.config import Algorithm
    from toydrive import kernels as K
    jax.config.update('jax_enable_x64',False)
    if jax.default_backend()!='gpu':raise RuntimeError('Identity check requires registered CUDA lanes')
    base=ROOT/plan['origins'][str(args.seed)]['base'];verify(base)
    if sha(base/'seal.json')!=plan['origins'][str(args.seed)]['seal_sha256']:
        raise ValueError('Foundation source changed')
    state,_=load_state(base/'state.npz');provenance=read(base/'provenance.json')
    if K.c.digest(state['actor'])!=provenance['actor_hash']:raise ValueError('Actor identity changed')
    cfg=Algorithm(**read(base/'contract.json')['algorithm'])
    errors={}
    with np.load(base/'action_identity.npz',allow_pickle=False) as bank:
        for precision,value in (('default',None),('highest','float32')):
            with jax.default_matmul_precision(value):
                actual=K.endpoints(state['actor'],bank['x'],bank['noise'],cfg)
            errors[precision]=float(np.abs(actual-bank['actions']).max())
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(status='PASS',task=plan['task'],seed=args.seed,backend='gpu',
        environment_steps=0,training_updates=0,source_seal_sha256=sha(base/'seal.json'),
        action_max_abs_error_by_precision=errors,original_action_atol=provenance['action_atol'],
        original_files_unchanged=True,actor_hash=provenance['actor_hash'])
    write_json(args.out/'result.json',report);print(json.dumps(report),flush=True)
    return 0


def worker(args, plan):
    if plan.get('task')=='foundation_action_identity':return identity_worker(args,plan)
    os.sched_setaffinity(0,set(map(int,args.cpu_affinity.split(','))))
    from toydrive.online_preflight import NoEnvironment
    sys.meta_path.insert(0,NoEnvironment())
    import jax
    import jax.numpy as jnp
    import numpy as np
    from dataclasses import replace
    from toydrive.config import Algorithm
    from toydrive import kernels as K
    from toydrive.experimental_mstep import warm_start_experiment
    from toydrive.endpoint_mstep import frozen_kernel_scales
    from tools.fixed_target_mstep_sufficiency import solve_chunk_expanding
    from tools.jax_constrained_mstep import solve_mmd,mmd_solver
    from toydrive.storage import read,sha,save_npz,save_state,write_json
    source_hashes={name:sha(ROOT/name) for name in ('tools/jax_constrained_mstep.py',
        'tools/constrained_mstep.py','tools/fixed_target_mstep_sufficiency.py',
        'toydrive/flow_solver.py','toydrive/kernels.py')}
    if plan.get('sources') is not None and source_hashes!=plan['sources']:
        raise ValueError('Benchmark source pin mismatch')
    for key,value in [('jax_default_prng_impl','threefry2x32'),('jax_threefry_partitionable',False),('jax_enable_x64',False),('jax_default_matmul_precision','highest')]:jax.config.update(key,value)
    if jax.default_backend()!='gpu':raise RuntimeError('Benchmark requires registered CUDA lanes')
    cfg=replace(Algorithm(**read(ROOT/plan['training_plan'])['algorithm']),seed=args.seed)
    original=read(ROOT/plan['original_registration'])['origins'][str(args.seed)]
    source=ROOT/original['base']
    if sha(source/'seal.json')!=original['base_seal_sha256']:raise ValueError('Pinned actor source changed')
    state,_,_,_=warm_start_experiment(source,cfg)
    actor=state['actor'];before=K.c.digest(state)
    directory=ROOT/plan['target_root']/str(args.seed)/'D/updates/000000/actor_blocks/000000'
    meta=read(directory/'target.json')
    if meta['actor_hash']!=K.c.digest(actor):raise ValueError('Target actor differs from benchmark origin')
    with np.load(directory/'target.npz',allow_pickle=False) as bank:
        x,noise,target,p=(jnp.asarray(bank[k]) for k in ('x','noise','target','p'))
    scales=jnp.asarray(frozen_kernel_scales(target));rate=jnp.asarray(cfg.actor_lr)
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'status.json',dict(status='RUNNING',environment_steps=0,phase='original'))
    t=time.perf_counter();old=solve_chunk_expanding(actor,x,noise,target,p,scales,rate,cfg,plan['steps']);old_seconds=time.perf_counter()-t
    save_npz(args.out/'original.npz',logs=old[2]);write_json(args.out/'original.json',dict(seconds=old_seconds,receipt=old[3]))
    save_state(args.out/'original_actor.npz',{'actor':old[0]},dict(actor_copy_only=True,production_state_unchanged=True))
    write_json(args.out/'status.json',dict(status='RUNNING',environment_steps=0,phase='optimized_cold'))
    t=time.perf_counter();new=solve_mmd(actor,x,noise,target,p,scales,rate,cfg,plan['steps']);cold=time.perf_counter()-t
    write_json(args.out/'status.json',dict(status='RUNNING',environment_steps=0,phase='optimized_warm'))
    t=time.perf_counter();warm=solve_mmd(actor,x,noise,target,p,scales,rate,cfg,plan['steps']);warm_seconds=time.perf_counter()-t
    max_delta=max(float(np.abs(np.asarray(a)-np.asarray(b)).max()) for a,b in zip(jax.tree_util.tree_leaves(old[0]),jax.tree_util.tree_leaves(new[0])))
    xx=jnp.broadcast_to(x[:,None],noise.shape[:-1]+(cfg.obs_dim,))
    a_old=np.asarray(K.c.flow(old[0],xx,noise,cfg));a_new=np.asarray(K.c.flow(new[0],xx,noise,cfg))
    rms=float(np.sqrt(np.mean((a_new-np.asarray(target))**2,axis=(1,2))).max())
    endpoint_delta=float(np.abs(a_new-a_old).max())
    save_npz(args.out/'optimized.npz',logs=new[2],warm_logs=warm[2],old_actions=a_old,new_actions=a_new)
    # Branch choices near float32 tolerance can differ after XLA fusion. Do not
    # hide that: exact decisions/log shape are required for automatic rollout.
    decisions_equal=old[2].shape==new[2].shape and np.array_equal(old[2][:,[6,7,8,12,14]],new[2][:,[6,7,8,12,14]])
    finite=np.isfinite(new[2]).all()
    gates=dict(same_stop_reason=old[3]['reason']==new[3]['reason'],same_acceptance_and_search_decisions=decisions_equal,
        actor_close=max_delta<=plan['actor_atol'],endpoint_close=endpoint_delta<=plan['endpoint_atol'],
        paired_RMS_within_original_limit=rms<=cfg.max_actor_rms,finite=bool(finite),
        compiled_reused=warm[3]['compiled_cache_entries']==1,
        warm_exact_reproduction=np.array_equal(new[2],warm[2]),
        frozen_state_unchanged=K.c.digest(state)==before,model_global_x64_unchanged=not jax.config.jax_enable_x64)
    report=dict(status='PASS' if all(gates.values()) else 'PARITY_FAILED',seed=args.seed,backend='gpu',
        sources=source_hashes,
        environment_steps=0,training_state_updates=0,actor_copy_only=True,steps=plan['steps'],parents=len(x),candidates=p.shape[1],
        original_seconds=old_seconds,optimized_cold_seconds=cold,optimized_warm_seconds=warm_seconds,
        warm_speedup=old_seconds/warm_seconds,actor_max_abs_delta=max_delta,endpoint_max_abs_delta=endpoint_delta,
        max_parent_RMS=rms,gates=gates,old_receipt=old[3],new_receipt=new[3],
        runtime=dict(cpu_affinity=sorted(os.sched_getaffinity(0)),preallocate=os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'],fraction=os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION']))
    write_json(args.out/'result.json',report);print(json.dumps({k:report[k] for k in ['status','seed','original_seconds','optimized_cold_seconds','optimized_warm_seconds','warm_speedup','gates']}),flush=True)
    return 0 if report['status']=='PASS' else 2


def matrix(args,plan):
    from toydrive.storage import read,write_json
    from toydrive.online_safety import spawn_job,wait_jobs,stop_jobs,install_termination_handler
    install_termination_handler();profile=read(args.resource_profile)
    if profile['gpu_workers']!=3 or profile['environment_workers_per_gpu_worker']!=6:raise ValueError('Registered resources required')
    args.out.mkdir(parents=True,exist_ok=False);active=[]
    env=dict(os.environ,JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_PYTHON_CLIENT_MEM_FRACTION='0.244',TOYDRIVE_ENV_WORKERS='6',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        for lane,seed in enumerate(plan['seeds']):
            job=args.out/str(seed)
            cmd=[profile['python'],'-u',str(Path(__file__).resolve()),'--config',str(args.config.resolve()),'--out',str(job),'--seed',str(seed),'--cpu-affinity',','.join(map(str,profile['cpu_affinities'][lane]))]
            active.append(spawn_job(cmd,args.out/f'{seed}.log',job,seed,cwd=ROOT,env=env))
        wait_jobs(active,args.out,2*2**30)
        reports=[read(job/'result.json') for _,_,job,_ in active]
        write_json(args.out/'result.json',dict(status='PASS',environment_steps=0,reports=reports))
        return 0
    except BaseException:
        write_json(args.out/'failure.json',dict(status='FAILED',environment_steps=0,error=traceback.format_exc(),automatic_retry=False))
        raise
    finally:stop_jobs(active)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--resource-profile',type=Path);parser.add_argument('--seed',type=int);parser.add_argument('--cpu-affinity')
    args=parser.parse_args();plan=json.loads(args.config.read_text())
    raise SystemExit(matrix(args,plan) if args.seed is None else worker(args,plan))
