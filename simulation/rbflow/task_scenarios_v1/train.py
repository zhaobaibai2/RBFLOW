"""Explicit task environment integration with the existing replay/Q/Risk/MMD kernels.

One GPU trainer and six persistent CPU environment workers per job. Training
steps are exact quotas; evaluation episode caps are equal, actual costs logged.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
import os
import time
import traceback
import numpy as np
from .manifest import digest, load_manifest, rows_for_role
from .environment import TaskEnvConfig, TaskRoadEnv
from .rollout import rollout, training_columns, metrics
from toydrive.storage import (write_json, read, save_state, load_state, save_npz,
                              jsonl_gz, sha, seal, verify)

METHODS = {'B':'full_cfm','C':'no_risk_cfm','D':'mean_risk_cfm'}
_WORKER = None


def sources():
    from toydrive.runtime import source_fingerprints
    return dict(learner=source_fingerprints(),task={p.name:sha(p)
        for p in Path(__file__).parent.glob('*.py')},
        solver={p.name:sha(p) for p in (Path(__file__).resolve().parents[1]/'tools').glob('*.py')})


def scene_offset(round_index, worker_count=6):
    # Advance the scene stream by the active lane width so worker-count changes
    # never silently reuse the same start rows.
    return round_index*worker_count


def worker_init(settings, barrier):
    # Spawn imports this module without importing JAX; configure before loading state.
    os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',
                      XLA_PYTHON_CLIENT_PREALLOCATE='false')
    from toydrive.runtime import configure
    runtime = configure('cpu')
    global _WORKER
    _WORKER = (TaskRoadEnv(TaskEnvConfig(**settings)), barrier, runtime)


def worker_task(task):
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.collect import key_for
    from toydrive.online_safety import StepJournal, JournaledEnv
    env, barrier, runtime = _WORKER
    path = Path(task['path']); path.mkdir()
    journal = StepJournal(task['journal'])
    tracked = JournaledEnv(env,journal,task['stop_file'])
    traces = []; columns = []; consumed = 0; episode = 0
    try:
        state,_ = load_state(task['snapshot']); cfg = Algorithm(**task['algorithm'])
        barrier.wait(timeout=180)  # Each wave must execute on all six distinct workers.
        tracked.phase = 'train_task_scenarios_v1'
        while consumed < task['quota']:
            scene = task['scenes'][(task['scene_offset']+task['index']+task['worker_count']*episode)%len(task['scenes'])]
            ep = path/f'episode_{episode:04d}'; ep.mkdir()
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed,task['round'],task['index'],episode,0x455850]))
            explore = rng.random()<task['exploration_fraction']
            throttle = rng.uniform(-.15,.95); steering = 0.
            ordinal = task['round']*1_000_000+task['index']*100_000+episode
            def act(x,step):
                nonlocal steering
                if explore:
                    steering=.8*steering+rng.normal(0.,.012)
                    return np.clip([steering,throttle+rng.normal(0.,.08)],-.96,.96).astype(np.float32)
                return K.act(state,x,cfg,key_for(cfg.seed,0x41524F,task['round'],task['index'],episode,step))
            with jsonl_gz(ep/'transitions.jsonl.gz') as emit:
                trace = rollout(tracked,scene,act,step_cap=min(env.cfg.max_steps,task['quota']-consumed),emit=emit)
            data, sidecar = training_columns(trace,run_id=task['run_id'],episode_ordinal=ordinal,
                actor_hash=K.c.digest(state['actor']),behavior='correlated_action_exploration' if explore else 'raw_flow')
            columns.append(data); consumed += len(data['x'])
            save_npz(ep/'trajectory.npz',**data)
            write_json(ep/'metadata.json',dict(sidecar,metrics=metrics(trace),exploration=explore,
                pid=os.getpid(),cpu_affinity=sorted(os.sched_getaffinity(0))))
            traces.append(dict(scenario_id=scene['scenario_id'],family=scene['family'],role=scene['role'],
                steps=len(data['x']),episode_id=sidecar['episode_id'],exploration=explore))
            episode += 1
        assert consumed == task['quota']
        result = dict(index=task['index'],data={k:np.concatenate([a[k] for a in columns]) for k in columns[0]},
            receipt=dict(pid=os.getpid(),cpu_affinity=sorted(os.sched_getaffinity(0)),runtime=runtime,
                confirmed_steps=consumed,episodes=traces),error=None)
        journal.finish('COMPLETE')
        return result
    except BaseException:
        error = traceback.format_exc()
        write_json(path/'failure.json',dict(error=error,completed_steps=consumed))
        journal.finish('FAILED')
        return dict(index=task['index'],error=error)
    finally:
        env.close()


def worker_ready():
    env,barrier,runtime=_WORKER
    barrier.wait(timeout=180)
    return dict(pid=os.getpid(),runtime=runtime)


def collect(pool, state, cfg, scenes, rd, round_index, plan, seed):
    from toydrive.online_safety import StepJournal, collection_accounting
    from toydrive import kernels as K
    rd.mkdir(parents=True,exist_ok=False)
    snapshot=rd/'state.npz'; save_state(snapshot,state,dict(actor_hash=K.c.digest(state['actor'])))
    worker_count=plan.get('env_workers',6)
    quota=plan['steps_per_worker']; tasks=[]
    for i in range(worker_count):
        journal=rd/f'journals/task_{i:04d}.json'; StepJournal.register(journal,quota)
        tasks.append(dict(index=i,quota=quota,journal=str(journal),path=str(rd/f'worker_{i}'),
            snapshot=str(snapshot),algorithm=asdict(cfg),scenes=scenes,round=round_index,
            stop_file=str(rd.parents[2]/'STOP'),
            worker_count=worker_count,scene_offset=scene_offset(round_index,worker_count),run_id=f"task:{seed}:{plan['manifest_sha256']}",
            exploration_fraction=plan['exploration_fraction']))
    write_json(rd/'tasks.json',dict(phase='train_task_scenarios_v1',maximum_control_steps=worker_count*quota,
        tasks=[dict(index=t['index'],cap=quota,journal=str(Path(t['journal']).relative_to(rd))) for t in tasks]))
    futures=[pool.submit(worker_task,t) for t in tasks]
    results=[f.result() for f in futures]
    accounting=collection_accounting(rd)
    rows=[r['receipt'] for r in results if not r['error']]
    write_json(rd/'receipt.json',dict(accounting=accounting,workers=rows,
        environment_worker_pids=sorted({r['pid'] for r in rows}),environment_workers=worker_count,
        errors=[r for r in results if r['error']],status='FAILED' if any(r['error'] for r in results) else 'COMPLETE'))
    if any(r['error'] for r in results): raise RuntimeError('CPU collection failed; task journals and traces retained')
    assert accounting['exact'] and accounting['lower']==worker_count*quota
    assert len({r['pid'] for r in rows})==worker_count, 'Each lane must collect with distinct environment processes'
    assert all(set(r['cpu_affinity'])<=set(os.sched_getaffinity(0)) for r in rows)
    return {k:np.concatenate([r['data'][k] for r in results]) for k in results[0]['data']}, rows


def save_boundary(path,state,replay,cfg,settings,obs,progress,identity,group):
    path.mkdir(parents=True,exist_ok=False)
    save_state(path/'state.npz',state,dict(schema='task-training-boundary-v1'))
    save_npz(path/'replay.npz',**replay)
    write_json(path/'contract.json',dict(schema='task-training-contract-v1',algorithm=asdict(cfg),environment=asdict(settings),
        observation=obs,plan_identity=identity,group=group,sources=sources()))
    write_json(path/'progress.json',progress); seal(path)


def load_boundary(path,identity,group):
    from toydrive.config import Algorithm
    from toydrive.replay_kernels import validate_replay_state
    from toydrive.transitions import validate_transitions
    path=Path(path); verify(path); contract=read(path/'contract.json')
    if (contract['plan_identity']!=identity or contract['group']!=group or contract['sources']!=sources()):
        raise ValueError('Task continuation contract, group or sources mismatch')
    state,meta=load_state(path/'state.npz')
    if meta.get('schema')!='task-training-boundary-v1': raise ValueError('Invalid task checkpoint')
    cfg=Algorithm(**contract['algorithm']); settings=TaskEnvConfig(**contract['environment'])
    with np.load(path/'replay.npz',allow_pickle=False) as data: replay={k:data[k].copy() for k in data.files}
    validate_replay_state(state,cfg); validate_transitions(replay,cfg.obs_dim)
    return state,replay,cfg,settings,contract['observation'],read(path/'progress.json')


def load_frozen_state(path,group):
    """Read a task boundary through its full continuation validation, without updates."""
    from toydrive import kernels as K
    path=Path(path); contract=read(path/'contract.json')
    state,_,cfg,settings,obs,_=load_boundary(path,contract['plan_identity'],group)
    return state,cfg,settings,obs,dict(checkpoint=str(path.resolve()),seal_sha256=sha(path/'seal.json'),
        actor_hash=K.c.digest(state['actor']),mode='frozen_task_diagnostic',qualified=False)


def evaluate(state,cfg,settings,scenes,out):
    from toydrive import kernels as K
    from toydrive.collect import key_for
    from toydrive.online_safety import StepJournal, JournaledEnv
    out.mkdir(); rows=[]; env=TaskRoadEnv(settings)
    StepJournal.register(out/'steps.json',len(scenes)*settings.max_steps)
    journal=StepJournal(out/'steps.json'); tracked=JournaledEnv(env,journal,out.parent/'STOP')
    tracked.phase='evaluation_dev'
    try:
        for i,scene in enumerate(scenes):
            ep=out/f'episode_{i:04d}'; ep.mkdir()
            def act(x,step): return K.act(state,x,cfg,key_for(cfg.seed,74019,scene['scene_seed'],step))
            with jsonl_gz(ep/'transitions.jsonl.gz') as emit: trace=rollout(tracked,scene,act,emit=emit)
            row=dict(metrics(trace),scenario_id=scene['scenario_id'],family=scene['family'],role=scene['role'])
            save_npz(ep/'trajectory.npz',**trace['data']); write_json(ep/'metadata.json',dict(metrics=row,scene=scene))
            rows.append(row)
            write_json(out/'progress.json',dict(rows=rows,actual_control_steps=env.total_steps))
        journal.finish('COMPLETE')
        write_json(out/'result.json',dict(rows=rows,episodes=len(rows),actual_control_steps=env.total_steps,
            episode_step_cap=settings.max_steps,role='DEV',frozen_actor=True)); seal(out)
        return rows, env.total_steps
    finally: env.close()


def run(plan_path, manifest_path, source, out, seed, group, resume=None, stop_after_rounds=None):
    from toydrive.runtime import configure
    runtime=configure('cuda')
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.replay_checkpoint import load_diagnostic_state
    from toydrive.replay_kernels import (initialize_replay_state,fit_replay_evaluators,build_target_from_states)
    from toydrive.transitions import append_transition_replay, sample_replay_states, replay_summary
    from toydrive.common_endpoint_mstep import propose
    plan=read(plan_path); manifest=load_manifest(manifest_path)
    plan=dict(plan,manifest_sha256=manifest['manifest_sha256']); identity=digest(plan)
    out=Path(out); out.mkdir(parents=True,exist_ok=False); pool=None
    write_json(out/'registration.json',dict(plan=plan,plan_identity=identity,seed=seed,group=group,
        runtime=runtime,sources=sources(),initialization=str(source),resume=resume,
        scope='paired short training and DEV integration; not a learned-driving claim'))
    try:
        if resume:
            state,replay,cfg,settings,obs,progress=load_boundary(resume,identity,group)
            if cfg.seed!=seed: raise ValueError('Resume seed mismatch')
            progress=dict(progress,resumed_from=str(resume))
        else:
            if plan.get('initialization','warm_start')=='random':
                cfg=replace(Algorithm(**plan['algorithm']),seed=seed)
                state=K.initialize(cfg)
                from toydrive.replay_kernels import initialize_replay_state
                state=initialize_replay_state(state,cfg); replay=None
                settings=TaskEnvConfig(**dict(plan.get('environment',{}),
                    families=tuple(plan.get('environment',{}).get('families',TaskEnvConfig.families))))
                env=TaskRoadEnv(settings)
                try:
                    x,_=env.reset(rows_for_role(manifest,'TRAIN')[0]); obs=env.obs_contract
                finally: env.close()
                if len(x)!=cfg.obs_dim: raise ValueError('Task native observation dimension mismatch')
                progress=dict(round=0,train_steps=0,critic_updates=0,actor_blocks=0,
                    initial_state_hash=K.c.digest(state),initial_actor_hash=K.c.digest(state['actor']),
                    initial_prior_hash=K.c.digest(state['prior']),source=None,
                    initialization='random initialization from registered corrected D config; fresh replay and optimizer')
                provenance={'mode':'random','seed':seed,'algorithm':asdict(cfg)}
            else:
                if plan.get('source_bridges'):
                    from .initialization import load_initial
                    bridges=read(Path(__file__).resolve().parents[1]/plan['source_bridges'])
                    state,cfg,old_env,old_obs,provenance=load_initial(source,bridges[str(seed)])
                else:
                    state,cfg,old_env,old_obs,provenance=load_diagnostic_state(source)
                if cfg.seed!=seed: raise ValueError('Source seed mismatch')
                # Explicit new-task boundary: new FIFO, fresh optimizers/target clocks;
                # retain the identical source actor/Q/Risk/prior values in all arms.
                state=initialize_replay_state(state,cfg); replay=None
                settings=TaskEnvConfig(max_steps=plan['episode_max_steps'],
                    observation_time_scale_steps=old_obs.get('time_normalization_steps',old_env.max_steps),
                    physics_dt=old_env.physics_dt,decision_repeat=old_env.decision_repeat,
                    lidar_rays=old_env.lidar_rays,lidar_distance=old_env.lidar_distance,neighbor_slots=old_env.neighbor_slots,
                    driving_reward=old_env.driving_reward,speed_reward=old_env.speed_reward,
                    success_reward=old_env.success_reward,collision_penalty=old_env.collision_penalty,
                    offroad_penalty=old_env.offroad_penalty)
                env=TaskRoadEnv(settings)
                try: x,_=env.reset(rows_for_role(manifest,'TRAIN')[0]); obs=env.obs_contract
                finally: env.close()
                if len(x)!=cfg.obs_dim: raise ValueError('Task native observation dimension mismatch')
                # Native/vector normalization must match; task time scale is explicit.
                for k,v in old_obs.items():
                    if obs.get(k)!=v: raise ValueError('Source observation mapping mismatch: '+k)
                progress=dict(round=0,train_steps=0,critic_updates=0,actor_blocks=0,
                    initial_state_hash=K.c.digest(state),initial_actor_hash=K.c.digest(state['actor']),
                    initial_prior_hash=K.c.digest(state['prior']),source=provenance,
                    initialization='same sealed per-seed warm start; new replay and optimizer boundary')
        if settings.max_steps!=plan['episode_max_steps']: raise ValueError('Episode cap contract mismatch')
        write_json(out/'initialization.json',progress)
        worker_count=plan.get('env_workers',6)
        if worker_count<1: raise ValueError('At least one environment worker is required')
        ctx=get_context('spawn'); barrier=ctx.Barrier(worker_count)
        previous={k:os.environ.get(k) for k in ('JAX_PLATFORMS','CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE')}
        try:
            os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',XLA_PYTHON_CLIENT_PREALLOCATE='false')
            pool=ProcessPoolExecutor(max_workers=worker_count,mp_context=ctx,initializer=worker_init,initargs=(asdict(settings),barrier))
            # Spawn before restoring GPU environment; workers configure CPU explicitly.
            startup=[pool.submit(worker_ready) for _ in range(worker_count)]
        finally:
            for k,v in previous.items():
                if v is None: os.environ.pop(k,None)
                else: os.environ[k]=v
        ready=[f.result() for f in startup]
        assert len({r['pid'] for r in ready})==worker_count
        write_json(out/'workers.json',dict(workers=ready))
        scenes=rows_for_role(manifest,'TRAIN')
        total_rounds=plan['rounds'] if stop_after_rounds is None else min(plan['rounds'],stop_after_rounds)
        while progress['round']<total_rounds:
            r=progress['round']; rd=out/'updates'/f'{r:04d}'
            data,workers=collect(pool,state,cfg,scenes,rd/'collection',r,plan,seed)
            replay=append_transition_replay(replay,data,plan['replay_capacity'])
            progress['train_steps']+=len(data['x'])
            state,logs=fit_replay_evaluators(state,replay,cfg,updates=plan['critic_updates_per_round'],
                batch_size=plan['batch_size'],next_actions=4)
            progress['critic_updates']+=len(logs)
            x,selected=sample_replay_states(replay,cfg.parents,np.random.SeedSequence([seed,r,0x535441]))
            target=build_target_from_states(state,x,cfg,METHODS[group],r)
            save_npz(rd/'target.npz',**target.arrays)
            frozen=K.critic_hash(state)
            state,alogs,receipt=propose(state,target,cfg,steps=256,backend='jax_cached')
            assert K.critic_hash(state)==frozen
            progress['actor_blocks']+=1; progress['round']+=1
            save_npz(rd/'learner.npz',critic=logs,actor=alogs)
            write_json(rd/'receipt.json',dict(progress=progress,optimizer=receipt,selected=selected,
                replay=replay_summary(replay),worker_pids=[w['pid'] for w in workers]))
            boundary=out/'checkpoints'/f'{progress["round"]:04d}'
            save_boundary(boundary,state,replay,cfg,settings,obs,progress,identity,group)
            # Exercise the actual continuation loader before the next E->M block.
            expected=K.c.digest((state,replay,progress))
            state,replay,cfg,settings,obs,progress=load_boundary(boundary,identity,group)
            assert expected==K.c.digest((state,replay,progress)), 'State/RNG/optimizer/replay reload differs'
            write_json(rd/'reload.json',dict(checkpoint=str(boundary),state_replay_progress_hash=expected,exact=True))
            write_json(out/'progress.json',progress)
            print(f'{seed}/{group}: round={progress["round"]} steps={progress["train_steps"]} critic={progress["critic_updates"]}',flush=True)
        pool.shutdown(wait=True); pool=None
        if progress['round']<plan['rounds']:
            write_json(out/'result.json',dict(status='BOUNDARY_STOPPED',progress=progress,checkpoint=str(boundary)))
            return
        before=K.c.digest(state)
        rows,cost=evaluate(state,cfg,settings,rows_for_role(manifest,'DEV')[:5*plan['dev_per_family']],out/'dev_evaluation')
        assert K.c.digest(state)==before
        write_json(out/'result.json',dict(status='TASK_TRAINING_INTEGRATION_COMPLETE',seed=seed,group=group,
            progress=progress,dev_rows=rows,evaluation_steps=cost,final_state_hash=before,
            final_checkpoint=str(boundary),trained_under_new_task_law=True,method_certified=False))
        seal(out)
    except BaseException:
        (out/'STOP').touch()
        write_json(out/'failure.json',dict(error=traceback.format_exc(),automatic_retry=False))
        raise
    finally:
        if pool is not None: pool.shutdown(wait=True,cancel_futures=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--plan',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--group',choices=tuple(METHODS),required=True);p.add_argument('--resume')
    p.add_argument('--stop-after-rounds',type=int)
    a=p.parse_args();run(a.plan,a.manifest,a.source,a.out,a.seed,a.group,a.resume,a.stop_after_rounds)
