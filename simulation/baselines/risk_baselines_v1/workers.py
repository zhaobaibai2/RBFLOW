"""Six real CPU-JAX MetaDrive workers per CUDA lane. No imported Flow policy."""
from pathlib import Path
from dataclasses import asdict
import os
import time
import traceback
import numpy as np

_WORKER=None


def init_worker(settings,barrier,cursor):
    os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    from toydrive.runtime import configure
    runtime=configure('cpu')
    from task_scenarios_v1.environment import TaskRoadEnv,TaskEnvConfig
    global _WORKER
    _WORKER=(TaskRoadEnv(TaskEnvConfig(**settings)),barrier,cursor,runtime)


def ready():
    env,barrier,_,runtime=_WORKER;barrier.wait(timeout=180)
    return dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),runtime=runtime)


def perform(task):
    import jax
    from toydrive.storage import load_state,write_json,save_npz,jsonl_gz,seal
    from toydrive.online_safety import StepJournal,JournaledEnv
    from task_scenarios_v1.rollout import rollout,training_columns,metrics
    from task_learning_v1.protocol import queued_scene
    from .config import AgentConfig
    from .agents import action
    from .io import state_hash
    env,barrier,cursor,runtime=_WORKER
    barrier.wait(timeout=180)
    if task is None:return None
    path=Path(task['path']);path.mkdir(parents=True,exist_ok=False)
    cfg=AgentConfig(**task['algorithm']);state,_=load_state(task['snapshot'])
    frozen=state_hash(state);journal=StepJournal(task['journal'])
    tracked=JournaledEnv(env,journal,task['stop']);tracked.phase='train_risk_baselines_v1' if task['train'] else 'evaluation_'+task['role'].lower()
    columns=[];rows=[];consumed=0
    try:
        while consumed<task['quota']:
            if task['train']:
                with cursor.get_lock():
                    ordinal=int(cursor.value);cursor.value+=1
                scene=queued_scene(task['scenes'],task['seed'],ordinal)
                if scene['role']!='TRAIN':raise ValueError('TRAIN queue role violation')
            else:ordinal=task['index'];scene=task['scene']
            ep=path/f'episode_{len(rows):04d}';ep.mkdir()
            write_json(ep/'claim.json',dict(ordinal=ordinal,scene=scene['scenario_id'],role=scene['role']))
            latencies=[]
            def act(x,step):
                key=jax.random.PRNGKey(task['seed'])
                tag=0x52534B if task['train'] else 74019
                for value in (tag,ordinal if task['train'] else scene['scene_seed'],step):
                    key=jax.random.fold_in(key,value)
                before=time.perf_counter()
                if task['train'] and task['random_collection']:
                    a=np.asarray(jax.random.uniform(key,(2,),minval=-1.,maxval=1.),np.float32)
                else:a=np.asarray(action(state,x,key,cfg,explore=task['train']),np.float32)
                latencies.append((time.perf_counter()-before)*1000)
                return a
            with jsonl_gz(ep/'transitions.jsonl.gz') as emit:
                trace=rollout(tracked,scene,act,step_cap=min(env.cfg.max_steps,task['quota']-consumed),emit=emit)
            row=dict(metrics(trace),scenario_id=scene['scenario_id'],scene_seed=scene['scene_seed'],
                family=scene['family'],difficulty=scene['difficulty'],role=scene['role'],
                seed=task['seed'],training_seed=task['seed'],group=cfg.method,ordinal=ordinal,
                decision_ms_mean=float(np.mean(latencies)),decision_ms_max=float(np.max(latencies)),
                latency_includes_first_compilation=True,
                discounted_episode_cost=float(sum((cfg.discount**i)*int(v['unsafe']) for i,v in enumerate(trace['infos']))))
            if task['train']:
                data,sidecar=training_columns(trace,run_id=task['run_id'],episode_ordinal=ordinal,
                    actor_hash=state_hash(state['actor']),behavior='baseline_random' if task['random_collection'] else 'baseline_native')
                columns.append(data);save_npz(ep/'trajectory.npz',**data)
            else:
                sidecar=dict(scene=scene,observation_contract=trace['observation_contract'])
                save_npz(ep/'trajectory.npz',**trace['data'])
            write_json(ep/'metadata.json',dict(sidecar,metrics=row,geometry=trace['geometry'],
                state_hash=frozen,baseline_method=cfg.method));seal(ep)
            rows.append(row);consumed+=row['steps']
            if not task['train']:break
        if task['train'] and consumed!=task['quota']:raise RuntimeError('Collection quota mismatch')
        if state_hash(state)!=frozen:raise RuntimeError('Inference mutated full model/optimizer state')
        journal.finish('COMPLETE')
        result=dict(index=task['index'],rows=rows,controls=consumed,pid=os.getpid(),
            affinity=sorted(os.sched_getaffinity(0)),runtime=runtime,error=None)
        if columns:result['data']={k:np.concatenate([r[k] for r in columns]) for k in columns[0]}
        write_json(path/'receipt.json',{k:v for k,v in result.items() if k!='data'});seal(path)
        return result
    except BaseException:
        journal.finish('FAILED');write_json(path/'failure.json',dict(error=traceback.format_exc(),completed_steps=consumed))
        raise
    finally:env.close()


def start_pool(settings):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    ctx=get_context('spawn');barrier=ctx.Barrier(6);cursor=ctx.Value('q',0)
    pool=ProcessPoolExecutor(max_workers=6,mp_context=ctx,initializer=init_worker,initargs=(asdict(settings),barrier,cursor))
    rows=[f.result() for f in [pool.submit(ready) for _ in range(6)]]
    if len({r['pid'] for r in rows})!=6 or any(r['runtime']['jax_backend']!='cpu' for r in rows):
        pool.shutdown(cancel_futures=True);raise RuntimeError('Six independent CPU environments required')
    return pool,cursor,rows


def collect(pool,cursor,state,cfg,scenes,out,seed,progress,plan,stop):
    from toydrive.storage import save_state,write_json
    from toydrive.online_safety import StepJournal
    from .io import state_hash
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    snapshot=out/'snapshot.npz';save_state(snapshot,state,dict(schema='baseline-inference-v1'))
    tasks=[];start=int(cursor.value)
    total=plan.get('collection_quota',6*plan['steps_per_worker'])
    quotas=[total//6+int(i<total%6) for i in range(6)]
    for i in range(6):
        quota=quotas[i]
        if quota<1:raise ValueError('Every collection lane needs six positive quotas')
        journal=out/f'worker_{i}.journal.json';StepJournal.register(journal,quota)
        tasks.append(dict(index=i,path=str(out/f'worker_{i}'),journal=str(journal),snapshot=str(snapshot),
            algorithm=asdict(cfg),train=True,role='TRAIN',scenes=scenes,quota=quota,seed=seed,
            stop=str(stop),random_collection=progress['train_steps']<plan['random_warmup_steps'],
            run_id=f"risk-baseline:{cfg.method}:{seed}:{plan['manifest_sha256']}"))
    futures=[pool.submit(perform,t) for t in tasks];results=[f.result() for f in futures]
    rows=[r for result in results for r in result['rows']]
    if len({r['pid'] for r in results})!=6:raise RuntimeError('Collection did not use six distinct PIDs')
    if sorted(r['ordinal'] for r in rows)!=list(range(start,int(cursor.value))):
        raise RuntimeError('Actual scene queue has gaps or duplicates')
    write_json(out/'receipt.json',dict(rows=rows,workers=[{k:r[k] for k in ('pid','affinity','runtime','controls')} for r in results],
        queue_start=start,queue_end=int(cursor.value),actor_hash=state_hash(state['actor'])))
    return {k:np.concatenate([r['data'][k] for r in results]) for k in results[0]['data']},rows


def evaluate(pool,state,cfg,scenes,out,seed,stop):
    from toydrive.storage import save_state,write_json,seal
    from toydrive.online_safety import StepJournal
    from .io import state_hash
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    snapshot=out/'snapshot.npz';save_state(snapshot,state,dict(schema='baseline-frozen-v1'))
    frozen=state_hash(state);rows=[]
    if not scenes or len({s['role'] for s in scenes})!=1 or scenes[0]['role']=='TRAIN':
        raise ValueError('Use exactly one non-TRAIN evaluation role')
    for start in range(0,len(scenes),6):
        tasks=[]
        for i in range(start,min(start+6,len(scenes))):
            journal=out/f'episode_{i:04d}.journal.json';StepJournal.register(journal,1000)
            tasks.append(dict(index=i,path=str(out/f'episode_{i:04d}'),journal=str(journal),
                snapshot=str(snapshot),algorithm=asdict(cfg),train=False,role=scenes[i]['role'],
                scene=scenes[i],seed=seed,quota=1000,stop=str(stop)))
        tasks += [None]*(6-len(tasks))
        results=[f.result() for f in [pool.submit(perform,t) for t in tasks]]
        rows.extend(r for result in results if result is not None for r in result['rows'])
        write_json(out/'progress.json',dict(rows=rows))
    if state_hash(state)!=frozen:raise RuntimeError('Evaluation changed learner state')
    write_json(out/'result.json',dict(rows=rows,episodes=len(rows),role=scenes[0]['role'],
        controls=sum(r['steps'] for r in rows),state_hash=frozen,training_updates=0,replay_writes=0))
    seal(out);return rows
