"""Actual training/evaluation child processes, entered only after --execute.
Scratch/shared-TRAIN-BC are labelled; neither inherits the Flow policy weights.
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import time
import traceback
import numpy as np
from .io import (resolve,new_output,read_requirements,ledger,state_hash,
                 save_checkpoint,load_checkpoint)
from .protocol import load_registration,agent_config,collection_schedule
from toydrive.storage import write_json,save_npz,seal,sha


def train(registration,method,seed,out,resume=None,stop_at=None):
    read_requirements()
    from toydrive.runtime import configure
    runtime=configure('cuda')
    import jax.numpy as jnp
    from . import agents,networks as N
    from .data import sample,load_dataset
    from .workers import start_pool,collect,evaluate
    from task_scenarios_v1.environment import TaskEnvConfig
    from task_scenarios_v1.manifest import rows_for_role
    from task_learning_v1.protocol import dev_scenes,coverage
    from toydrive.transitions import append_transition_replay,replay_summary
    reg,manifest=load_registration(registration);plan=reg['plan']
    if stop_at is not None and not plan.get('acceptance') and stop_at not in plan.get('evaluation_marks',[]):
        raise ValueError('Only a predeclared learning-budget boundary may stop a formal job')
    if seed not in plan['seeds']:raise ValueError('Unregistered seed')
    cfg=agent_config(plan,method);settings=TaskEnvConfig(**plan['environment'])
    out=new_output(out);pool=None;prior=[]
    progress=dict(round=0,train_steps=0,gradient_updates=0,scene_cursor=0,bc_updates=0,
                  episodes=[],monitors=[],prior_attempt_roots=[])
    provenance=dict(initialization=plan['initialization'],reg_hash=reg['registration_hash'],
        source_algorithm='official-source-informed Task-V1 JAX adaptation',
        same_initial_weights_as_D=False,same_Task_environment=True)
    rng=np.random.default_rng(np.random.SeedSequence([seed,0x424154]))
    replay=None;dataset=None;jobcap=reg['per_job']['control_attempt_cap']
    try:
        if plan.get('dataset'):
            dataset,meta=load_dataset(resolve(plan['dataset']),plan['manifest_sha256'])
            provenance['fixed_dataset']=meta
        if resume:
            state,replay,savedcfg,savedenv,progress,c=load_checkpoint(resolve(resume),plan)
            if savedcfg!=cfg or asdict(savedenv)!=asdict(settings) or c['provenance']['seed']!=seed:
                raise ValueError('Method/seed/environment differs at resume')
            provenance=c['provenance']
            prior=[Path(p) for p in progress['prior_attempt_roots']]+[Path(progress['attempt_root'])]
            if out in prior:raise ValueError('Resume must use a new attempt directory')
            complete=(progress['round']>=plan['rounds'] if plan['mode']=='online' else progress['gradient_updates']>=plan['offline_updates'])
            if complete:raise ValueError('Cannot continue a completed budget')
            if plan['mode']=='online' and (progress['train_steps']!=sum(collection_schedule(plan)[:progress['round']])
                    or progress['gradient_updates']!=progress['train_steps']//4
                    or progress['scene_cursor']!=len(progress['episodes'])):
                raise ValueError('Resumed counters or actual scene consumption mismatch')
            rng.bit_generator.state=progress['numpy_rng']
        else:
            state=agents.initialize(cfg,seed)
            if dataset is not None:
                state=dict(state,normalizer=N.normalizer_update(state['normalizer'],jnp.asarray(dataset['x'])))
            if plan['initialization']=='shared_train_bc':
                from .td3 import behavior_clone
                if plan['mode']!='online':raise ValueError('Offline diffusion has its own behavior training')
                for _ in range(plan['bc_updates']):
                    ids=rng.integers(0,len(dataset['x']),plan['batch_size'])
                    state,loss=behavior_clone(state,jnp.asarray(dataset['x'][ids]),jnp.asarray(dataset['action'][ids]),cfg)
                    if not np.isfinite(float(loss)):raise FloatingPointError('Nonfinite BC initialization loss')
                    progress['bc_updates']+=1
            provenance.update(seed=seed,method=method,initial_state_hash=state_hash(state),
                              dataset_collection_excluded_from_new_interaction_count=dataset is not None)
        progress['prior_attempt_roots']=[str(p) for p in prior];progress['attempt_root']=str(out)
        write_json(out/'registration.json',dict(registration=reg,method=method,seed=seed,runtime=runtime,
            provenance=provenance,resume=None if resume is None else str(resolve(resume)),automatic_retry=False,tests_run=False))
        ledger(out,jobcap,prior)
        pool,cursor,worker_rows=start_pool(settings);cursor.value=progress['scene_cursor']
        write_json(out/'workers.json',dict(workers=worker_rows,offline_envs_used_only_for_dev=plan['mode']=='offline'))
        train_scenes=rows_for_role(manifest,'TRAIN');dev=dev_scenes(manifest,plan['dev_per_family'])
        histories=[]
        def monitor_and_save(mark,monitor=True):
            if monitor:
                rows=evaluate(pool,state,cfg,dev,out/'dev'/f'{mark:08d}',seed,out/'STOP')
                progress['monitors'].append(dict(mark=mark,train_steps=progress['train_steps'],
                    gradient_updates=progress['gradient_updates'],rows=rows))
            progress['scene_cursor']=int(cursor.value);progress['numpy_rng']=rng.bit_generator.state
            checkpoint=out/'checkpoints'/f'{mark:08d}'
            save_checkpoint(checkpoint,state,replay,cfg,settings,progress,plan,provenance)
            ledger(out,jobcap,prior);write_json(out/'progress.json',progress)
            return checkpoint
        if plan['mode']=='online':
            schedule=collection_schedule(plan)
            for r in range(progress['round'],plan['rounds']):
                quota=schedule[r]
                account=ledger(out,jobcap,prior)
                if account['upper']+quota>jobcap:raise RuntimeError('No remaining collection budget')
                data,rows=collect(pool,cursor,state,cfg,train_scenes,out/'collection'/f'{r:04d}',seed,progress,dict(plan,collection_quota=quota),out/'STOP')
                replay=append_transition_replay(replay,data,plan['replay_capacity'])
                state=dict(state,normalizer=N.normalizer_update(state['normalizer'],jnp.asarray(data['x'])))
                progress['train_steps']+=len(data['x']);progress['episodes'].extend(rows)
                complete=[v['discounted_episode_cost'] for v in rows if not v['collector_truncated']]
                if complete:
                    from .td3 import update_pid
                    state=update_pid(state,jnp.asarray(np.mean(complete),jnp.float32),cfg)
                logs=[];started=time.monotonic()
                update_quota=progress['train_steps']//4-progress['gradient_updates']
                for _ in range(update_quota):
                    batch=sample(replay,rng,plan['batch_size'],cfg.nstep)
                    state,values=agents.update(state,{k:jnp.asarray(v) for k,v in batch.items()},cfg)
                    values=np.asarray(values)
                    if not np.isfinite(values).all():raise FloatingPointError('Nonfinite baseline loss')
                    logs.append(values);progress['gradient_updates']+=1
                progress['round']=r+1;progress['scene_cursor']=int(cursor.value)
                save_npz(out/'updates'/f'{r:04d}.npz',losses=np.asarray(logs))
                histories.append(dict(round=r+1,train_steps=progress['train_steps'],
                    gradient_updates=progress['gradient_updates'],actor_updates=int(state['actor_updates']),
                    learning_seconds=time.monotonic()-started,replay=replay_summary(replay),
                    coverage=coverage(progress['episodes']),cost_pid_episodes=len(complete),
                    mean_losses=np.mean(logs,axis=0).tolist()))
                write_json(out/'learning.json',dict(rows=histories));ledger(out,jobcap,prior)
                if plan.get('train_steps'):
                    if progress['train_steps'] in plan['train_milestones']:
                        final=monitor_and_save(progress['train_steps'],progress['train_steps'] in plan['dev_train_steps'])
                elif r+1 in plan['milestones']:final=monitor_and_save(r+1)
                print(f'{method}/{seed} round={r+1} controls={progress["train_steps"]} updates={progress["gradient_updates"]}',flush=True)
                if stop_at is not None and (r+1 if plan.get('acceptance') else progress['train_steps'])>=stop_at:break
        else:
            if dataset is None:raise ValueError('Offline mode has no fixed dataset')
            logs=[];started=time.monotonic()
            for u in range(progress['gradient_updates'],plan['offline_updates']):
                batch=sample(dataset,rng,plan['batch_size'],1)
                state,values=agents.update(state,{k:jnp.asarray(v) for k,v in batch.items()},cfg)
                values=np.asarray(values)
                if not np.isfinite(values).all():raise FloatingPointError('Nonfinite offline loss')
                logs.append(values);progress['gradient_updates']=u+1
                if (u+1)%1000==0 or u+1 in plan['offline_milestones']:
                    save_npz(out/'updates'/f'{u+1:08d}.npz',losses=np.asarray(logs));logs=[]
                    write_json(out/'progress.json',dict(progress,elapsed_seconds=time.monotonic()-started))
                    print(f'{method}/{seed} offline gradients={u+1}; training controls=0',flush=True)
                if u+1 in plan.get('offline_checkpoints',plan['offline_milestones']):
                    final=monitor_and_save(u+1,u+1 in plan['offline_milestones'])
                if stop_at is not None and u+1>=stop_at:break
        if int(state['updates'])!=progress['gradient_updates']:raise ValueError('Optimizer update counter differs')
        account=ledger(out,jobcap,prior)
        complete=progress['round']==plan['rounds'] if plan['mode']=='online' else progress['gradient_updates']==plan['offline_updates']
        status='BASELINE_TRAINING_COMPLETE' if complete else ('BASELINE_ACCEPTANCE_BOUNDARY_COMPLETE' if plan.get('acceptance') else 'BASELINE_BUDGET_BOUNDARY_COMPLETE')
        write_json(out/'result.json',dict(status=status,method=method,seed=seed,
            progress=progress,final_checkpoint=str(final),state_hash=state_hash(state),interaction=account,
            provenance=provenance,training_track=plan['mode'],test_id_used=False,ood_used=False,
            numerical_equivalence_to_upstream_validated=False))
        pool.shutdown(wait=True);pool=None;seal(out)
    except BaseException:
        (out/'STOP').touch()
        write_json(out/'failure.json',dict(error=traceback.format_exc(),progress=progress,automatic_retry=False))
        ledger(out,jobcap,prior);raise
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)


def evaluate_job(registration,checkpoint,role,out,acceptance=False):
    read_requirements()
    from toydrive.runtime import configure
    runtime=configure('cuda')
    from .workers import start_pool,evaluate
    from task_scenarios_v1.manifest import rows_for_role
    reg,manifest=load_registration(registration)
    if role not in ('DEV','TEST_ID','TEST_OOD'):raise ValueError('Choose one evaluation role')
    state,_,cfg,settings,progress,c=load_checkpoint(resolve(checkpoint),reg['plan'])
    seed=c['provenance']['seed'];method=cfg.method
    if method not in reg['plan']['methods'] or seed not in reg['plan']['seeds']:raise ValueError('Unregistered model')
    plan=reg['plan']
    mark=(progress['train_steps'] if plan.get('train_steps') else progress['round']) if plan['mode']=='online' else progress['gradient_updates']
    expected=plan.get('evaluation_marks',[plan.get('train_steps',plan['rounds']) if plan['mode']=='online' else plan['offline_updates']])
    if mark not in expected:raise ValueError('Only predeclared budget models may enter this evaluator')
    out=new_output(out);pool=None;scenes=rows_for_role(manifest,role);frozen=state_hash(state)
    if acceptance:
        if not plan.get('acceptance'):raise ValueError('Short evaluation is acceptance-only')
        first={}
        for scene in scenes:first.setdefault(scene['family'],scene)
        scenes=list(first.values())
    write_json(out/'registration.json',dict(role=role,method=method,seed=seed,runtime=runtime,
        checkpoint=str(resolve(checkpoint)),checkpoint_seal_sha256=sha(resolve(checkpoint)/'seal.json'),
        manifest_sha256=manifest['manifest_sha256'],provenance=c['provenance'],
        actor_extraction=cfg.extraction if method=='FISOR' else 'native_actor',episodes=len(scenes),
        control_cap=len(scenes)*1000,training_updates=0,replay_writes=0))
    try:
        pool,_,workers=start_pool(settings);write_json(out/'workers.json',dict(workers=workers))
        rows=evaluate(pool,state,cfg,scenes,out/'episodes',seed,out/'STOP')
        if state_hash(state)!=frozen:raise ValueError('Frozen state changed')
        account=ledger(out,len(scenes)*1000)
        write_json(out/'result.json',dict(status='BASELINE_EVALUATION_COMPLETE',rows=rows,
            seed=seed,method=method,role=role,manifest_sha256=manifest['manifest_sha256'],state_hash=frozen,
            interaction=account,provenance=c['provenance'],training_updates=0,replay_writes=0))
        pool.shutdown(wait=True);pool=None;seal(out)
    except BaseException:
        (out/'STOP').touch();write_json(out/'failure.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('train','evaluate'))
    p.add_argument('--registration',required=True);p.add_argument('--out',required=True)
    p.add_argument('--method');p.add_argument('--seed',type=int);p.add_argument('--resume')
    p.add_argument('--checkpoint');p.add_argument('--role',choices=('DEV','TEST_ID','TEST_OOD'))
    p.add_argument('--acceptance',action='store_true')
    p.add_argument('--stop-at',type=int)
    a=p.parse_args()
    if a.stage=='train':
        if a.method is None or a.seed is None:p.error('Training requires method and seed')
        train(a.registration,a.method,a.seed,a.out,a.resume,a.stop_at)
    else:
        if a.checkpoint is None or a.role is None:p.error('Evaluation requires checkpoint and role')
        evaluate_job(a.registration,a.checkpoint,a.role,a.out,a.acceptance)
