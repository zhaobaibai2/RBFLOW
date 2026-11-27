"""Registered initialization, round-boundary continuation and full-state delivery."""
from dataclasses import asdict,replace
from pathlib import Path
import copy
import json
import os
import shutil
import traceback
import numpy as np
from .config import Algorithm,Environment,identity,SOURCE_COMMIT
from .storage import read,write_json,save_npz,save_state,load_state,verify,seal,lock
from .environment import RoadEnv
from .runtime import source_fingerprints,snapshot
from . import kernels as K
from .collect import collect
from .evaluate import evaluate


def scenario_sets(plan,seed):
    cfg=plan['algorithm'];families=plan['environment']['families'];rounds=plan['rounds'];parents=cfg['parents']
    if 'stages' in plan:
        from .stages import scene_rows
        rows=scene_rows(seed,4,rounds*parents,families)
        n=plan['evaluation_episodes_per_family']*len(families)
        return dict(train=[rows[r*parents:(r+1)*parents] for r in range(rounds)],
            monitor=scene_rows(seed,6,n,families),final=scene_rows(seed,8,n,families),
            semantics='A/B/C disjoint scene namespaces; common monitor and final across branches')
    rng=np.random.default_rng(np.random.SeedSequence([seed,0x504C414E]))
    train_ids=rng.choice(4000000,size=rounds*parents,replace=False)
    n=plan['evaluation_episodes_per_family']*len(families)
    monitor_ids=6000000+rng.choice(1000000,size=n,replace=False)
    final_ids=8000000+rng.choice(1000000,size=n,replace=False)
    def rows(ids): return [dict(seed=int(value),family=families[i%len(families)]) for i,value in enumerate(ids)]
    return dict(train=[rows(train_ids[r*parents:(r+1)*parents]) for r in range(rounds)],
                monitor=rows(monitor_ids),final=rows(final_ids),
                semantics='scene seeds control obstacle layouts; native road map seed is fixed zero')


def initialize(plan,out,seed,recipe,base_checkpoint=None):
    out=Path(out)
    if seed not in plan['seeds'] or recipe not in plan['recipes']: raise ValueError('Job not present in plan')
    out.mkdir(parents=True,exist_ok=False);env=None
    try:
        env=RoadEnv(Environment(**plan['environment']),budget=plan['max_interactions'])
        obs,_=env.reset(9999999,'clear')
        cfg=replace(Algorithm(**plan['algorithm']),obs_dim=len(obs),seed=seed)
        if base_checkpoint is None:
            state=K.initialize(cfg);initialization=dict(kind='random_initialization')
        else:
            from .handoff import import_bundle
            state,initialization=import_bundle(base_checkpoint,cfg,env.cfg,env.obs_contract,
                allow_unqualified=plan.get('stages',{}).get('integration_only',False))
        frozen=copy.deepcopy(plan);frozen['algorithm']=asdict(cfg)
        registration=dict(schema='toydrive-study-v1',source_commit=SOURCE_COMMIT,plan=frozen,recipe=recipe,
                          seed=seed,runtime=snapshot(),sources=source_fingerprints(),observation=env.obs_contract,
                          initialization=initialization,
                          native_environment=env.native_config,numerical_sources=K.RECEIPTS,
                          source_method='latest_soft_pstar_actual_endpoint_recovery',
                          adaptation='native sensors, censor masks, actual terminals; no thermal simulator imports')
        registration['id']=identity(registration)
        write_json(out/'registration.json',registration)
        write_json(out/'scenes.json',scenario_sets(frozen,seed))
        save_state(out/'initial.npz',state,dict(registration=registration['id'],round=-1,actor_hash=K.c.digest(state['actor'])))
        source_root=Path(__file__).parent
        for rel in registration['sources']:
            target=out/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source_root/rel,target)
        # The initialization seal covers only this immutable input package.
        immutable=out/'inputs';immutable.mkdir()
        for name in ('registration.json','scenes.json','initial.npz'):shutil.copy2(out/name,immutable/name)
        if base_checkpoint is not None:shutil.copytree(base_checkpoint,immutable/'base_checkpoint')
        seal(immutable)
        write_json(out/'status.json',dict(status='INITIALIZED_NOT_TRAINED',registration=registration['id']))
    except BaseException:
        write_json(out/'init_failure.json',dict(error=traceback.format_exc(),status='INITIALIZATION_FAILED'))
        raise
    finally:
        if env is not None:env.close()
    return registration


def check_registration(out):
    out=Path(out);verify(out/'inputs')
    for name in ('registration.json','scenes.json','initial.npz'):
        if (out/name).read_bytes()!=(out/'inputs'/name).read_bytes(): raise ValueError('Changed study input: '+name)
    reg=read(out/'registration.json'); value=dict(reg);value.pop('id')
    if identity(value)!=reg['id']: raise ValueError('Registration identity mismatch')
    if reg['sources']!=source_fingerprints(): raise ValueError('Source changed; create a new study, do not resume')
    if reg['runtime']!=snapshot(): raise ValueError('Runtime/device/affinity changed; use a separately registered study')
    return reg


def train(out):
    out=Path(out)
    env_workers=int(os.environ.get('TOYDRIVE_ENV_WORKERS','1'))
    if env_workers<1:raise ValueError('TOYDRIVE_ENV_WORKERS must be positive')
    with lock(out):
        reg=check_registration(out);plan=reg['plan'];cfg=Algorithm(**plan['algorithm']);recipe=reg['recipe']
        scenes=read(out/'scenes.json');env=RoadEnv(Environment(**plan['environment']),plan['max_interactions'])
        try:
            state,meta=load_state(out/'initial.npz')
            if meta['registration']!=reg['id'] or K.c.digest(state['actor'])!=meta['actor_hash']:
                raise ValueError('Initial model identity changed')
            static=None;history=[];ordinary_replay=None
            base_replay=out/'inputs/base_checkpoint/ordinary_replay.npz'
            if recipe=='ordinary_flow' and base_replay.exists():
                with np.load(base_replay,allow_pickle=False) as f:ordinary_replay={k:f[k] for k in f.files}
            if (out/'initial_evaluation').exists():
                verify(out/'initial_evaluation');initial=read(out/'initial_evaluation/results.json')
                verify(out/'initial_costs');costs=read(out/'initial_costs/value.json');env.counts=costs['completed'];env.attempts=costs['attempted']
            else:
                initial=evaluate(env,state,cfg,scenes['monitor'],out/'initial_evaluation',
                     plan['visual_episodes_per_family'],plan['gif_stride'],stream=900001)
                (out/'initial_costs').mkdir();write_json(out/'initial_costs/value.json',dict(completed=env.counts,attempted=env.attempts));seal(out/'initial_costs')
            for r in range(plan['rounds']):
                rd=out/f'round_{r+1:03d}'
                if rd.exists():
                    verify(rd);rec=read(rd/'receipt.json')
                    if rec['registration']!=reg['id'] or rec['before_state']!=K.c.digest(state):
                        raise ValueError('Round lineage mismatch')
                    new,meta=load_state(rd/'checkpoint.npz')
                    if K.c.digest(new)!=rec['after_state'] or meta['registration']!=reg['id'] or meta['round']!=r:
                        raise ValueError('Round checkpoint identity mismatch')
                    state=new;env.counts=rec['environment_completed'];env.attempts=rec['environment_attempted']
                    if r==0 and recipe.startswith('frozen_target'):static=_load_target(rd)
                    if recipe=='ordinary_flow':
                        with np.load(rd/'replay.npz',allow_pickle=False) as f:ordinary_replay={k:f[k] for k in f.files}
                    history.append(rec);continue
                if (out/'STOP').exists():
                    write_json(out/'status.json',dict(status='PAUSED_AT_ROUND_BOUNDARY',next_round=r+1));return
                rd.mkdir();before_state=K.c.digest(state);actor_before=K.c.digest(state['actor']);before_optim=K.c.digest(state['actor_opt'])
                q_before=int(state['q_opt'][2]);risk_before=np.asarray(state['risk_opt'][2]).copy()
                critic_source='current_round_fit';target_meta=None;calibration=None
                if recipe=='ordinary_flow':
                    from .rollouts import collect_rollouts
                    from .foundation import fit_ordinary
                    from .stages import append_replay,scene_rows
                    settings=plan['stages'];n=cfg.parents*(1+cfg.branch_actions)
                    ordinary_scenes=scene_rows(cfg.seed,5,plan['rounds']*n,env.cfg.families)[r*n:(r+1)*n]
                    data,_=collect_rollouts(env,state,cfg,ordinary_scenes,rd/'collection',r,env_workers,
                                           settings['exploration_fraction'],phase='train_ordinary_continuation')
                    ordinary_replay=append_replay(ordinary_replay,data,settings['replay_capacity'])
                    state,actor_logs,optimizer=fit_ordinary(state,ordinary_replay,cfg,r,settings)
                    critic_logs=actor_logs[:,1:2];save_npz(rd/'replay.npz',**ordinary_replay)
                else:
                    batch=collect(env,state,cfg,r,scenes['train'][r],rd/'collection',env_workers=env_workers)
                    save_npz(rd/'data.npz',**batch.arrays)
                    if r==0 and reg.get('initialization',{}).get('kind')=='aligned_base_checkpoint':
                        critic_source='aligned_handoff';critic_logs=np.zeros((0,5),np.float32)
                        if K.critic_hash(state)!=reg['initialization']['provenance']['critic_hash']:
                            raise ValueError('First target did not use aligned base evaluators')
                    else:state,critic_logs,calibration=K.fit_evaluators(state,batch,cfg,recipe)
                    target=static if static is not None else K.build_target(state,batch,cfg,recipe)
                    if r==0 and recipe.startswith('frozen_target'):static=target
                    save_npz(rd/'target.npz',**target.arrays)
                    target_meta={name:getattr(target,name) for name in ('actor_hash','critic_hash','config_hash','array_hash','round_index','mode')}
                    write_json(rd/'target.json',target_meta)
                    state,actor_logs,optimizer=K.fit_policy(state,target,cfg,recipe,r)
                    write_json(rd/'target_diagnostics.json',dict(
                        q_mean_action_range=float(np.ptp(target.arrays['q'],axis=1).mean()),
                        probability_tv_from_uniform=float((.5*np.abs(target.arrays['p']-1/cfg.particles).sum(1)).mean()),
                        target_rms=float(np.sqrt(np.mean((target.arrays['target']-target.arrays['old_actions'])**2))),
                        unique_target_fraction=float(np.mean([len(np.unique(row))/cfg.particles for row in target.arrays['indices']]))))
                    after=K.endpoints(state['actor'],target.arrays['x'],target.arrays['noise'],cfg)
                    save_npz(rd/'extraction_diagnostics.npz',before=target.arrays['old_actions'],
                        weighted_target=target.arrays['target'],after=after,probability=target.arrays['p'])
                K.finite(state)
                save_npz(rd/'optimizer_logs.npz',critic=critic_logs,actor=actor_logs)
                save_state(rd/'checkpoint.npz',state,dict(registration=reg['id'],round=r,actor_hash=K.c.digest(state['actor'])))
                report=evaluate(env,state,cfg,scenes['monitor'],rd/'evaluation',
                    plan['visual_episodes_per_family'],plan['gif_stride'],stream=900001)
                rec=dict(registration=reg['id'],round=r+1,before_state=before_state,after_state=K.c.digest(state),
                         labels_actor=actor_before,actor_before=actor_before,actor_after=K.c.digest(state['actor']),
                         actor_opt_before=before_optim,actor_opt_after=K.c.digest(state['actor_opt']),
                         target=target_meta,target_rebuilt=not (recipe.startswith('frozen_target') and r>0),
                         calibration=calibration,optimizer=optimizer,evaluation=report['overall'],
                         critic_source=critic_source,critic_attempts=len(critic_logs),q_optimizer_count=int(state['q_opt'][2])-q_before,
                         risk_optimizer_counts=(np.asarray(state['risk_opt'][2])-risk_before).tolist(),actor_updates=len(actor_logs),
                         environment_completed=dict(env.counts),environment_attempted=dict(env.attempts))
                write_json(rd/'receipt.json',rec);seal(rd);history.append(rec)
                write_json(out/'status.json',dict(status='TRAINING_IN_PROGRESS',completed_rounds=r+1,
                                                expected_rounds=plan['rounds'],latest_metrics=report['overall']))
                print(json.dumps(dict(round=r+1,recipe=recipe,seed=cfg.seed,metrics=report['overall'])),flush=True)
            if (out/'final_evaluation').exists():
                verify(out/'final_evaluation');final=read(out/'final_evaluation/results.json')
                verify(out/'final_costs');costs=read(out/'final_costs/value.json');env.counts=costs['completed'];env.attempts=costs['attempted']
            else:
                final=evaluate(env,state,cfg,scenes['final'],out/'final_evaluation',
                        plan['visual_episodes_per_family'],plan['gif_stride'],stream=900002)
                (out/'final_costs').mkdir();write_json(out/'final_costs/value.json',dict(completed=env.counts,attempted=env.attempts));seal(out/'final_costs')
            result=dict(status='COMPLETE_NOT_PERFORMANCE_CERTIFIED',registration=reg['id'],recipe=recipe,seed=cfg.seed,
                        initialization=reg.get('initialization'),
                        initial_monitor_metrics=initial['overall'],final_independent_metrics=final['overall'],
                        final_per_family=final['per_family'],rounds=plan['rounds'],history=history,
                        environment_completed=env.counts,environment_attempted=env.attempts,
                        no_metadrive_formal_test_or_policy_deployment=True)
            write_json(out/'result.json',result);write_json(out/'status.json',dict(status=result['status']))
            links=['<li><a href="initial_evaluation/index.html">Initial policy</a></li>']
            links += [f'<li><a href="round_{i:03d}/evaluation/index.html">Round {i}</a></li>' for i in range(1,plan['rounds']+1)]
            links += ['<li><a href="final_evaluation/index.html">Disjoint final evaluation</a></li>']
            (out/'index.html').write_text('<meta charset="utf-8"><h1>ToyDrive recorded evaluations</h1><ul>'+''.join(links)+'</ul>')
        except BaseException:
            write_json(out/'failure.json',dict(error=traceback.format_exc(),environment_completed=env.counts,
                      environment_attempted=env.attempts,status='FAILED_NOT_PASSED'))
            raise
        finally:
            env.close()


def _load_target(rd):
    with np.load(Path(rd)/'target.npz',allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    return K.Target(arrays=arrays,**read(Path(rd)/'target.json'))
