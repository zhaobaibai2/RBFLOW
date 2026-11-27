"""Ordinary Flow -> frozen-policy critic alignment -> matched method branches."""
from pathlib import Path
from dataclasses import asdict,replace
import copy
import json
import os
import traceback
import numpy as np


DEFAULTS=dict(pretrain_rounds=12,alignment_rounds=3,episodes_per_round=24,updates=400,
    batch_size=128,weight_temperature=1.,exploration_fraction=.5,replay_capacity=50000,
    risk_auxiliary=True,risk_interval=3,integration_only=False,
    min_base_success=.15,min_base_progress_gain=.1,min_event_branches=3,min_safe_branches=3,
    max_risk_brier=.25,min_q_pair_accuracy=.55,
    max_stage_a_steps=500000,max_stage_b_steps=300000)


def validate_settings(raw):
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown stage setting')
    settings=dict(DEFAULTS,**raw)
    for name,default in DEFAULTS.items():
        value=settings[name]
        if isinstance(default,bool):
            if type(value) is not bool:raise ValueError('Stage boolean required: '+name)
        elif isinstance(default,int):
            if type(value) is not int or value<1:raise ValueError('Stage positive integer required: '+name)
        elif not isinstance(value,(int,float)) or not np.isfinite(value) or value<0:
            raise ValueError('Invalid stage setting: '+name)
    if settings['weight_temperature']<=0 or settings['exploration_fraction']>1:
        raise ValueError('Invalid CFM weighting/exploration')
    return settings


def scene_rows(seed,namespace,count,families):
    rng=np.random.default_rng(np.random.SeedSequence([seed,namespace,0x535441]))
    ids=namespace*1000000+rng.choice(1000000,count,replace=False)
    return [dict(seed=int(v),family=families[i%len(families)]) for i,v in enumerate(ids)]


def append_replay(previous,data,capacity):
    if previous is None:return {k:v[-capacity:] for k,v in data.items()}
    return {k:np.concatenate((previous[k],data[k]))[-capacity:] for k in data}


def evaluator_diagnostics(state,batch,cfg):
    import jax.numpy as jnp
    from . import kernels as K
    b=batch.arrays;actions=np.asarray(b['actions']);x=np.asarray(b['x'])
    xx=jnp.broadcast_to(jnp.asarray(x)[:,None],actions.shape[:-1]+(cfg.obs_dim,))
    q=np.asarray(K.c.q_score(state['q'],xx,jnp.asarray(actions)))
    _,mean,_=K.a.risk_components(state['risk'],state['prior'],xx,jnp.asarray(actions),cfg,state['risk_calibration'])
    pred=np.asarray(mean)[...,-1];known=b['cdf_known'][...,-1];actual=b['has_event'].astype(float)
    pairs=[];contrasts=[]
    for i in range(len(x)):
        for j in range(actions.shape[1]):
            for k in range(j):
                if b['q_valid'][i,j] and b['q_valid'][i,k] and abs(b['returns'][i,j]-b['returns'][i,k])>.1:
                    pairs.append(bool((q[i,j]-q[i,k])*(b['returns'][i,j]-b['returns'][i,k])>0))
                if known[i,j] and known[i,k] and actual[i,j]!=actual[i,k]:
                    contrasts.append(float(((pred[i,j]-pred[i,k])-(actual[i,j]-actual[i,k]))**2))
    return dict(actor_hash=batch.actor_hash,critic_hash=K.critic_hash(state),
        known_branches=int(known.sum()),event_branches=int((actual.astype(bool)&known).sum()),
        safe_known_branches=int((~actual.astype(bool)&known).sum()),
        risk_brier=float(np.mean((pred[known]-actual[known])**2)) if known.any() else None,
        informative_q_pairs=len(pairs),q_pair_accuracy=float(np.mean(pairs)) if pairs else None,
        informative_risk_pairs=len(contrasts),risk_contrast_rmse=float(np.sqrt(np.mean(contrasts))) if contrasts else None,
        q_rmse=float(np.sqrt(np.mean((q[b['q_valid']]-b['returns'][b['q_valid']])**2))),
        raw_branch_fraction_positive_throttle=float((actions[:,:cfg.branch_actions//2,1]>0).mean()),
        scope='held-out parents; frozen continuation; correlated branches are not independent episodes')


def run(plan,out,seed):
    from .config import Algorithm,Environment
    from .environment import RoadEnv
    from . import kernels as K
    from .collect import collect
    from .rollouts import collect_rollouts
    from .foundation import fit_ordinary,fit_auxiliary_risk
    from .evaluate import evaluate
    from .storage import write_json,save_npz,save_state,seal,read,lock
    from .runtime import snapshot,source_fingerprints
    from .handoff import export_bundle
    from . import study
    settings=plan['stages'];out=Path(out);out.mkdir(parents=True,exist_ok=False)
    workers=int(os.environ.get('TOYDRIVE_ENV_WORKERS','1'))
    if workers<2:raise ValueError('Three-stage local runs require concurrent environments within each lane')
    env=RoadEnv(Environment(**plan['environment']),plan['max_interactions'])
    history=[];state=None
    try:
        obs,_=env.reset(9999999,'clear')
        cfg=replace(Algorithm(**plan['algorithm']),obs_dim=len(obs),seed=seed)
        state=K.initialize(cfg);families=env.cfg.families
        write_json(out/'registration.json',dict(plan=plan,seed=seed,algorithm=asdict(cfg),
            runtime=snapshot(),sources=source_fingerprints(),observation=env.obs_contract,
            actor_kernel='toydrive.kernels.c.flow',ordinary_objective='reward_weighted_conditional_flow_matching'))
        monitor=scene_rows(seed,6,plan['evaluation_episodes_per_family']*len(families),families)
        final_scenes=scene_rows(seed,8,len(monitor),families)
        save_state(out/'random_initial.npz',state,dict(seed=seed,stage='before_A'))
        initial=evaluate(env,state,cfg,monitor,out/'random_evaluation',plan['visual_episodes_per_family'],plan['gif_stride'],900001)
        replay=None;a_count=0
        a_scenes=scene_rows(seed,0,settings['pretrain_rounds']*settings['episodes_per_round'],families)
        risk_scenes=scene_rows(seed,1,settings['pretrain_rounds']*cfg.parents,families)
        for r in range(settings['pretrain_rounds']):
            directory=out/'stage_a'/f'round_{r+1:03d}';directory.mkdir(parents=True)
            before=env.total_steps;actor=K.c.digest(state['actor'])
            reserve=settings['episodes_per_round']*env.cfg.max_steps
            do_risk=settings['risk_auxiliary'] and r%settings['risk_interval']==0
            if do_risk:reserve+=cfg.parents*env.cfg.max_steps*(1+2*cfg.branch_actions)
            if a_count+reserve>settings['max_stage_a_steps']:raise RuntimeError('Stage A step ceiling reached before next complete batch')
            data,episodes=collect_rollouts(env,state,cfg,a_scenes[r*settings['episodes_per_round']:(r+1)*settings['episodes_per_round']],
                directory/'rollouts',r,workers,settings['exploration_fraction'])
            replay=append_replay(replay,data,settings['replay_capacity'])
            if do_risk:
                risk_batch=collect(env,state,cfg,r,risk_scenes[r*cfg.parents:(r+1)*cfg.parents],directory/'risk_branches',workers)
                state,risk_logs=fit_auxiliary_risk(state,risk_batch,cfg,r)
                save_npz(directory/'risk_logs.npz',logs=risk_logs)
            state,logs,ordinary=fit_ordinary(state,replay,cfg,r,settings)
            a_count+=env.total_steps-before
            save_state(directory/'checkpoint.npz',state,dict(stage='A',round=r,seed=seed))
            save_npz(directory/'replay.npz',**replay);save_npz(directory/'ordinary_logs.npz',logs=logs)
            report=evaluate(env,state,cfg,monitor,directory/'evaluation',plan['visual_episodes_per_family'],plan['gif_stride'],900001)
            receipt=dict(stage='A',round=r+1,actor_before=actor,actor_after=K.c.digest(state['actor']),
                train_steps=a_count,ordinary=ordinary,monitor=report['overall'],
                evaluation_attempted={k:v for k,v in env.attempts.items() if k.startswith('evaluation')})
            write_json(directory/'receipt.json',receipt);seal(directory);history.append(receipt)
            write_json(out/'status.json',dict(stage='A',round=r+1,train_steps=a_count,monitor=report['overall']))
            print(json.dumps(dict(seed=seed,**receipt)),flush=True)
        # Full A checkpoint and replay are retained, even though stage C resets
        # actor Adam once. Stage B cannot modify the actor or its Adam state.
        frozen_actor=K.c.digest((state['actor'],state['actor_opt']))
        prior=K.c.digest(state['prior']);state=dict(state,q_opt=K.c.adam_init(state['q']))
        b_count=0;b_scenes=scene_rows(seed,2,settings['alignment_rounds']*cfg.parents,families)
        for r in range(settings['alignment_rounds']):
            directory=out/'stage_b'/f'round_{r+1:03d}';directory.mkdir(parents=True)
            reserve=cfg.parents*env.cfg.max_steps*(1+2*cfg.branch_actions)
            if b_count+reserve>settings['max_stage_b_steps']:raise RuntimeError('Stage B step ceiling reached')
            before=env.total_steps
            batch=collect(env,state,cfg,r,b_scenes[r*cfg.parents:(r+1)*cfg.parents],directory/'branches',workers)
            state,logs,_=K.fit_evaluators(state,batch,cfg,'stepwise_recover')
            b_count+=env.total_steps-before
            if frozen_actor!=K.c.digest((state['actor'],state['actor_opt'])) or prior!=K.c.digest(state['prior']):
                raise AssertionError('Stage B changed frozen actor, actor Adam, or fixed prior')
            save_state(directory/'checkpoint.npz',state,dict(stage='B',round=r,seed=seed))
            save_npz(directory/'logs.npz',logs=logs)
            write_json(directory/'receipt.json',dict(actor_hash=K.c.digest(state['actor']),train_steps=b_count,
                diagnostics=evaluator_diagnostics(state,batch,cfg)))
            seal(directory)
        # New parents, never used for fitting or early stopping of the critics.
        before=env.total_steps
        held=collect(env,state,cfg,settings['alignment_rounds'],scene_rows(seed,3,cfg.parents,families),out/'alignment_validation',workers)
        b_validation_steps=env.total_steps-before
        diagnostics=evaluator_diagnostics(state,held,cfg)
        last=history[-1]['monitor'];gain=last['net_route_completion']-initial['overall']['net_route_completion']
        reasons=[]
        if last['success']<settings['min_base_success']:reasons.append('base_success_below_registered_threshold')
        if gain<settings['min_base_progress_gain']:reasons.append('base_progress_gain_insufficient')
        if diagnostics['event_branches']<settings['min_event_branches']:reasons.append('too_few_heldout_events')
        if diagnostics['safe_known_branches']<settings['min_safe_branches']:reasons.append('too_few_heldout_safe_branches')
        if diagnostics['risk_brier'] is None or diagnostics['risk_brier']>settings['max_risk_brier']:reasons.append('risk_probability_scale_not_ready')
        if diagnostics['q_pair_accuracy'] is None or diagnostics['q_pair_accuracy']<settings['min_q_pair_accuracy']:reasons.append('q_action_ranking_not_ready')
        provenance=dict(seed=seed,qualified=not reasons,reasons=reasons,diagnostics=diagnostics,
            base_metrics=last,initial_metrics=initial['overall'],net_progress_gain=gain,
            pretrain_steps=a_count,critic_alignment_steps=b_count,alignment_validation_steps=b_validation_steps,
            stage_ab_environment_attempted=dict(env.attempts),actor_preserved_during_B=True,
            auxiliary_risk=settings['risk_auxiliary'],integration_only=settings['integration_only'])
        write_json(out/'readiness.json',provenance)
        bundle=export_bundle(out/'aligned_base',state,cfg,env.cfg,env.obs_contract,held.arrays['x'][:8],provenance,replay=replay)
        base_final=evaluate(env,state,cfg,final_scenes,out/'frozen_base_final',plan['visual_episodes_per_family'],plan['gif_stride'],900002)
        write_json(out/'stage_ab_costs.json',dict(attempted=env.attempts,completed=env.counts))
        env.close();env=None
        if reasons and not settings['integration_only']:
            write_json(out/'result.json',dict(status='BASE_NOT_QUALIFIED',readiness=provenance,branches={},
                frozen_base_final=base_final['overall']))
            return
        results={}
        for recipe in ('stepwise_recover','no_risk_matched','frozen_target_matched','ordinary_flow'):
            branch=out/'stage_c'/recipe
            study.initialize(plan,branch,seed,recipe,base_checkpoint=bundle)
            study.train(branch)
            results[recipe]=read(branch/'result.json')
        costs={name:dict(pretrain=a_count,critic_alignment=b_count,
            method=sum(v for k,v in result['environment_attempted'].items() if k.startswith('train')),
            method_evaluation=sum(v for k,v in result['environment_attempted'].items() if k.startswith('evaluation')),
            alignment_validation=b_validation_steps) for name,result in results.items()}
        for cost in costs.values():cost['total_train']=cost['pretrain']+cost['critic_alignment']+cost['method']
        write_json(out/'cost_comparison.json',dict(branches=costs,equal_interaction_budget=False,
            interpretation='Development run; compare measured steps, not equal-round performance claims'))
        write_json(out/'result.json',dict(status='INTEGRATION_ONLY_NOT_METHOD_PASS' if reasons else 'THREE_STAGE_COMPLETE_NOT_METHOD_CERTIFIED',
            readiness=provenance,branches=results,frozen_base_final=base_final['overall']))
        links=['<a href="random_evaluation/index.html">Random policy</a>',
               f'<a href="stage_a/round_{settings["pretrain_rounds"]:03d}/evaluation/index.html">Pretrained policy</a>',
               '<a href="frozen_base_final/index.html">Frozen base final</a>']
        links += [f'<a href="stage_c/{name}/index.html">{name}</a>' for name in results]
        (out/'index.html').write_text('<meta charset="utf-8"><h1>Same-scene stage comparison</h1>'+'<br>'.join(links))
    except BaseException:
        write_json(out/'failure.json',dict(error=traceback.format_exc(),history=history,
            environment_attempted=env.attempts if env is not None else None))
        raise
    finally:
        if env is not None:env.close()
