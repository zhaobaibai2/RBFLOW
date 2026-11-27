"""Step-budgeted base training, explicit realignment and Raw p-star comparison."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
METHODS=('full_cfm','no_risk_cfm','frozen_target_cfm','ordinary_flow')
DEFAULTS=dict(base_steps=200000,alignment_steps=100000,method_steps=300000,
    collect_steps=2400,learning_starts=5000,updates_per_transition=.25,update_chunk=64,
    batch_size=256,replay_capacity=100000,success_replay_fraction=.25,
    exploration_fraction=.25,eval_interval=25000,monitor_per_family=16,
    final_per_family=32,validation_parents=64,min_base_success=.5,
    min_q_accuracy=.65,max_q_difference_relative_rmse=1.0,
    min_risk_pairs=50,min_risk_parents=8,min_risk_accuracy=.65,min_brier_skill=0.,
    alignment_repeats=1,validation_repeats=1,challenge_fraction=.25,
    challenge_validation_parents=16,occupancy_windows=8,scene_namespace=20)


def read_plan(path):
    raw=json.loads(Path(path).read_text())
    if set(raw)-{'environment','algorithm','seeds','steps'}:raise ValueError('Unknown compact plan key')
    given=raw.get('steps',{})
    if set(given)-set(DEFAULTS):raise ValueError('Unknown step setting')
    settings=dict(DEFAULTS,**given)
    for name,default in DEFAULTS.items():
        value=settings[name]
        if type(default) is int:
            if type(value) is not int or value<1:raise ValueError('Positive integer required: '+name)
        elif type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError('Finite nonnegative setting required: '+name)
    for name in ('success_replay_fraction','exploration_fraction','min_base_success','min_q_accuracy','min_risk_accuracy','challenge_fraction'):
        if settings[name]>1:raise ValueError('Fraction outside [0,1]: '+name)
    if settings['success_replay_fraction']>=1 or settings['updates_per_transition']<=0 or settings['challenge_fraction']>=1:
        raise ValueError('Replay/update/natural-parent setting invalid')
    if not 20<=settings['scene_namespace']<=2000:raise ValueError('Use a new explicit scene namespace in [20,2000]')
    seeds=raw.get('seeds',[8107,8209,8311])
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):raise ValueError('Unique nonnegative seeds required')
    return dict(raw,seeds=seeds,steps=settings)


def compact_scenes(seed,families,stream,offset,n,namespace):
    if not 0<=stream<10 or offset<0 or n<0 or offset+n>1000000:
        raise ValueError('Scenario stream or offset outside registered seed range')
    # RoadEnv accepts identities below ten million. Reserve one million seeds
    # per phase and shift each new study namespace inside its phase block.
    return [dict(seed=stream*1000000+(namespace*10007+
        (offset+i)*104729+seed*1009)%1000000,
        family=families[(offset+i)%len(families)]) for i in range(n)]


def matrix(args,plan):
    """Keep the existing three GPU lanes and concurrent CPU environment workers."""
    profile=json.loads(Path(args.resource_profile).read_text())
    groups=profile['cpu_affinities'];available=set(os.sched_getaffinity(0));cpus=[v for group in groups for v in group]
    if (profile['platform']!='cuda' or profile['gpu_workers']!=3 or len(groups)!=3
        or len(cpus)!=len(set(cpus)) or not set(cpus)<=available or profile['environment_workers_per_gpu_worker']<2):
        raise ValueError('Invalid local concurrent resource profile')
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    pending=[(seed,method) for seed in plan['seeds'] for method in (METHODS if args.phase=='compare' else ('base',))]
    active={};results=[]
    try:
        while pending or active:
            for lane in range(3):
                if lane in active or not pending:continue
                seed,method=pending.pop(0);job=out/str(seed)/method;job.parent.mkdir(parents=True,exist_ok=True)
                phase='improve' if args.phase=='compare' else args.phase
                command=[profile['python'],'-u','-m','toydrive.step_train','--config',str(Path(args.config).resolve()),
                    '--out',str(job),'--phase',phase,'--method',method,'--seed',str(seed),
                    '--cpu-affinity',','.join(map(str,groups[lane]))]
                if phase!='base':command+=['--base-source',str(Path(args.base_source).resolve()/str(seed)/'base'/'aligned_base')]
                if args.allow_unqualified:command.append('--allow-unqualified')
                env=dict(os.environ,JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE=str(profile['gpu_preallocate']).lower(),
                    XLA_PYTHON_CLIENT_MEM_FRACTION=str(profile['gpu_fraction_per_worker']),
                    TOYDRIVE_ENV_WORKERS=str(profile['environment_workers_per_gpu_worker']),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                log=(job.parent/(method+'.log')).open('x')
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[lane]=(proc,log,seed,method,job)
            for lane,(proc,log,seed,method,job) in list(active.items()):
                code=proc.poll()
                if code is None:continue
                log.close();entry=dict(seed=seed,method=method,exit_code=code,path=str(job))
                if (job/'result.json').exists():entry['result']=json.loads((job/'result.json').read_text())
                results.append(entry);del active[lane]
                (out/'matrix.json').write_text(json.dumps(dict(results=results,pending=len(pending),active=len(active)),indent=2)+'\n')
            if active:time.sleep(1)
    finally:
        for proc,log,*_ in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            log.close()
        (out/'matrix.json').write_text(json.dumps(dict(results=results,pending=len(pending),
            interrupted_jobs=[dict(seed=v[2],method=v[3]) for v in active.values()]),indent=2)+'\n')
    return 1 if any(r['exit_code'] for r in results) else 0


def diagnostics(state,held,cfg,train_prevalence):
    """Old terminal admission kept; time/repeat diagnostics reported separately."""
    import numpy as np
    import jax.numpy as jnp
    from . import kernels as K
    from .learning import curve_diagnostics
    from .stages import evaluator_diagnostics
    baseline=train_prevalence if isinstance(train_prevalence,dict) else dict(curve=[float(train_prevalence)]*cfg.horizon)
    full=held.arrays
    mask=(full.get('sampling_kind',np.zeros(len(full['x']),int))==0)&(full.get('repeat_index',np.zeros(len(full['x']),int))==0)
    if not mask.any():raise ValueError('Readiness needs independent natural parents')
    b={k:v[mask] for k,v in full.items()}
    natural=K.Batch(b,held.actor_hash,held.round_index,held.tail_hash)
    all_candidates=evaluator_diagnostics(state,natural,cfg)
    # Admission must test the Raw support that p-star can actually reweight.
    # Uniform interventions remain useful TRAINING data / separate diagnostics.
    half=cfg.branch_actions//2
    raw={k:v.copy() for k,v in b.items()}
    raw['q_valid'][:,half:]=False;raw['cdf_known'][:,half:]=False
    result=evaluator_diagnostics(state,K.Batch(raw,held.actor_hash,held.round_index,held.tail_hash),cfg)
    xx=jnp.broadcast_to(jnp.asarray(full['x'])[:,None],full['actions'].shape[:-1]+(cfg.obs_dim,))
    _,all_mean,_=K.a.risk_components(state['risk'],state['prior'],xx,jnp.asarray(full['actions']),cfg,state['risk_calibration'])
    all_mean=np.asarray(all_mean);risk=all_mean[mask,...,-1]
    q=np.asarray(K.c.q_score(state['q'],xx[mask],jnp.asarray(b['actions'])))
    known=np.asarray(b['cdf_known'][...,-1],bool);y=np.asarray(b['has_event'],float)
    pairs=[];parents=set();q_errors=[];q_differences=[]
    for i in range(len(b['x'])):
        for j in range(half):
            for k in range(j):
                if known[i,j] and known[i,k] and y[i,j]!=y[i,k]:
                    pairs.append(float((risk[i,j]-risk[i,k])*(y[i,j]-y[i,k])>0));parents.add(i)
                if b['q_valid'][i,j] and b['q_valid'][i,k]:
                    truth=float(b['returns'][i,j]-b['returns'][i,k])
                    q_errors.append(((q[i,j]-q[i,k])-truth)**2);q_differences.append(truth**2)
    curves=curve_diagnostics(held,all_mean,baseline)
    # Match candidate distribution: Raw validation half vs Raw training baseline.
    half=cfg.branch_actions//2;k=known[:,:half];raw_y=y[:,:half];raw_p=risk[:,:half]
    rb=float(np.sum((raw_p-raw_y)**2*k)/max(int(k.sum()),1))
    cb=float(np.sum((raw_y-baseline['curve'][-1])**2*k)/max(int(k.sum()),1))
    safe=known&(y==0);raw_safe=safe[:,:half].any(-1);uniform_safe=safe[:,half:].any(-1)
    result.update(validation_parents=len(b['x']),informative_risk_parents=len(parents),
        risk_pair_accuracy=float(np.mean(pairs)) if pairs else None,
        q_difference_rmse=float(np.sqrt(np.mean(q_errors))) if q_errors else None,
        q_difference_relative_rmse=float(np.sqrt(sum(q_errors)/sum(q_differences))) if sum(q_differences)>1e-12 else None,
        all_candidate_diagnostics=all_candidates,
        legacy_all_candidate_brier=all_candidates['risk_brier'],risk_brier=rb,constant_brier=cb,
        constant_prevalence_from_training=float(baseline['curve'][-1]),brier_skill=1-rb/cb if cb>1e-12 else None,
        baseline=baseline,curves=curves,terminal_admission_repeat=0,
        raw_known_safe_parents=int(raw_safe.sum()),uniform_only_known_safe_parents=int((uniform_safe&~raw_safe).sum()),
        scope='Natural Raw-only action pairs for unchanged thresholds; uniform probes and repeated/time evidence are separate',
        coverage_scope='observed H-window outcomes; not long-term success or a safety certificate')
    return result


def worker(args,plan):
    if args.cpu_affinity:os.sched_setaffinity(0,{int(v) for v in args.cpu_affinity.split(',')})
    import numpy as np
    import jax
    from dataclasses import asdict,replace
    from .config import Algorithm,Environment
    from .environment import RoadEnv
    from . import kernels as K
    from .collect import collect
    from .rollouts import collect_rollouts
    from .foundation import fit_ordinary,append_replay
    from .evaluate import evaluate
    from .handoff import export_bundle,import_bundle,import_for_realignment
    from .storage import write_json,save_state,save_npz
    from .runtime import snapshot,source_fingerprints
    from .learning import EvaluatorPool,curve_diagnostics
    if jax.default_backend()!='gpu':raise RuntimeError('Compact local trainer requires a CUDA GPU backend')
    if args.seed not in plan['seeds']:raise ValueError('Seed absent from registration')
    workers=int(os.environ.get('TOYDRIVE_ENV_WORKERS','6'))
    if workers<2:raise ValueError('Concurrent environment workers required')
    settings=plan['steps'];out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    env=RoadEnv(Environment(**plan.get('environment',{})),budget=None)
    ledger=dict(ordinary=0,alignment=0,method=0,validation=0,evaluation=0)
    history=[];state=None;replay=None;gradient_credit=0.;learner_index=0;cursor=0;batch_index=0;pool=None;initialization=None
    def call(label,fn,*pos,**kw):
        before=env.total_steps
        try:return fn(*pos,**kw)
        finally:ledger[label]+=env.total_steps-before
    def scenes(stream,offset,n):
        return compact_scenes(args.seed,env.cfg.families,stream,offset,n,settings['scene_namespace'])
    def evaluate_at(name,final=False):
        n=(settings['final_per_family'] if final else settings['monitor_per_family'])*len(env.cfg.families)
        result=call('evaluation',evaluate,env,state,cfg,scenes(8 if final else 6,0,n),out/name,1,4,stream=900002 if final else 900001)
        row=dict(train_env_steps=ledger['ordinary']+ledger['alignment']+ledger['method'],costs=dict(ledger),metrics=result['overall'])
        history.append(row);write_json(out/'learning_curve.json',history);print(json.dumps(row),flush=True)
        return result
    def ordinary(cap,label,namespace):
        nonlocal state,replay,gradient_credit,learner_index,cursor,batch_index
        next_eval=settings['eval_interval']
        while ledger[label]<cap:
            if (out/'STOP').exists():raise InterruptedError('STOP requested')
            quota=min(settings['collect_steps'],cap-ledger[label]);n=math.ceil(quota/env.cfg.max_steps)
            rd=out/'ordinary'/f'{batch_index:06d}';rd.mkdir(parents=True);old_steps=ledger[label]
            data,episodes=call(label,collect_rollouts,env,state,cfg,scenes(namespace,cursor,n),rd/'collection',batch_index,
                workers,settings['exploration_fraction'],phase='train_'+label,step_quota=quota)
            cursor+=n;batch_index+=1;replay=append_replay(replay,data,settings['replay_capacity'],settings['success_replay_fraction'])
            warmup=settings['learning_starts'] if args.phase=='base' else 0
            gradient_credit+=(max(0,ledger[label]-warmup)-max(0,old_steps-warmup))*settings['updates_per_transition']
            logs=[];reports=[]
            while gradient_credit>=settings['update_chunk']:
                state,log,report=fit_ordinary(state,replay,cfg,learner_index,dict(updates=settings['update_chunk'],batch_size=settings['batch_size']))
                learner_index+=1;gradient_credit-=settings['update_chunk'];logs.append(log);reports.append(report)
            save_npz(rd/'learner.npz',logs=np.concatenate(logs) if logs else np.zeros((0,7)))
            write_json(rd/'receipt.json',dict(costs=dict(ledger),new_transitions=len(data['x']),learner=reports,
                replay_size=len(replay['x']),safe_success_transitions=int(replay['success'].sum()),gradient_credit=gradient_credit))
            save_state(out/'latest.npz',state,dict(phase=args.phase,costs=dict(ledger)))
            if ledger[label]>=next_eval:
                evaluate_at('monitor_'+str(ledger[label]));next_eval=(ledger[label]//settings['eval_interval']+1)*settings['eval_interval']
        if ledger[label]>cap:raise AssertionError('Ordinary interaction budget exceeded')
    def cumulative_costs():
        previous=initialization['provenance'].get('costs',{}) if initialization else {}
        return {k:ledger[k]+previous.get(k,0) for k in ledger}
    try:
        obs,_=env.reset(9999999,'clear');cfg=replace(Algorithm(**plan.get('algorithm',{})),obs_dim=len(obs),seed=args.seed)
        if cfg.q_tail!='frozen_bootstrap' or cfg.actor_objective!='weighted_cfm':raise ValueError('Compact entry requires frozen_bootstrap and weighted_cfm')
        if args.phase=='base':state=K.initialize(cfg)
        else:
            if args.phase=='realign':state,initialization=import_for_realignment(args.base_source,cfg,env.cfg,env.obs_contract)
            else:state,initialization=import_bundle(args.base_source,cfg,env.cfg,env.obs_contract,args.allow_unqualified)
            with np.load(Path(args.base_source)/'ordinary_replay.npz',allow_pickle=False) as f:replay={k:f[k] for k in f.files}
        write_json(out/'registration.json',dict(schema='toydrive-compact-v3',plan=plan,algorithm=asdict(cfg),phase=args.phase,
            method=args.method,seed=args.seed,runtime=snapshot(),sources=source_fingerprints(),observation=env.obs_contract,
            initialization=initialization,allow_unqualified=args.allow_unqualified,nfe=cfg.nfe,
            learning_steps='ordinary+occupancy+prefix+branch attempted decisions; validation/evaluation excluded',
            deployment='same raw Flow; iid Gaussian each 0.05s decision; no selector'))
        save_state(out/'initial.npz',state,dict(phase=args.phase));initial=evaluate_at('initial_evaluation')
        if args.phase in ('base','realign'):
            if args.phase=='base':ordinary(settings['base_steps'],'ordinary',0)
            base=evaluate_at('base_monitor');frozen=K.c.digest((state['actor'],state['actor_opt'],state['prior']))
            state=dict(state,q_opt=K.c.adam_init(state['q']))
            tail_q=state['q'];pool=EvaluatorPool(K.c.digest(state['actor']),K.c.digest(tail_q))
            save_state(out/'tail_teacher.npz',dict(q=tail_q),dict(actor_hash=pool.actor_hash,tail_hash=pool.tail_hash))
            r=0;offset=0;credit=0.;repeats=settings['alignment_repeats']
            per_parent=env.cfg.max_steps*(1+cfg.branch_actions*repeats)
            while settings['alignment_steps']-ledger['alignment']>=per_parent:
                n=min(cfg.parents,(settings['alignment_steps']-ledger['alignment'])//per_parent)
                rd=out/'alignment'/str(r)
                batch=call('alignment',collect,env,state,cfg,r,scenes(2,offset,n),rd,workers,repeats=repeats,
                    challenge_fraction=settings['challenge_fraction'],windows=settings['occupancy_windows'],tail_q=tail_q)
                offset+=n;pool.add(batch)
                credit+=n*cfg.critic_steps/cfg.parents
                updates=int(credit+1e-10);credit-=updates
                before=K.critic_hash(state)
                state,logs,_=K.fit_evaluators(state,pool.batch(r),cfg,'full_cfm',updates=updates,replay=replay)
                if K.c.digest((state['actor'],state['actor_opt'],state['prior']))!=frozen:raise AssertionError('Alignment changed actor/optimizer/prior')
                save_npz(rd/'learner.npz',logs=logs)
                save_state(rd/'checkpoint.npz',state,dict(actor_hash=pool.actor_hash,tail_hash=pool.tail_hash,round=r,costs=dict(ledger)))
                write_json(rd/'fit_receipt.json',dict(new_parents=n,pooled_parents=pool.parents,pooled_rows=len(pool.arrays['x']),
                    critic_updates=updates,unused_update_credit=credit,before_critic=before,after_critic=K.critic_hash(state),
                    q_objective='replay_bellman_plus_branch_contrast',q_replay_transitions=len(replay['x']),
                    actor_hash=pool.actor_hash,tail_hash=pool.tail_hash,costs=dict(ledger)))
                save_state(out/'latest.npz',state,dict(phase='alignment',costs=dict(ledger)));r+=1
                if (out/'STOP').exists():raise InterruptedError('STOP at alignment boundary')
            if pool.parents==0:raise ValueError('Alignment cap cannot fund a parent')
            if ledger['alignment']>settings['alignment_steps']:raise AssertionError('Alignment cap exceeded')
            save_npz(out/'evaluator_pool.npz',**pool.arrays);save_npz(out/'occupancy_pool.npz',**pool.auxiliary)
            baseline=pool.baseline();write_json(out/'frozen_training_baseline.json',baseline)
            held=call('validation',collect,env,state,cfg,r,scenes(3,0,settings['validation_parents']),out/'critic_validation',workers,
                repeats=settings['validation_repeats'],challenge_fraction=0.,windows=settings['occupancy_windows'],tail_q=tail_q)
            diag=diagnostics(state,held,cfg,baseline)
            challenge=call('validation',collect,env,state,cfg,r+1,scenes(9,0,settings['challenge_validation_parents']),out/'challenge_validation',workers,
                repeats=settings['validation_repeats'],challenge_fraction=1.,windows=settings['occupancy_windows'],tail_q=tail_q)
            import jax.numpy as jnp
            xx=jnp.broadcast_to(jnp.asarray(challenge.arrays['x'])[:,None],challenge.arrays['actions'].shape[:-1]+(cfg.obs_dim,))
            _,means,_=K.a.risk_components(state['risk'],state['prior'],xx,jnp.asarray(challenge.arrays['actions']),cfg,state['risk_calibration'])
            diag['challenge_validation']=curve_diagnostics(challenge,np.asarray(means),baseline)
            reasons=[]
            if base['overall']['success']<settings['min_base_success']:reasons.append('base_success')
            if diag['q_pair_accuracy'] is None or diag['q_pair_accuracy']<settings['min_q_accuracy']:reasons.append('q_ranking')
            if diag['q_difference_relative_rmse'] is None or diag['q_difference_relative_rmse']>settings['max_q_difference_relative_rmse']:reasons.append('q_difference_scale')
            if diag['informative_risk_pairs']<settings['min_risk_pairs']:reasons.append('risk_pair_count')
            if diag['informative_risk_parents']<settings['min_risk_parents']:reasons.append('risk_parent_count')
            if diag['risk_pair_accuracy'] is None or diag['risk_pair_accuracy']<settings['min_risk_accuracy']:reasons.append('risk_action_ranking')
            if diag['brier_skill'] is None or diag['brier_skill']<=settings['min_brier_skill']:reasons.append('risk_brier_skill')
            provenance=dict(qualified=not reasons,reasons=reasons,seed=args.seed,diagnostics=diag,costs=cumulative_costs(),
                incremental_costs=dict(ledger),migration=initialization,base_metrics=base['overall'],
                scope='v3 readiness; Raw-only terminal/Q action pairs, thresholds unchanged; probe/challenge/time evidence does not override failure')
            write_json(out/'readiness.json',provenance)
            export_bundle(out/'aligned_base',state,cfg,env.cfg,env.obs_contract,held.arrays['x'][:8],provenance,replay)
        elif args.method=='ordinary_flow':ordinary(settings['method_steps'],'method',4)
        else:
            repeats=settings['alignment_repeats'];per_parent=env.cfg.max_steps*(1+cfg.branch_actions*repeats)
            r=0;offset=0;static=None;next_eval=settings['eval_interval'];credit=0.
            # Never fit an actor on a one-parent budget tail. Report unused steps.
            while settings['method_steps']-ledger['method']>=per_parent*cfg.parents:
                if (out/'STOP').exists():raise InterruptedError('STOP at improvement boundary')
                rd=out/'updates'/str(r);rd.mkdir(parents=True)
                actor_hash=K.c.digest(state['actor'])
                if pool is None or pool.actor_hash!=actor_hash:
                    tail_q=state['q'];pool=EvaluatorPool(actor_hash,K.c.digest(tail_q))
                batch=call('method',collect,env,state,cfg,r,scenes(4,offset,cfg.parents),rd/'collection',workers,repeats=repeats,
                    challenge_fraction=settings['challenge_fraction'],windows=settings['occupancy_windows'],tail_q=tail_q)
                offset+=cfg.parents;pool.add(batch)
                state,critic_logs,_=K.fit_evaluators(state,pool.batch(r),cfg,args.method,updates=cfg.critic_steps,replay=replay)
                target=static if static is not None else K.build_target(state,batch,cfg,args.method)
                if args.method=='frozen_target_cfm' and static is None:static=target
                save_npz(rd/'target.npz',**target.arrays)
                write_json(rd/'target.json',{k:getattr(target,k) for k in ('actor_hash','critic_hash','config_hash','array_hash','round_index','mode')})
                state,actor_logs,trace=K.fit_policy(state,target,cfg,args.method,r);p=target.arrays['p']
                write_json(rd/'receipt.json',dict(costs=dict(ledger),optimizer=trace,target_rebuilt=static is None or r==0,
                    target_hash=target.array_hash,pooled_parents=pool.parents,tail_hash=pool.tail_hash,
                    q_objective='replay_bellman_plus_branch_contrast',q_replay_transitions=len(replay['x']),
                    probability_tv=float((.5*np.abs(p-1/p.shape[-1]).sum(-1)).mean()),
                    mean_kl=float(target.arrays['empirical_kl'].mean()),temperature=float(target.arrays['temperature']),
                    predicted_utility_gain=float(target.arrays['predicted_utility_gain'].mean()),
                    effective_candidates=float(np.mean(1/np.sum(p*p,axis=-1))),
                    q_action_range=float(np.ptp(target.arrays['q'],axis=-1).mean()),
                    risk_action_range=float(np.ptp(target.arrays['risk_priority'],axis=-1).mean()),target_support_not_endpoint_assignment=True))
                save_npz(rd/'learner.npz',critic=critic_logs,actor=actor_logs)
                save_state(out/'latest.npz',state,dict(phase='improve',costs=dict(ledger)));r+=1
                if ledger['method']>=next_eval:
                    evaluate_at('monitor_'+str(ledger['method']));next_eval=(ledger['method']//settings['eval_interval']+1)*settings['eval_interval']
            if ledger['method']>settings['method_steps']:raise AssertionError('Branch cap exceeded')
        final=evaluate_at('final_evaluation',final=True);save_state(out/'final.npz',state,dict(costs=dict(ledger)))
        if replay is not None:save_npz(out/'replay.npz',**replay)
        inherited=initialization['provenance'].get('costs',{}) if initialization else {}
        write_json(out/'result.json',dict(status='FINISHED_NOT_METHOD_CERTIFIED',phase=args.phase,method=args.method,seed=args.seed,
            costs=ledger,train_env_steps=sum(ledger[k] for k in ('ordinary','alignment','method')),shared_base_costs=inherited,
            total_train_including_base=sum(cumulative_costs()[k] for k in ('ordinary','alignment','method')),
            ordinary_unused_update_credit=gradient_credit,environment_attempted=env.attempts,
            unused_alignment_steps=settings['alignment_steps']-ledger['alignment'] if args.phase in ('base','realign') else None,
            unused_method_steps=settings['method_steps']-ledger['method'] if args.phase=='improve' else None,
            initial=initial['overall'],final=final['overall'],comparison='actual steps; independent validation billed separately'))
        return 0
    except BaseException:
        if state is not None:save_state(out/'partial.npz',state,dict(costs=dict(ledger)))
        if replay is not None:save_npz(out/'partial_replay.npz',**replay)
        if pool is not None and pool.arrays is not None:
            save_npz(out/'partial_evaluator_pool.npz',**pool.arrays)
            if pool.auxiliary is not None:save_npz(out/'partial_occupancy_pool.npz',**pool.auxiliary)
        write_json(out/'failure.json',dict(error=traceback.format_exc(),costs=ledger,environment_attempted=env.attempts))
        raise
    finally:env.close()


def _interrupt(signum,frame):raise KeyboardInterrupt('Termination requested')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--phase',choices=('base','realign','improve','compare'),required=True)
    parser.add_argument('--matrix',action='store_true');parser.add_argument('--resource-profile',default=str(ROOT/'configs/local_fast_resources.json'))
    parser.add_argument('--seed',type=int);parser.add_argument('--method',choices=('base',)+METHODS,default='base')
    parser.add_argument('--base-source');parser.add_argument('--cpu-affinity');parser.add_argument('--allow-unqualified',action='store_true')
    args=parser.parse_args();plan=read_plan(args.config);signal.signal(signal.SIGTERM,_interrupt)
    if not Path(args.out).resolve().is_relative_to((ROOT/'runs').resolve()):raise ValueError('Output must be under ToyDrive/runs')
    if args.phase!='base' and not args.base_source:raise ValueError('Explicit base bundle/matrix source required')
    if args.matrix:
        if args.phase not in ('base','realign','compare'):raise ValueError('Invalid matrix phase')
        return matrix(args,plan)
    if args.phase=='compare' or args.seed is None:raise ValueError('Worker needs explicit phase and seed')
    if (args.phase in ('base','realign'))!=(args.method=='base'):raise ValueError('Phase/method mismatch')
    return worker(args,plan)


if __name__=='__main__':raise SystemExit(main())
