"""One immutable evidence job; module failures remain visible and isolated."""
from __future__ import annotations
import json
from pathlib import Path
import traceback
from .common import Evidence, configure, install_guard, read, sha, write, stage

STAGES=('inventory','contracts','history','critics','targets','projection','integration')


def run(root,job,out,plan,platform,requested,resume=False):
    install_guard(); root=Path(root); job=Path(job); out=Path(out)
    out.mkdir(parents=True,exist_ok=True); ev=Evidence(); results={}
    runtime=configure(platform)
    from .evidence import load_boundary,scan_training,sample_rows,logged_evaluations,historical_summary
    from . import experiments as E
    from toydrive import kernels as K
    state,cfg,contract=load_boundary(job/'final_checkpoint',ev)
    before=K.c.digest(state)
    context=dict(job=str(job.resolve()),checkpoint_actor_hash=K.c.digest(state['actor']),
                 plan=plan,runtime=runtime,protocol='offline_lab_v1',environment_steps=0,
                 source_contract_sha256=sha(job/'final_checkpoint/contract.json'))
    write(out/'worker_registration.json',context)
    previous=read(out/'completed.json') if resume and (out/'completed.json').exists() else {}
    if resume and (out/'input_manifest.json').exists():
        for name,entry in read(out/'input_manifest.json')['files'].items():
            if sha(name)!=entry['sha256']: raise ValueError('Cannot reuse results after input changed: '+name)
            ev.touch(name)
    def execute(name,fn):
        if name in previous and previous[name]['status']=='MEASURED':
            results[name]=previous[name]; return results[name]
        index=1
        while (out/f'{name}_{index:02d}').exists(): index+=1
        result=stage(out,f'{name}_{index:02d}',fn)
        results[name]=result; write(out/'completed.json',{**previous,**results})
        ev.finish(out/'input_manifest.json')
        return result
    need_data=bool(set(requested)&{'inventory','critics','targets','projection','integration'})
    inventory=None
    if need_data:
        r=execute('inventory',lambda p:scan_training(job,cfg,ev,p,plan['experiments']))
        if r['status']=='MEASURED': inventory=r['result']
    if 'contracts' in requested: execute('contracts',lambda p:E.algebra(cfg,p))
    if 'history' in requested: execute('history',lambda p:historical_summary(job,cfg,ev,p))
    data=None; records=None
    if inventory is not None and set(requested)&{'critics','targets','projection','integration'}:
        rows=inventory['rows']; settings=plan['experiments']
        try:
            data={s:sample_rows(rows,s,settings['max_train_transitions'] if s=='train' else settings['max_holdout_transitions'],
                       cfg.seed+100+i,ev,cfg.obs_dim) for i,s in enumerate(('train','validation','test'))}
            write(out/'sampled_splits.json',{s:dict(transitions=len(d['x']),
                episode_ids=sorted(set(map(str,d['episode_id']))),data_role='train_archive_'+s)
                for s,d in data.items()})
        except Exception:
            write(out/'dataset_error.json',dict(error=traceback.format_exc()))
    for name in ('critics','targets','projection','integration'):
        if name not in requested: continue
        if data is None:
            results[name]=dict(status='BLOCKED_BY_DATA_CONTRACT',environment_steps=0); continue
        if name=='critics':
            def critics(p):
                records=logged_evaluations(job,K.c.digest(state['actor']),cfg.horizon,cfg.gamma,ev)
                return E.critic_experiments(state,cfg,data['train'],data['validation'],data['test'],
                      records,inventory['rows'],ev,p,plan['experiments'],root)
            execute(name,critics)
        elif name=='targets':
            execute(name,lambda p:E.target_experiments(state,cfg,data['train'],data['validation'],ev,inventory['rows'],p,plan['experiments']))
        elif name=='projection':
            execute(name,lambda p:E.projection_experiments(state,cfg,data['train'],data['validation'],p,plan['experiments']))
        else:
            execute(name,lambda p:E.integration(state,cfg,data['train'],p,plan['experiments']))
    if K.c.digest(state)!=before: raise AssertionError('Archived input state was mutated')
    ev.finish(out/'input_manifest.json')
    failed=[k for k,v in results.items() if v['status']!='MEASURED']
    result=dict(status='OFFLINE_COMPLETE' if not failed else 'OFFLINE_WITH_ERRORS',stages=results,
        failed_stages=failed,environment_steps=0,online_training_steps=0,
        offline_parameter_updates_enabled=True,archived_state_unchanged=True,
        new_policy_driving_return='NOT_IDENTIFIABLE_FROM_UNEXECUTED_ACTIONS',
        automatic_model_promotion=False,deletion_authorized=False)
    write(out/'result.json',result)
    return 1 if failed else 0
