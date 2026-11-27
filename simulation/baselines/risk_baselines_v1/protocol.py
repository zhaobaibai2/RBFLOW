"""Explicit preparation; no model construction, simulation, or hidden downloads."""
from dataclasses import asdict
from pathlib import Path
import math
from .config import AgentConfig,ONLINE,OFFLINE
from .io import ROOT,BASE_COMMIT,resolve,digest,sources
from toydrive.storage import read,write_json,sha,seal,verify


def collection_schedule(plan):
    """Exact interaction boundaries; split only the last quota at each mark."""
    if not plan.get('train_steps'):
        return [6*plan['steps_per_worker']]*plan['rounds']
    result=[];cursor=0
    for mark in plan['train_milestones']:
        while cursor<mark:
            quota=min(6*plan['steps_per_worker'],mark-cursor)
            result.append(quota);cursor+=quota
    return result


def check_plan(plan):
    if plan.get('schema')!='task-risk-baselines-plan-v1':raise ValueError('Wrong plan schema')
    methods=plan['methods'];seeds=plan['seeds']
    if not methods or len(set(methods))!=len(methods):raise ValueError('Unique explicit methods required')
    if len(seeds)!=3 or len(set(seeds))!=3 or any(type(s) is not int or s<0 for s in seeds):
        raise ValueError('Three independent, paired training seeds are required')
    allowed=ONLINE if plan['mode']=='online' else OFFLINE if plan['mode']=='offline' else ()
    if not allowed or any(m not in allowed for m in methods):raise ValueError('Do not mix offline and online training tracks')
    env=plan['environment']
    if env['max_steps']!=1000 or env['observation_time_scale_steps']!=400:
        raise ValueError('This port preserves Task V1 cap 1000 and input time scale 400')
    if plan['dev_per_family']<1 or plan['batch_size']<2 or plan['bc_updates']<0:
        raise ValueError('Invalid data or initialization budget')
    if plan['initialization'] not in ('scratch','shared_train_bc'):raise ValueError('Unknown initialization track')
    if plan['mode']=='online':
        if plan['rounds']<1 or plan['steps_per_worker']<1000:
            raise ValueError('Whole Task V1 episodes must be observable in collection')
        if plan['updates_per_round'] != 6*plan['steps_per_worker']//4:
            raise ValueError('One gradient-update block per four new transitions required')
        if plan['replay_capacity']<6*plan['steps_per_worker']:
            raise ValueError('Replay cannot retain one collection round')
        if plan.get('train_steps'):
            marks=plan['train_milestones']
            if sorted(set(marks))!=marks or marks[-1]!=plan['train_steps'] or min(marks)<6:
                raise ValueError('Explicit positive exact TRAIN milestones required')
            if plan['rounds']!=len(collection_schedule(plan)):
                raise ValueError('Round count differs from exact collection schedule')
            if not set(plan['dev_train_steps'])<=set(marks):
                raise ValueError('DEV marks must be registered checkpoint boundaries')
        elif not plan['milestones'] or plan['milestones'][-1]!=plan['rounds']:
            raise ValueError('Final scheduled checkpoint must be evaluated')
        if sorted(set(plan['milestones']))!=plan['milestones'] or min(plan['milestones'])<1:
            raise ValueError('Unique ordered positive milestones required')
    else:
        if not plan.get('dataset') or plan['offline_updates']<1:
            raise ValueError('FISOR requires a frozen TRAIN dataset and explicit gradient budget')
        if sorted(set(plan['offline_milestones']))!=plan['offline_milestones'] or plan['offline_milestones'][-1]!=plan['offline_updates']:
            raise ValueError('Invalid offline evaluation milestones')
    if (plan['initialization']=='shared_train_bc' or plan['mode']=='offline') and not plan.get('dataset'):
        raise ValueError('A TRAIN-only dataset is required; there is no model/data auto-download')
    if plan['initialization']=='scratch' and plan['bc_updates']:
        raise ValueError('Nonzero BC initialization requires a labelled shared_train_bc track')
    for method in methods:
        values={**plan['agent'],**plan.get('method_overrides',{}).get(method,{}),'method':method}
        cfg=AgentConfig(**values)
        if cfg.obs_dim!=312:raise ValueError('Task V1 vector input must remain 312 dimensional')
        if any(not math.isfinite(v) for v in asdict(cfg).values() if isinstance(v,float)):
            raise ValueError('Nonfinite configuration')
    return plan


def prepare(config,out):
    from task_scenarios_v1.manifest import load_manifest,rows_for_role
    config=resolve(config);plan=check_plan(read(config))
    manifest=load_manifest(resolve(plan['manifest']))
    if any(len(rows_for_role(manifest,r))!=n for r,n in (('TRAIN',1000),('DEV',100),('TEST_ID',200),('TEST_OOD',40))):
        raise ValueError('Default suite counts changed; register another protocol explicitly')
    data=None
    if plan.get('dataset'):
        from .data import load_dataset
        _,data=load_dataset(resolve(plan['dataset']),manifest['manifest_sha256'])
        obs=data['observation_contract']
        if obs.get('time_normalization_steps')!=400:
            raise ValueError('Dataset observation-time scale differs from the registered 400')
    rounds=plan['rounds'] if plan['mode']=='online' else 0
    newsteps=sum(collection_schedule(plan)) if plan['mode']=='online' else 0
    monitors=plan.get('dev_train_steps',plan['milestones']) if plan['mode']=='online' else plan['offline_milestones']
    monitorcap=len(monitors)*5*plan['dev_per_family']*1000
    jobcap=newsteps+monitorcap+plan.get('retry_control_slack',0)
    out=resolve(out)
    if not out.is_relative_to(ROOT/'plans'):raise ValueError('Registrations belong under ToyDrive/plans')
    out.mkdir(parents=True,exist_ok=False)
    enriched=dict(plan,manifest_sha256=manifest['manifest_sha256'])
    profiles=read(ROOT/'configs/local_fast_resources.json')
    payload=dict(schema='risk-baselines-registration-v1',base_commit=BASE_COMMIT,plan=enriched,
        config_sha256=sha(config),sources=sources(),resource_profile=profiles,
        resource_profile_sha256=sha(ROOT/'configs/local_fast_resources.json'),
        dataset=data,dataset_seal_sha256=None if not data else sha(resolve(plan['dataset'])/'seal.json'),
        per_job=dict(training_control_steps=newsteps,dev_control_upper_bound=monitorcap,control_attempt_cap=jobcap),
        campaign_control_cap=jobcap*len(plan['methods'])*len(plan['seeds']),
        compared_to_pretrained_D='not initialization matched unless separately registered',
        test_status='existing TEST_ID benchmark; not a new blind test',
        tests_run=False,training_executed=False)
    payload['registration_hash']=digest(payload)
    write_json(out/'registration.json',payload);seal(out)
    print('PREPARED; no environment or model initialized:',out)
    return payload


def load_registration(path):
    path=resolve(path);verify(path);reg=read(path/'registration.json')
    if reg['registration_hash']!=digest({k:v for k,v in reg.items() if k!='registration_hash'}):
        raise ValueError('Registration hash changed')
    check_plan(reg['plan'])
    if reg['sources']!=sources():raise ValueError('Code changed after preparation; do not silently resume')
    from task_scenarios_v1.manifest import load_manifest
    manifest=load_manifest(resolve(reg['plan']['manifest']))
    if manifest['manifest_sha256']!=reg['plan']['manifest_sha256']:raise ValueError('Scene manifest changed')
    if reg['dataset_seal_sha256'] is not None:
        data=resolve(reg['plan']['dataset']);verify(data)
        if sha(data/'seal.json')!=reg['dataset_seal_sha256']:raise ValueError('Fixed data changed')
    if sha(ROOT/'configs/local_fast_resources.json')!=reg['resource_profile_sha256']:
        raise ValueError('Resource profile changed after registration')
    return reg,manifest


def agent_config(plan,method):
    if method not in plan['methods']:raise ValueError('Unregistered method')
    return AgentConfig(**{**plan['agent'],**plan.get('method_overrides',{}).get(method,{}),'method':method})
