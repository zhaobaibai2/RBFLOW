"""Same frozen TRAIN states/candidates for Full, mean-Risk and Q-only targets."""
import argparse
import csv
import os
from pathlib import Path
import sys
import traceback
import numpy as np


def load_anchor(path, seal_hash, cfg, env_cfg, observation):
    from .storage import read, sha, verify, load_state
    from .handoff import contract
    from .replay_checkpoint import CHECKPOINT_SCHEMA, _restore_actor_store
    from .replay_kernels import validate_replay_state
    from .transitions import validate_transitions, REPLAY_PROTOCOL, TARGET_PROTOCOL
    import json
    if sha(path/'seal.json') != seal_hash:raise ValueError('Frozen anchor seal changed')
    verify(path)
    expected=json.loads(json.dumps(contract(cfg,env_cfg,observation)))
    old=read(path/'contract.json')
    for key in set(expected)-{'sources'}:
        if old.get(key)!=expected[key]:raise ValueError('Frozen TRAIN anchor contract changed: '+key)
    state,metadata=load_state(path/'state.npz')
    if (metadata.get('schema')!=CHECKPOINT_SCHEMA or metadata.get('replay_protocol')!=REPLAY_PROTOCOL
            or metadata.get('target_protocol')!=TARGET_PROTOCOL
            or metadata.get('boundary')!='after_complete_E_M_block'):
        raise ValueError('Require a complete replay checkpoint')
    state=_restore_actor_store(path,state,metadata);validate_replay_state(state,cfg)
    with np.load(path/'replay.npz',allow_pickle=False) as data:
        replay={key:data[key] for key in data.files}
    validate_transitions(replay,cfg.obs_dim)
    return state,replay


def compare_anchor(state, replay, cfg, anchor, round_index, count):
    from . import kernels as K
    from .replay_kernels import build_target_from_states
    from .transitions import FAMILIES
    from .storage import save_npz
    if 'family' not in replay:raise ValueError('Explicit TRAIN family identity required')
    candidates=np.flatnonzero(np.asarray(replay['family'])==FAMILIES.index('mixed'))
    if len(candidates)<count:raise ValueError('Too few mixed TRAIN rows; no fallback or outcome selection')
    indices=candidates[np.linspace(0,len(candidates)-1,count,dtype=int)]
    x=np.asarray(replay['x'])[indices]
    before=K.c.digest(state)
    banks={group:build_target_from_states(state,x,cfg,method,round_index)
        for group,method in (('B','full_cfm'),('D','mean_risk_cfm'),('C','no_risk_cfm'))}
    full,mean,qonly=(banks[g].arrays for g in ('B','D','C'))
    for name in ('x','noise','target','old_actions','q','u','mean','std'):
        if not np.array_equal(full[name],mean[name]) or not np.array_equal(full[name],qonly[name]):
            raise ValueError('Same-state probe changed common candidates/evaluators: '+name)
    if not np.array_equal(full['risk_priority'],mean['risk_priority_full']):raise ValueError('Full-U logging changed')
    if K.c.digest(state)!=before:raise ValueError('Read-only probe changed state')
    rows=[];actions=full['target'];uniform=np.full(actions.shape[:2],1/cfg.particles)
    for i,index in enumerate(indices):
        row=dict(training_seed=cfg.seed,anchor=anchor,train_replay_index=int(index),
            scene_seed=int(replay['scene_seed'][index]),
            full_minus_mean_priority_candidate_mean=float(mean['risk_priority_disagreement'][i].mean()))
        for group,p in [('uniform',uniform)]+[(g,banks[g].arrays['p']) for g in ('B','D','C')]:
            weight=p[i]
            for name,value in (('steering',actions[i,:,0]),('longitudinal',actions[i,:,1]),
                    ('negative_longitudinal_mass',actions[i,:,1]<0),('Q',full['q'][i]),
                    ('full_risk_priority',full['risk_priority'][i]),('mean_risk_priority',mean['risk_priority'][i]),
                    ('disagreement_priority',mean['risk_priority_disagreement'][i])):
                row[group+'_'+name]=float(np.sum(weight*value))
            row[group+'_ESS']=float(1/np.sum(weight**2))
        for comparison,other in (('D_minus_B','B'),('D_minus_C','C')):
            for name in ('longitudinal','steering','negative_longitudinal_mass','Q','full_risk_priority','mean_risk_priority'):
                row[comparison+'_'+name]=row['D_'+name]-row[other+'_'+name]
        rows.append(row)
    return rows,dict(x=x,train_indices=indices,noise=full['noise'],actions=actions,q=full['q'],
        full_priority=full['risk_priority'],mean_priority=mean['risk_priority'],
        **{g+'_p':banks[g].arrays['p'] for g in ('B','D','C')}),dict(
        actor_hash=K.c.digest(state['actor']),critic_hash=K.critic_hash(state),state_hash=before,
        replay_hash=K.c.digest(replay),round_index=round_index,parents=len(x),data_role='TRAIN',
        same_states_candidates_and_evaluators=True,parameters_changed=False,
        means={key:float(np.mean([row[key] for row in rows])) for key in rows[0]
               if key not in ('training_seed','anchor','train_replay_index','scene_seed')})


def run(args):
    # This preflight forbids importing/constructing MetaDrive, checks original
    # full-state fork, and saves/restores all optimizers, RNG, replay and credits.
    from .continuation_preflight import run as preflight
    preflight(args)
    from dataclasses import replace
    from .config import Algorithm, Environment
    from .step_train import read_plan
    from .online_continuation import registration, ROOT
    from .storage import read, write_json, save_npz, sha
    plan=read_plan(args.config);r=registration(plan)
    cfg=replace(Algorithm(**plan['algorithm']),seed=args.seed)
    env_cfg=Environment(**plan['environment'])
    observation=read(args.fork_checkpoint/'contract.json')['observation']
    originals=r['origins'][str(args.seed)]
    descriptors=dict(original=dict(checkpoint=originals['checkpoint'],
        checkpoint_seal_sha256=originals['checkpoint_seal_sha256']),**r['probe_anchors'][str(args.seed)])
    directory=args.out.parent/f'{args.seed}_targets';directory.mkdir()
    rows,summaries=[],{}
    for anchor,spec in descriptors.items():
        path=ROOT/spec['checkpoint']
        state,replay=load_anchor(path,spec['checkpoint_seal_sha256'],cfg,env_cfg,observation)
        progress=read(path/'progress.json')
        round_index=int(progress.get('inherited_actor_blocks',0)+progress['actor_blocks'])
        current,arrays,receipt=compare_anchor(state,replay,cfg,anchor,round_index,r['probe_parents_per_anchor'])
        save_npz(directory/(anchor+'_same_state_targets.npz'),**arrays)
        receipt.update(source_checkpoint=spec['checkpoint'],checkpoint_seal_sha256=spec['checkpoint_seal_sha256'],
            source_replay_sha256=sha(path/'replay.npz'))
        rows.extend(current);summaries[anchor]=receipt
    with (directory/'same_state_weights.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(directory/'result.json',dict(status='COMPLETE_READ_ONLY_TRAIN_PROBE',environment_steps=0,optimizer_updates=0,
        anchors=summaries,selection=r['probe_state_selection'],kappa=cfg.kappa,
        limitation='Target-weight readout differences on frozen TRAIN anchors; not driving outcomes or policy truth'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','fork-checkpoint','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--method',required=True)
    parser.add_argument('--cpu-affinity',required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError('No automatic probe retry')
    try:run(args)
    except BaseException:
        from .storage import write_json
        write_json(args.out,dict(status='FAILED',environment_steps=0,error=traceback.format_exc()));raise
