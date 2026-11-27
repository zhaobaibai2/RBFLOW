"""Explicit train archive indexing and policy-matched historical holdouts."""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .common import read, write


def scene_split(family, scene_seed, salt):
    # Same scene across methods/actors/repeats always belongs to the same split.
    h=hashlib.sha256(f'{salt}:{family}:{int(scene_seed)}'.encode()).digest()
    v=int.from_bytes(h[:8],'little')/2**64
    return 'train' if v<.70 else 'validation' if v<.85 else 'test'


def load_boundary(path, ev):
    """Streaming seal check plus exact production contract allowlist; no resume."""
    from toydrive import kernels as K, handoff as H
    from toydrive.config import Algorithm, Environment
    from toydrive.replay_checkpoint import audited_replay_sources, CHECKPOINT_SCHEMA
    from toydrive.replay_kernels import validate_replay_state
    from toydrive.transitions import REPLAY_PROTOCOL, TARGET_PROTOCOL
    from toydrive.storage import load_state
    path=Path(path); ev.seal(path); old=ev.json(path/'contract.json')
    cfg=Algorithm(**old['algorithm']); env=Environment(**old['environment'])
    expected=json.loads(json.dumps(H.contract(cfg,env,old['observation'])))
    if any(old.get(k)!=v for k,v in expected.items() if k!='sources'):
        raise ValueError('Offline checkpoint numerical/environment contract mismatch')
    if old.get('sources') not in (expected['sources'],audited_replay_sources(expected['sources'])):
        raise ValueError('Unknown checkpoint sources; no bypass flag is provided')
    state,meta=load_state(ev.touch(path/'state.npz'))
    if (meta.get('schema')!=CHECKPOINT_SCHEMA or meta.get('target_protocol')!=TARGET_PROTOCOL
        or meta.get('replay_protocol')!=REPLAY_PROTOCOL or meta.get('boundary')!='after_complete_E_M_block'):
        raise ValueError('Wrong checkpoint semantics')
    validate_replay_state(state,cfg)
    return state,cfg,old


def scan_training(job, cfg, ev, out, settings):
    from toydrive.transitions import validate_transitions
    job=Path(job); rows=[]; errors=[]; ids=set(); seen_pairs=set(); totals=dict(transitions=0,events=0)
    # Explicit TRAIN collection directories only, never rglob every trajectory.
    files=sorted(job.glob('updates/*/collection/episode_*/trajectory.npz'))
    if not files: raise ValueError('No original train episode archives (final FIFO alone is insufficient)')
    evaluation_scenes=set()
    for result_path in [job/'final_evaluation/results.json',job/'initial_evaluation/results.json',
                        *sorted(job.glob('monitor_*/results.json'))]:
        if result_path.exists():
            for r in ev.json(result_path)['rows']:
                evaluation_scenes.add((r['family'],int(r['scene_seed'])))
    for f in files:
        try:
            meta=ev.json(f.parent/'metadata.json'); d=ev.arrays(f)
            n=validate_transitions(d,cfg.obs_dim)
            if meta.get('data_role')!='train' or not meta.get('source_phase','').startswith('train_'):
                raise ValueError('TRAIN provenance missing')
            scene=meta['scene']; key=(scene['family'],int(scene['seed']))
            if key in evaluation_scenes: raise ValueError('TRAIN/evaluation scene overlap')
            episode=str(d['episode_id'][0]); actor=str(d['behavior_version'][0])
            if episode in ids: raise ValueError('Duplicate trajectory ingestion')
            if not np.all(d['episode_id']==episode) or not np.all(d['behavior_version']==actor):
                raise ValueError('Mixed trajectory/policy identities')
            if actor!=meta['actor_hash'] or episode!=meta['episode_id']:
                raise ValueError('Metadata/replay identity mismatch')
            if not np.array_equal(d['step_index'],np.arange(n)):
                raise ValueError('Original episode has missing/reordered steps')
            if np.any(d['terminated'][:-1]) or np.any(d['truncated'][:-1]):
                raise ValueError('Cross-episode transition boundary')
            if not np.allclose(d['next_x'][:-1],d['x'][1:],atol=1e-6,rtol=0):
                raise ValueError('next_x does not equal next recorded x')
            if not bool(d['terminated'][-1] or d['truncated'][-1]):
                raise ValueError('Unclosed collection episode')
            trace_path=ev.touch(f.parent/'transitions.jsonl.gz')
            with gzip.open(trace_path,'rt',encoding='utf-8') as stream:
                trace=[json.loads(line)['info'] for line in stream if line.strip()]
            if len(trace)!=n: raise ValueError('Missing step evidence')
            for field,info_key in [('event','unsafe'),('collision','collision'),('out_of_road','out_of_road')]:
                if not np.array_equal(d[field],[r[info_key] for r in trace]):
                    raise ValueError('Step event mismatch: '+field)
            if any(r.get('event_protocol')!='collision_union_offroad_v1' for r in trace):
                raise ValueError('Changed event protocol')
            if not np.allclose(d['action'],[r['executed_action'] for r in trace],atol=1e-6,rtol=0):
                raise ValueError('Executed action mismatch')
            ids.add(episode); seen_pairs.add(key); totals['transitions']+=n; totals['events']+=int(d['event'].sum())
            rows.append(dict(path=str(f.resolve()),rows=n,episode_id=episode,actor_hash=actor,
                behavior=meta['behavior'],family=key[0],scene_seed=key[1],
                split=scene_split(*key,settings['split_salt']),events=int(d['event'].sum()),
                truncated=bool(d['truncated'][-1]),terminated=bool(d['terminated'][-1])))
        except Exception as exc:
            errors.append(dict(path=str(f),error=str(exc)))
    result=ev.json(job/'result.json')
    if not errors and totals['transitions']!=result['method_steps']:
        errors.append(dict(error='Archived transition total differs from method_steps',
                           archived=totals['transitions'],expected=result['method_steps']))
    summary=dict(totals=totals,episodes=len(rows),scenes=len(seen_pairs),errors=errors,
        partitions={s:dict(episodes=sum(r['split']==s for r in rows),
                          transitions=sum(r['rows'] for r in rows if r['split']==s))
                    for s in ('train','validation','test')},
        split_note='scene-grouped post-hoc split; inherited networks already saw historical TRAIN',
        rows=rows,final_fifo_is_not_entire_history=True)
    write(out/'inventory.json',summary)
    if errors: raise ValueError(f'{len(errors)} data contract errors; inspect inventory.json')
    return summary


def sample_rows(rows, split, limit, seed, ev, obs_dim):
    from toydrive.transitions import FIELDS, validate_transitions
    selected=[r for r in rows if r['split']==split]
    total=sum(r['rows'] for r in selected)
    if total==0: raise ValueError('No data in '+split+' scene partition')
    positions=np.sort(np.random.default_rng(seed).choice(total,min(limit,total),replace=False))
    blocks=[]; offset=0
    for r in selected:
        loc=positions[(positions>=offset)&(positions<offset+r['rows'])]-offset
        offset+=r['rows']
        if not len(loc): continue
        d=ev.arrays(r['path']); block={k:d[k][loc] for k in FIELDS}
        block['family']=np.full(len(loc),('clear','static','dynamic','mixed').index(r['family']),np.int32)
        block['scene_seed']=np.full(len(loc),r['scene_seed'],np.int64)
        blocks.append(block)
    data={k:np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
    validate_transitions(data,obs_dim)
    return data


def logged_evaluations(job, actor_hash, horizon, gamma, ev):
    """Only existing final evaluation, policy match mandatory for multi-step truth."""
    from .metrics import followup_labels, returns_mc
    root=Path(job)/'final_evaluation'; ev.seal(root)
    records=[]
    for p in sorted(root.glob('episode_*/metadata.json')):
        meta=ev.json(p)
        if meta['actor_hash']!=actor_hash: raise ValueError('Follow-up labels belong to another policy')
        d=ev.arrays(p.parent/'trajectory.npz',('observations','actions','rewards','events'))
        n=len(d['actions'])
        if d['observations'].shape[0]!=n or len(d['events'])!=n: raise ValueError('Evaluation trajectory mismatch')
        term=bool(meta['terminated']); safe=term and not bool(np.any(d['events']))
        if safe and not meta['metrics']['success']: raise ValueError('Unsafe/unclassified evaluation terminal')
        y,k=followup_labels(d['events'],term,safe,horizon)
        q,qknown=returns_mc(d['rewards'],gamma,term)
        records.append(dict(x=d['observations'],action=d['actions'],y=y,known=k,
            q=q,qknown=qknown,scene=meta['scene'],actor_hash=actor_hash,
            source=str(p.parent),never_fit=True))
    if not records: raise ValueError('No policy-matched final trajectories')
    return records


def historical_summary(job, cfg, ev, out):
    from .metrics import target_summary, group_interval
    job=Path(job); records=[]; targets=[]
    paths=sorted(job.glob('updates/*/receipt.json'))
    paths+=sorted(job.glob('updates/*/actor_blocks/*/receipt.json'))
    for p in paths:
        r=ev.json(p)
        opt=r.get('optimizer',r.get('trace',{})); costs=opt.get('costs',{})
        if opt:
            partial=bool(costs.get('partial_parameter_acceptances',0))
            accepted=bool(costs.get('accepted_steps',0))
            category='partial' if partial else 'full' if accepted else 'rejected_or_noop'
            records.append(dict(path=str(p),category=category,rule=opt.get('rule'),
                fraction=opt.get('fraction'),steps=r.get('method_steps'),
                proposed=costs.get('proposed_steps'),accepted=costs.get('accepted_steps')))
    for p in sorted(job.glob('updates/*/target.npz'))+sorted(job.glob('updates/*/actor_blocks/*/target.npz')):
        d=ev.arrays(p)
        if {'p','target','q','risk_priority','temperature'}<=set(d):
            targets.append(dict(path=str(p),metrics=target_summary(d,cfg.risk_price)))
    curve=ev.json(job/'learning_curve.json') if (job/'learning_curve.json').exists() else []
    comparison=None
    monitors=sorted(job.glob('monitor_*/results.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
    if monitors and (job/'initial_evaluation/results.json').exists():
        a=ev.json(job/'initial_evaluation/results.json'); b=ev.json(monitors[-1])
        def index(result):
            rows={(r['family'],int(r['scene_seed'])):r for r in result['rows']}
            if len(rows)!=len(result['rows']): raise ValueError('Duplicate evaluation scenes')
            return rows
        ia,ib=index(a),index(b)
        if ia.keys()!=ib.keys(): raise ValueError('Initial/last monitor scene sets differ')
        comparison={k:group_interval([float(ib[s][k])-float(ia[s][k]) for s in sorted(ia)])
                    for k in ('safe_success','collision','offroad','return')}
    write(out/'history.json',dict(actor_blocks=records,targets=targets,curve=curve,
        initial_to_last_monitor=comparison,old_acceptance_labels_inferred=True,
        endpoint_test_not_paired_with_monitor=True))
    return dict(actor_blocks=len(records),target_banks=len(targets),learning_curve_rows=len(curve),
                initial_to_last_monitor=comparison)
