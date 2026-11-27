"""TRAIN-only data export and episode-aware sequence sampling.

No relabelling of DEV/TEST, outcome selection, synthetic transitions, or
cross-episode n-step returns. FISOR consumes fixed data, never an online replay
silently updated during its offline training.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from toydrive.storage import read,write_json,save_npz,sha,seal,verify
from toydrive.transitions import validate_transitions,append_transition_replay


def sample(data,rng,size,length):
    n=len(data['x'])
    if n<1:raise ValueError('Empty replay')
    first=rng.integers(0,n,size=size)
    raw=first[:,None]+np.arange(length)[None,:];idx=np.minimum(raw,n-1)
    valid=(raw<n)&(data['episode_id'][idx]==data['episode_id'][first,None])
    valid&=data['step_index'][idx]==data['step_index'][first,None]+np.arange(length)[None,:]
    # Once a sequence ends, padding cannot become valid again.
    valid=np.cumprod(valid.astype(np.int32),axis=1).astype(bool)
    result={name:np.asarray(data[col][idx],np.float32) for name,col in
            (('x','x'),('next_x','next_x'),('action','action'),('reward','reward'),
             ('cost','event'),('boot','bootstrap_allowed'),('terminal','terminated'))}
    result['valid']=valid.astype(np.float32)
    for k in ('boot','terminal'):result[k]*=result['valid']
    return result


def load_dataset(path,manifest_sha=None):
    path=Path(path);verify(path);meta=read(path/'dataset.json')
    if meta.get('schema')!='task-risk-baseline-dataset-v1' or meta.get('role')!='TRAIN':
        raise ValueError('Only an explicit TRAIN dataset is allowed')
    if manifest_sha is not None and meta['manifest_sha256']!=manifest_sha:
        raise ValueError('Dataset belongs to a different task manifest')
    with np.load(path/'transitions.npz',allow_pickle=False) as f:data={k:f[k].copy() for k in f.files}
    validate_transitions(data)
    if len(data['x'])!=meta['transitions']:raise ValueError('Dataset size changed')
    return data,meta


def export_dataset(roots,manifest_path,out,maximum_rows):
    from task_scenarios_v1.manifest import load_manifest,rows_for_role
    manifest=load_manifest(manifest_path)
    allowed={r['scenario_id']:r['physical_sha256'] for r in rows_for_role(manifest,'TRAIN')}
    files=sorted({p.resolve() for root in roots for p in Path(root).rglob('trajectory.npz')})
    if not files or maximum_rows<1:raise ValueError('Nonempty explicitly selected TRAIN roots required')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    data=None;parts=[];retained=0;provenance=[];seen=set();observed=0;contract=None
    try:
        for path in files:
            meta_path=path.parent/'metadata.json';meta=read(meta_path)
            scene=meta.get('scenario',meta.get('scene',{}))
            if scene.get('role')!='TRAIN' or allowed.get(scene.get('scenario_id'))!=scene.get('physical_sha256'):
                raise ValueError('Non-TRAIN or wrong-task episode in selected roots: '+str(path))
            with np.load(path,allow_pickle=False) as f:part={k:f[k].copy() for k in f.files}
            validate_transitions(part)
            pairs=set(zip(map(str,part['episode_id']),map(int,part['step_index'])))
            if seen.intersection(pairs):raise ValueError('Duplicate source transition; no double counting')
            seen.update(pairs);observed+=len(part['x'])
            obs=meta.get('observation_contract',meta.get('observation'))
            if obs is None:raise ValueError('Source observation contract missing')
            if contract is None:contract=obs
            if obs!=contract:raise ValueError('Mixed observation/normalization contracts')
            # Deterministic chronological file prefix, independent of outcomes.
            remaining=maximum_rows-retained
            if remaining>0:
                keep={k:v[:remaining] for k,v in part.items()}
                parts.append(keep);retained+=len(keep['x'])
            provenance.append(dict(path=str(path),sha256=sha(path),metadata_sha256=sha(meta_path),
                transitions=len(part['x']),scenario_id=scene['scenario_id'],role='TRAIN'))
        if not parts:raise ValueError('No retained TRAIN data')
        data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        validate_transitions(data)
        save_npz(out/'transitions.npz',**data)
        write_json(out/'dataset.json',dict(schema='task-risk-baseline-dataset-v1',role='TRAIN',
            manifest_sha256=manifest['manifest_sha256'],transitions=len(data['x']),
            supplied_source_transitions=observed,retention='sorted-file prefix; no outcome selection',
            observation_contract=contract,sources=provenance,new_environment_steps=0,
            collection_cost_scope='source transitions listed; include source training/pretraining costs separately'))
        seal(out)
    except BaseException as exc:
        write_json(out/'failure.json',dict(error=repr(exc)));raise
