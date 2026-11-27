"""Consume already-collected branch labels, including event-time information."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
import numpy as np
from .metrics import probability, rank_pairs, priority
from .common import write

HORIZONS=(1,5,10,12,13,14,15,20,30,40)


def contrast(mean,u,y,known,readout):
    # Shapes: parent,candidate,horizon and parent,repeat,candidate,horizon.
    mean=np.asarray(mean); u=np.asarray(u); y=np.asarray(y,bool); known=np.asarray(known,bool)
    if mean.shape!=u.shape or y.shape!=known.shape or y.shape[0]!=len(mean) or y.shape[2:]!=mean.shape[1:]:
        raise ValueError('Candidate/replica axes do not agree')
    if np.any(y & ~known): raise ValueError('Event marked unknown')
    if not np.isfinite(mean).all() or not np.isfinite(u).all(): raise ValueError('Nonfinite scorer')
    result={}
    for h in HORIZONS:
        truth=y[...,h-1].mean(1); k=known[...,h-1].all(1)
        result[str(h)]=dict(mean_ranking=rank_pairs(mean[...,h-1],truth,k),
            upper_ranking=rank_pairs(u[...,h-1],truth,k),
            probability=probability(np.broadcast_to(mean[:,None,:,h-1],y[...,h-1].shape),y[...,h-1],known[...,h-1]))
    truth=priority(y.mean(1),readout); k=known.all(axis=(1,3))
    return dict(horizons=result,time_priority=dict(
        mean=rank_pairs(priority(mean,readout),truth,k),u=rank_pairs(priority(u,readout),truth,k)),
        independent_parent_count=len(mean),all_branches_correlated=True,
        U_is_not_probability=True,no_terminal_information_does_not_erase_time_information=True)


def existing_branches(root,ev,out):
    root=Path(root); reports={}
    frozen=root/'runs/diagnostic_frozen_8209_mixed_20260929_v1'
    expanded=root/'runs/diagnostic_coverage_8209_mixed_20260929_v1'
    if frozen.exists():
        ev.seal(frozen); reg=ev.json(frozen/'registration.json')
        original=ev.json(frozen/'result.json'); rows=[]
        for p in sorted(frozen.glob('parent_*.npz')):
            rows.append(ev.arrays(p))
        if rows:
            arrays={k:np.stack([r[k] for r in rows]) for k in ('mean','upper','actual','known')}
            # Current registered checkpoints preserve this readout; source contract binds it.
            checkpoint=Path(original['source']['checkpoint'])
            readout=ev.json(checkpoint/'contract.json')['algorithm']['risk_readout']
            reports['original_raw']=contrast(arrays['mean'],arrays['upper'],arrays['actual'],arrays['known'],readout)
    else: reports['original_raw']=dict(status='MISSING_EVIDENCE',path=str(frozen))
    if expanded.exists():
        ev.seal(expanded); groups={}; per_parent=[]
        for p in sorted(expanded.glob('parent_*_receipt.json')):
            receipt=ev.json(p); pred={r['label']:r['prediction'] for r in receipt['predictions']}
            trace_path=p.with_name(p.name.replace('_receipt.json','_traces.jsonl.gz'))
            with gzip.open(ev.touch(trace_path),'rt',encoding='utf-8') as f:
                traces=[json.loads(line) for line in f if line.strip()]
            keys={(r['repeat'],r['label']) for r in traces}
            if len(keys)!=len(traces): raise ValueError('Duplicated branch/repeat evidence')
            if receipt['actor_hash_before']!=receipt['actor_hash_after'] or receipt['critic_hash_before']!=receipt['critic_hash_after']:
                raise ValueError('Frozen coverage experiment changed networks')
            for r in traces:
                if r['data_role']!='diagnostic': raise ValueError('Coverage role mismatch')
                for step in r['steps']:
                    if not np.allclose(step['requested_action'],step['executed_action'],atol=1e-6,rtol=0):
                        raise ValueError('Coverage requested/executed action mismatch')
            index={(r['repeat'],r['label']):r for r in traces}
            for group in sorted({r['group'] for r in traces}):
                labels=sorted({r['label'] for r in traces if r['group']==group})
                repeats=sorted({r['repeat'] for r in traces})
                y=np.asarray([[index[rep,label]['actual'] for label in labels] for rep in repeats])
                k=np.asarray([[index[rep,label]['known'] for label in labels] for rep in repeats])
                m=np.asarray([pred[label]['mean_curve'] for label in labels])
                u=np.asarray([pred[label]['u_curve'] for label in labels])
                groups.setdefault(group,[]).append((m,u,y,k))
                per_parent.append(dict(parent=receipt['parent'],group=group,
                    report=contrast(m[None],u[None],y[None],k[None],'terminal_plus_time')))
        for group,rows in groups.items():
            m,u,y,k=[np.stack([r[i] for r in rows]) for i in range(4)]
            reports['expanded_'+group]=contrast(m,u,y,k,'terminal_plus_time')
        write(out/'per_parent.json',per_parent)
    else: reports['expanded']=dict(status='MISSING_EVIDENCE',path=str(expanded))
    write(out/'branch_metrics.json',reports)
    return dict(reports=reports,expanded_actions_are_diagnostic_not_Raw_pstar=True,
                reward_return_truth='unavailable where reward was not archived',environment_steps=0)
