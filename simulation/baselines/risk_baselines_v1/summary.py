"""Descriptive paired benchmark tables. Never mix ID and OOD or hide timeouts."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
from toydrive.storage import read,write_json,verify,seal,sha
from .io import resolve

FIELDS=('safe_success','unsafe','collision','offroad','timeout','route_completion','return_sum','steps',
        'mean_speed_mps','brake_fraction')


def outcome(r):
    return 'unsafe' if bool(r['unsafe']) else 'safe_success' if bool(r['safe_success']) else 'timeout'


def table(path,rows):
    if not rows:raise ValueError('No records')
    with Path(path).open('x',newline='',encoding='utf-8') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)


def summarize(evaluation,out,reference_results=()):
    root=resolve(evaluation);verify(root);campaign=read(root/'result.json')
    if campaign['status']!='RISK_BASELINE_EVALUATION_COMPLETE':raise ValueError('Incomplete evaluation')
    rows=[];provenance=[]
    for job in campaign['jobs']:
        p=Path(job['path']);verify(p);result=read(p/'result.json');rows.extend(result['rows'])
        provenance.append(dict(path=str(p),method=result['method'],initialization=result['provenance']))
    for file in reference_results:
        p=resolve(file);other=read(p)
        if not isinstance(other.get('rows'),list):raise ValueError('Reference must be a result JSON with per-episode rows')
        if any(r.get('role')!=campaign['role'] for r in other['rows']):raise ValueError('Reference role differs')
        rows.extend(other['rows']);provenance.append(dict(path=str(p),sha256=sha(p),
            warning='external reference: environment and initialization parity require separate source audit'))
    index={};groups=set();roles=set()
    for r in rows:
        seed=int(r.get('training_seed',r.get('seed')));group=r['group'];scene=r['scenario_id']
        key=(seed,scene,group)
        if key in index:raise ValueError('Duplicate model-scene result')
        if bool(r['unsafe'])!=bool(r['collision'] or r['offroad']):raise ValueError('Joint-event metric inconsistent')
        if sum((bool(r['safe_success']),bool(r['unsafe']),bool(r['timeout'])))!=1:
            raise ValueError('Outcomes are not exhaustive/disjoint')
        index[key]=r;groups.add(group);roles.add(r['role'])
    if len(roles)!=1:raise ValueError('ID/OOD pooling is forbidden')
    groupkeys={g:{(s,k) for s,k,x in index if x==g} for g in groups}
    if len({frozenset(k) for k in groupkeys.values()})!=1:
        raise ValueError('Every method must have the same training-seed x physical-scene matrix')
    out=resolve(out);out.mkdir(parents=True,exist_ok=False)
    metrics=[];cells=defaultdict(list)
    for (seed,scene,group),r in index.items():
        for level in ('all','seed='+str(seed),'family='+r['family'],'difficulty='+r['difficulty']):
            cells[group,level].append(r)
    for (group,level),items in sorted(cells.items()):
        result=dict(group=group,level=level,episodes=len(items))
        result.update({f+'_mean':float(np.mean([v[f] for v in items])) for f in FIELDS})
        result.update({f+'_count':sum(bool(v[f]) for v in items) for f in FIELDS[:5]})
        metrics.append(result)
    paired=[];conversions=[];keys=sorted(next(iter(groupkeys.values())))
    for a in sorted(groups):
        for b in sorted(groups):
            if a>=b:continue
            counts=defaultdict(int);times=[]
            for seed,scene in keys:
                ra,rb=index[seed,scene,a],index[seed,scene,b]
                counts[outcome(ra),outcome(rb)]+=1
                record=dict(reference=a,candidate=b,seed=seed,scenario_id=scene,family=ra['family'],
                    reference_outcome=outcome(ra),candidate_outcome=outcome(rb),
                    safe_success_delta=int(rb['safe_success'])-int(ra['safe_success']),
                    unsafe_delta=int(rb['unsafe'])-int(ra['unsafe']))
                if ra['safe_success'] and rb['safe_success']:
                    record['paired_success_time_delta_s']=.05*(rb['steps']-ra['steps']);times.append(record['paired_success_time_delta_s'])
                paired.append(record)
            for (oa,ob),n in counts.items():conversions.append(dict(reference=a,candidate=b,reference_outcome=oa,candidate_outcome=ob,count=n))
            conversions.append(dict(reference=a,candidate=b,reference_outcome='both_success_time',candidate_outcome='delta_seconds',
                count=len(times),mean=None if not times else float(np.mean(times))))
    table(out/'metrics.csv',metrics);table(out/'paired.csv',paired);table(out/'conversions.csv',conversions)
    table(out/'episodes.csv',[dict(r) for r in rows])
    write_json(out/'result.json',dict(role=next(iter(roles)),groups=sorted(groups),
        physical_scenes=len({r['scenario_id'] for r in rows}),training_seeds=len({k[0] for k in keys}),
        metrics=metrics,provenance=provenance,statistical_superiority_claimed=False,
        note='Episode counts are not independent training repetitions. Reference parity is not established by equal seed labels.'))
    seal(out)
