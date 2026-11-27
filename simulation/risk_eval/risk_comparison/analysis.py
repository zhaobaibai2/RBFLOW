import csv
from pathlib import Path
import numpy as np
from .common import ROOT,read,write,sources,SEEDS,FAMILIES
from .metrics import measures,threshold,clustered_ci


def summarize(track,role,root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    parts=[];meta=[];receipts=[];all_sources=[]
    for seed in SEEDS:
        result=read(root/str(seed)/'result.json')
        if result['status']!='EVALUATION_COMPLETE':raise ValueError('Acceptance is not formal result')
        all_sources.append(result['execution_sources'])
        for r in result['rows']:
            p=root/str(seed)/f"episodes/{r['index']:04d}"
            a=dict(np.load(p/'risk_arrays.npz',allow_pickle=False));n=len(a['steps']);parts.append(a)
            meta+= [dict(seed=seed,family=r['scene']['family'],scenario_id=r['scenario_id'],cluster=r['dynamic_sha256'],episode=r['scenario_id']+':'+str(seed))]*n
            receipts.append(r)
    if any(s!=all_sources[0] for s in all_sources):raise ValueError('Mixed code versions')
    arrays={k:np.concatenate([a[k] for a in parts]) for k in parts[0]};n=len(meta)
    arrays.update(seed=np.array([r['seed'] for r in meta]),family=np.array([r['family'] for r in meta]),
        cluster=np.array([r['cluster'] for r in meta]),episode=np.array([r['episode'] for r in meta]))
    np.savez_compressed(out/'risk_arrays.npz',**arrays)
    thresholds={};dev=None
    if role!='DEV':dev=read(ROOT/'results'/track/'dev/thresholds.json')
    methods={'collision':['ttc','pf','rac','hazard_union_score'], 'union':['ttc_boundary','pf','rac_boundary','hazard_union']}
    rows=[];groups=[('all',np.ones(n,bool))]+[(f,arrays['family']==f) for f in FAMILIES]+[(str(s),arrays['seed']==s) for s in SEEDS]
    for label,names in methods.items():
        for j,h in enumerate((10,20,40)):
            for name in names:
                score=arrays['hazard'][:,h-1] if name.startswith('hazard') else arrays[name]
                valid=arrays[label+'_known'][:,j];y=arrays[label+'_y'][:,j]
                key=label+':'+str(h)+':'+name
                cut=threshold(y[valid],score[valid]) if role=='DEV' else dev.get(key)
                thresholds[key]=cut
                for group,mask in groups:
                    keep=valid&mask;m=measures(y[keep],score[keep],cut,name=='hazard_union')
                    row=dict(track=track,role=role,label=label,horizon_steps=h,method=name,group=group,
                        censored=int((mask&~valid).sum()),threshold=cut,**m)
                    if group=='all':row['ci']=clustered_ci(y[keep],score[keep],arrays['cluster'][keep],name=='hazard_union',cut)
                    rows.append(row)
    counts=[]
    for family in FAMILIES:
        mask=arrays['family']==family;rr=[r for r in receipts if r['scene']['family']==family]
        counts.append(dict(family=family,episodes=len(rr),positive_union_episodes=sum(r['collision'] or r['offroad'] for r in rr),
            positive_collision_episodes=sum(r['collision'] for r in rr),windows=int(mask.sum()),
            valid_union_windows=[int((mask&arrays['union_known'][:,j]).sum()) for j in range(3)],
            positive_union_windows=[int(arrays['union_y'][mask,j].sum()) for j in range(3)],
            censored_union_windows=[int((mask&~arrays['union_known'][:,j]).sum()) for j in range(3)],
            positive_union_fraction=[float(arrays['union_y'][mask&arrays['union_known'][:,j],j].mean()) if (mask&arrays['union_known'][:,j]).any() else None for j in range(3)],
            event_times_s=[r['steps']*.05 for r in rr if r['collision'] or r['offroad']],
            scheduled_interaction_onsets_s=[a['lane_change']['start_s'] if a.get('lane_change') else a['speed_profile'][1][0]
                for r in rr for a in r['scene']['actors'] if a.get('lane_change') or len(a['speed_profile'])>1]))
    positive=sum(r['collision'] or r['offroad'] for r in receipts);negative=len(receipts)-positive
    c=read(ROOT/'configs/evaluator_contract.json')['g4'];g4=dict(status='PASS' if positive>=c['min_positive_episodes_pooled'] and negative>=c['min_negative_episodes_pooled'] else 'INSUFFICIENT_EVENTS',
        positive_episodes=positive,negative_episodes=negative,minimum_positive=c['min_positive_episodes_pooled'],
        statistical_power_certified=False,positive_physical_clusters=len({r['dynamic_sha256'] for r in receipts if r['collision'] or r['offroad']}),
        valid_two_second_windows=int(arrays['union_known'][:,2].sum()),positive_two_second_windows=int(arrays['union_y'][:,2].sum()),
        censored_two_second_windows=int((~arrays['union_known'][:,2]).sum()))
    write(out/'summary.json',dict(track=track,role=role,rows=rows,counts=counts,g4=g4,
        episodes=len(receipts),actual_new_controls=sum(r['actual_new_controls'] for r in receipts),
        historical_controls_reused=sum(r['steps'] for r in receipts if r['reused']),execution_sources=all_sources[0],
        note='Three independent training seeds; continuous windows are not independent training repetitions'))
    write(out/'thresholds.json',thresholds)
    fieldnames=[k for k in rows[0] if k!='ci']
    with open(out/'Table_R1.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows({k:r.get(k) for k in fieldnames} for r in rows)
    print(track,role,g4,'windows',n,flush=True)
    return g4
