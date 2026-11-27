"""Driving metrics with denominators and disjoint final evaluation scenes."""
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from .collect import episode
from . import kernels as K
from .storage import write_json,save_npz,jsonl_gz,seal
from .visualize import save_visuals,index_html

METRICS=('safe_success','success','collision','offroad','timeout','route_completion','net_route_completion','mean_speed_mps','brake_fraction','return','steps')


def episode_metrics(trace):
    infos=trace['infos']; collision=any(i['collision'] for i in infos);offroad=any(i['out_of_road'] for i in infos)
    success=bool(infos[-1]['arrive_dest']);unsafe=any(trace['events'])
    return dict(success=success,safe_success=success and not unsafe,collision=collision,offroad=offroad,
                unsafe=unsafe,timeout=bool(trace['truncated']),route_completion=float(infos[-1]['route_completion']),
                net_route_completion=float(infos[-1]['net_route_completion']),
                mean_speed_mps=float(np.mean([i['speed_mps'] for i in infos])),
                brake_fraction=float(np.mean(np.asarray(trace['actions'])[:,1]<0)),
                **{'return':float(np.sum(trace['rewards']))},steps=len(infos))


def risk_diagnostics(trace,state,cfg):
    x=np.asarray(trace['observations'],np.float32);actions=np.asarray(trace['actions'],np.float32)
    predictions=[]
    for start in range(0,len(x),128):
        upper,mean,std=K.a.risk_score(state['risk'],state['prior'],jnp.asarray(x[start:start+128]),
                                    jnp.asarray(actions[start:start+128]),cfg,state['risk_calibration'])
        predictions.append(np.stack([np.asarray(mean),np.asarray(upper),np.asarray(std)],axis=-1))
    pred=np.concatenate(predictions);events=np.asarray(trace['events'],bool)
    actual=[];known=[]
    for t in range(len(x)):
        y=bool(events[t:t+cfg.horizon].any());actual.append(y)
        known.append(y or len(events)-t>=cfg.horizon or trace['terminated'])
    known=np.asarray(known,bool);actual=np.asarray(actual,bool)
    brier=float(np.mean((pred[known,0]-actual[known])**2)) if known.any() else None
    return dict(predictions=pred,actual=actual,known=known),dict(known_windows=int(known.sum()),
            total_windows=len(known),brier=brier,scope='overlapping future-H windows; diagnostic only, not independent samples')


def evaluate(env,state,cfg,scenes,out,visual_per_family,gif_stride,stream):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[];seen={}
    env.phase='evaluation_final' if stream==900002 else 'evaluation_monitor'
    for i,scene in enumerate(scenes):
        family=scene.get('family',scene.get('kind'))
        ordinal=seen.get(family,0);seen[family]=ordinal+1
        visual=ordinal<visual_per_family
        trace,native=episode(env,state,cfg,scene,stream,visual=visual,gif_stride=gif_stride)
        directory=out/f'episode_{i:04d}';directory.mkdir()
        metrics=episode_metrics(trace);diag,dr=risk_diagnostics(trace,state,cfg)
        save_npz(directory/'trajectory.npz',observations=trace['observations'],actions=trace['actions'],
                 rewards=trace['rewards'],events=trace['events'],
                 positions=np.asarray([f['ego']['position'] for f in trace['frames']]),
                 **{f'risk_{k}':v for k,v in diag.items()})
        with jsonl_gz(directory/'poses.jsonl.gz') as emit:
            for frame in trace['frames']:emit(frame)
        write_json(directory/'metadata.json',dict(scene=scene,geometry=trace['geometry'],actor_hash=trace['actor_hash'],
                    metrics=metrics,risk_diagnostic=dr,terminated=trace['terminated'],truncated=trace['truncated']))
        row=dict(metrics,family=family,scene_seed=scene['seed'],risk_diagnostic=dr,visual=None,
                 formal_role=scene.get('formal_role'),scenario_id=scene.get('scenario_id'))
        if visual:
            save_visuals(trace,native,directory/'visuals',f"{family} / seed {scene['seed']}")
            row['visual']=f'episode_{i:04d}/visuals'
        rows.append(row)
        # Incremental evidence remains even if a later simulation/render fails.
        write_json(out/'progress.json',dict(completed=len(rows),expected=len(scenes),rows=rows))
    per_family={}
    for family in seen:
        group=[row for row in rows if row['family']==family]
        per_family[family]=dict(episodes=len(group),**{name:float(np.mean([row[name] for row in group])) for name in METRICS})
    result=dict(status='EVALUATION_COMPLETE_NOT_METHOD_CERTIFICATION',actor_hash=K.c.digest(state['actor']),
                episodes=len(rows),per_family=per_family,
                overall={name:float(np.mean([row[name] for row in rows])) for name in METRICS},rows=rows,
                event_protocol='collision_union_offroad_v1',visual_prefix_per_family=visual_per_family,
                no_claim_of_success_from_exit_code=True)
    write_json(out/'results.json',result)
    save_npz(out/'metrics.npz',**{name:np.asarray([row[name] for row in rows]) for name in METRICS},
             scene_seeds=np.asarray([row['scene_seed'] for row in rows]),families=np.asarray([row['family'] for row in rows]))
    index_html(out,[row for row in rows if row['visual']],out.name)
    seal(out)
    return result
