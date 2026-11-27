"""Parallel CPU geometry/physics with GPU model inference in the seed coordinator."""
import gzip,json,time,os,traceback
from pathlib import Path
import numpy as np
from .common import ROOT,read,write,sha,sources,bind_source
from .labels import windows
from .evaluators import score

_WORKER_MODEL=None

def init_worker(seed,affinity):
    os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if affinity:os.sched_setaffinity(0,affinity)
    global _WORKER_MODEL
    from .model import FrozenModel
    _WORKER_MODEL=FrozenModel(seed,'cpu')

def visible_from_slots(frame,x):
    """Reconstruct current encoder visibility from its saved four object slots."""
    ego=frame['ego'];h=ego['heading'];co,si=np.cos(h),np.sin(h);basis=np.array([[co,si],[-si,co]])
    rows=np.asarray(x)[275:311].reshape(4,9); selected=[]; used=set()
    for row in rows:
        if row[0]<.5:continue
        candidates=[]
        for i,b in enumerate(frame['obstacles']):
            if i in used:continue
            relative=basis@(np.asarray(b['position'])-ego['position'])
            error=np.linalg.norm(relative-row[1:3]*50.)
            candidates.append((error,i,b))
        if not candidates:raise ValueError('Visible slot without geometry')
        err,i,b=min(candidates,key=lambda v:v[:2])
        if err>.03:raise ValueError('Pre-action frame/slot geometry mismatch: '+str(err))
        used.add(i);selected.append({k:v for k,v in b.items() if k not in ('npc_command','desired_speed_mps','lane_change_fraction')})
    return dict(frame,obstacles=selected)

def historic_index(seed,role):
    base=Path(read(ROOT/'configs/model_registry.json')['historical_root'])
    root=base/f'eval/D/{seed}/{role}/episodes' if role!='DEV' else base/f'train/D/{seed}/dev/01000000'
    result={}
    for p in root.rglob('metadata.json'):
        a=read(p);s=a.get('scene',{});sid=s.get('scenario_id')
        if sid and (p.parent/'transitions.jsonl.gz').exists():result[sid]=str(p.parent)
    return result

def extract(records,geometry,scene,out,identity,initial_frame=None):
    n=len(records);starts=np.arange(0 if initial_frame is not None else 10,n,10,dtype=np.int32)
    x=np.asarray([records[i]['x'] for i in starts],np.float32);actions=np.asarray([records[i]['action'] for i in starts],np.float32)
    frames=[];scores=[]
    for i in starts:
        before=initial_frame if i==0 else records[i-1]['frame']
        visible=visible_from_slots(before,records[i]['x']);frames.append(visible);scores.append(score(visible,geometry))
    cols={k:np.asarray([r[k] for r in scores]) for k in scores[0]} if scores else {}
    collision=np.asarray([r['info']['collision'] for r in records]);offroad=np.asarray([r['info']['out_of_road'] for r in records])
    safe=bool(records[-1]['info']['safe_terminal']);labels=windows(collision,offroad,safe,starts)
    arrays=dict(x=x,action=actions,steps=starts,**cols)
    for label,row in labels.items():
        for k,v in row.items():arrays[label+'_'+k]=v
    np.savez_compressed(out/'inputs.npz',**arrays)
    write(out/'geometry_samples.json',dict(frames=frames,geometry=geometry))
    last=records[-1]['info'];receipt=dict(identity,scene=scene,steps=n,samples=len(starts),
        collision=bool(collision.any()),offroad=bool(offroad.any()),safe_success=safe,
        timeout=bool(last['timeout']),input_sha256=sha(out/'inputs.npz'),
        first_sample_step=int(starts[0]) if len(starts) else None,training_updates=0,replay_writes=0)
    write(out/'receipt.json',receipt)
    return receipt

def episode(task):
    started=time.perf_counter();out=Path(task['out']);out.mkdir(parents=True,exist_ok=False)
    attempted=0
    identity=dict(seed=task['seed'],track=task['track'],role=task['role'],scenario_id=task['wrapped']['scenario_id'],
        source_scenario_id=task['wrapped']['source_scenario_id'],dynamic_sha256=task['wrapped']['dynamic_sha256'],
        pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),execution_sources=sources())
    try:
        scene=task['wrapped']['source_scene']
        if task.get('replay'):
            old=Path(task['replay']);prior=read(old/'receipt.json');seal=read(old/'seal.json')
            if any(sha(old/name)!=h for name,h in seal['files'].items()):raise ValueError('Replay seal mismatch')
            if any(prior[k]!=identity[k] for k in ('seed','track','source_scenario_id','dynamic_sha256')):raise ValueError('Replay identity mismatch')
            origin=old;origin_receipt=prior
            while origin_receipt.get('reanalysis_of'):
                origin=Path(origin_receipt['reanalysis_of']);origin_receipt=read(origin/'receipt.json')
            trace=Path(origin_receipt['historical'])/'transitions.jsonl.gz' if origin_receipt['reused'] else origin/'transitions.jsonl.gz'
            with gzip.open(trace,'rt') as f:records=[json.loads(line) for line in f]
            geometry=read(old/'geometry_samples.json')['geometry']
            identity.update(reused=True,reanalysis_of=str(old),collector_execution_sources=prior['execution_sources'],
                replay_trace_sha256=sha(trace),actual_new_controls=0)
            initial=origin_receipt.get('frame0')
            if initial is not None:identity['frame0']=initial
            result=extract(records,geometry,scene,out,identity,initial)
            with np.load(old/'inputs.npz',allow_pickle=False) as before,np.load(out/'inputs.npz',allow_pickle=False) as after:
                if set(before.files)!=set(after.files) or any(not np.array_equal(before[k],after[k],equal_nan=True) for k in before.files):raise ValueError('Reanalysis changed scientific inputs')
        elif task.get('historical'):
            old=Path(task['historical']);meta=read(old/'metadata.json')
            if meta['state_hash']!=task['state_hash'] or meta['scene']['physical_sha256']!=scene['physical_sha256']:raise ValueError('Historical model/scene mismatch')
            with gzip.open(old/'transitions.jsonl.gz','rt') as f:records=[json.loads(line) for line in f]
            identity.update(reused=True,historical=str(old),historical_trace_sha256=sha(old/'transitions.jsonl.gz'),actual_new_controls=0,
                missing_initial_frame='sample step 0 omitted; use steps 10,20,...')
            result=extract(records,meta['geometry'],scene,out,identity)
        else:
            from .environment import RiskEnv
            from toydrive.observation import contract
            env=RiskEnv(task['environment'],task['track'])
            records=[]
            try:
                x,_=env.reset(scene);initial=env.frame();geometry=env.geometry()
                if env.obs_contract!=task['observation']:raise ValueError('Observation contract mismatch')
                with gzip.open(out/'transitions.jsonl.gz','wt') as log:
                    for step in range(env.cfg.max_steps):
                        a=_WORKER_MODEL.action(x,scene['scene_seed'],step)
                        # Reserve a durable block before stepping. Interrupted blocks have
                        # a conservative upper bound; completed episodes retain exact costs.
                        # Avoid 18 workers synchronously committing the HDD journal every step.
                        if attempted%32==0:
                            write(out/'accounting.json',dict(attempted=min(attempted+32,env.cfg.max_steps),completed=len(records),exact=False,reservation_block=32))
                        attempted+=1
                        nx,r,terminated,truncated,info=env.step(a)
                        record=dict(step=step,x=x.tolist(),action=a.tolist(),next_x=nx.tolist(),reward=r,
                            terminated=terminated,truncated=truncated,info=info,frame=env.frame())
                        log.write(json.dumps(record,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())+'\n');records.append(record);x=nx
                        if terminated or truncated:break
                identity.update(reused=False,actual_new_controls=attempted,frame0=initial)
                result=extract(records,geometry,scene,out,identity,initial)
                write(out/'accounting.json',dict(attempted=attempted,completed=len(records),exact=True))
                _WORKER_MODEL.verify()
            finally:env.close()
        result.update(elapsed_s=time.perf_counter()-started)
        write(out/'receipt.json',result);return result
    except BaseException:
        if not task.get('historical') and not task.get('replay'):
            write(out/'accounting.json',dict(attempted=attempted,completed=len(records) if 'records' in locals() else 0,exact=False))
        write(out/'failure.json',dict(error=traceback.format_exc(),attempted_controls=attempted,**identity))
        raise
