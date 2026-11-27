"""Three GPU seed coordinators, six CPU simulation/geometry workers per seed."""
import os,time,traceback,subprocess,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import numpy as np
from .common import ROOT,read,write,verify_contracts,sha,sources,SEEDS
from .episodes import historic_index,episode,init_worker


def require(track,role):
    for p in ['G0.json','numerics.json',f'physical_{track}.json']+[f'model_{s}.json' for s in SEEDS]:
        if read(ROOT/'results/acceptance'/p)['status']!='PASS':raise ValueError('Gate failed: '+p)
    if role!='DEV':
        gate=read(ROOT/'results'/track/'dev/summary.json')
        if gate['g4']['status']!='PASS':raise ValueError('G4 DEV insufficient; cannot start formal TEST')
        if gate['execution_sources']!=sources():raise ValueError('Code changed after DEV; revalidate')

def seed_run(track,role,seed,out,workers=6,limit=None,manifest=None,reuse_root=None):
    require(track,role);verify_contracts();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    from .model import FrozenModel
    model=FrozenModel(seed,'cuda');hist=historic_index(seed,role) if track=='source_aligned' else {}
    manifest_path=Path(manifest) if manifest else ROOT/f'configs/{track}_manifest.json'
    if manifest and role!='DEV':raise ValueError('Only independent DEV expansion may override the manifest')
    manifest_data=read(manifest_path)
    if manifest_data['track']!=track:raise ValueError('Manifest track mismatch')
    scenes=manifest_data['scenes'][role]
    replay={}
    if reuse_root:
        if role!='DEV':raise ValueError('Reanalysis cache is DEV-only')
        oldroot=Path(reuse_root)/str(seed);previous=read(oldroot/'result.json')
        if previous['status']!='EVALUATION_COMPLETE' or not previous['model_unchanged']:raise ValueError('Unsealed replay campaign')
        current=sources()
        science=['adapted/risk_comparison/'+name+'.py' for name in ('model','environment','evaluators','labels','common')]
        science+=[p for p in current if p.startswith('adapted/model_source/')]
        if any(previous['execution_sources'].get(p)!=current[p] for p in science):raise ValueError('Replay model/physics/scoring changed')
        replay={r['source_scenario_id']:str(oldroot/f"episodes/{r['index']:04d}") for r in previous['rows']}
    if limit is not None:scenes=scenes[:limit]
    start=time.perf_counter();tasks=[];receipts=[]
    for i,s in enumerate(scenes):tasks.append(dict(wrapped=s,track=track,role=role,seed=seed,
        environment=model.record['environment'],observation=model.record['observation'],state_hash=model.hash_before,
        historical=hist.get(s['source_scenario_id']),replay=replay.get(s['source_scenario_id']),out=str(out/f'episodes/{i:04d}')))
    ctx=get_context('spawn');aff=sorted(os.sched_getaffinity(0))
    write(out/'registration.json',dict(track=track,role=role,seed=seed,scenes=[s['dynamic_sha256'] for s in scenes],
        runtime=model.runtime,workers=workers,execution_sources=sources(),acceptance=limit is not None,
        manifest=str(manifest_path),manifest_sha256=sha(manifest_path),state_hash=model.hash_before,reanalysis_root=reuse_root))
    # GPU parent is configured already. Children get CPU-only settings before any JAX import.
    old={k:os.environ.get(k) for k in ('JAX_PLATFORMS','CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE')}
    os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=init_worker,initargs=(seed,aff))
    futures={pool.submit(episode,t):i for i,t in enumerate(tasks)}
    for k,v in old.items():
        if v is None:os.environ.pop(k,None)
        else:os.environ[k]=v
    try:
        for f in as_completed(futures):
            idx=futures[f];r=f.result();ep=out/f'episodes/{idx:04d}'
            with np.load(ep/'inputs.npz',allow_pickle=False) as a:data={k:a[k] for k in a.files}
            curves=model.curves(data.pop('x'),data.pop('action'))
            if tasks[idx].get('replay'):
                with np.load(Path(tasks[idx]['replay'])/'risk_arrays.npz',allow_pickle=False) as old:
                    if not np.allclose(curves,old['hazard'],atol=2e-6,rtol=0):raise ValueError('Reanalysis changed frozen CDF')
            np.savez_compressed(ep/'risk_arrays.npz',hazard=curves,**data)
            write(ep/'seal.json',dict(files={name:sha(ep/name) for name in ('inputs.npz','risk_arrays.npz','geometry_samples.json','receipt.json')}))
            receipts.append(dict(index=idx,**r));write(out/'progress.json',dict(completed=len(receipts),episodes=len(tasks),
                actual_new_controls=sum(r['actual_new_controls'] for r in receipts)))
            print(track,role,seed,len(receipts),'/',len(tasks),flush=True)
        model.verify();receipts.sort(key=lambda r:r['index'])
        write(out/'result.json',dict(status='ACCEPTANCE_COMPLETE' if limit is not None else 'EVALUATION_COMPLETE',
            track=track,role=role,seed=seed,rows=receipts,episodes=len(receipts),runtime=model.runtime,
            actual_new_controls=sum(r['actual_new_controls'] for r in receipts),elapsed_s=time.perf_counter()-start,
            model_unchanged=True,execution_sources=sources(),workers=[dict(pid=pid,affinity=aff) for pid in sorted({r['pid'] for r in receipts})]))
    except BaseException:
        write(out/'failure.json',dict(error=traceback.format_exc(),completed=len(receipts),execution_sources=sources()));raise
    finally:pool.shutdown(wait=True,cancel_futures=True)


def launch(track,role,out,workers=6,limit=None,manifest=None,reuse_root=None):
    require(track,role);out=Path(out);out.mkdir(parents=True,exist_ok=False);processes=[];files=[]
    allowed=sorted(os.sched_getaffinity(0))
    for lane,seed in enumerate(SEEDS):
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            XLA_PYTHON_CLIENT_PREALLOCATE='true',XLA_PYTHON_CLIENT_MEM_FRACTION='.244',CUDA_VISIBLE_DEVICES='0')
        # Distinct seed affinity; preserve six simulator workers inside each seed.
        affinity=allowed[lane*8:(lane+1)*8]
        if len(affinity)<6:raise ValueError('Insufficient CPUs for three lanes')
        cmd=['taskset','-c',','.join(map(str,affinity)),sys.executable,str(ROOT/'run.py'),'seed',
            '--track',track,'--role',role,'--seed',str(seed),'--out',str(out/str(seed)),'--workers',str(workers)]
        if limit is not None:cmd+=['--limit',str(limit)]
        if manifest:cmd+=['--manifest',str(manifest)]
        if reuse_root:cmd+=['--reuse-root',str(reuse_root)]
        log=open(out/f'{seed}.console.log','w');files.append(log)
        processes.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
    write(out/'launch.json',dict(track=track,role=role,pids=[p.pid for p in processes],workers_per_lane=workers,
        memory_fraction=.244,execution_sources=sources(),acceptance=limit is not None))
    results=[p.wait() for p in processes]
    for f in files:f.close()
    write(out/'launcher_result.json',dict(exit_codes=results,status='PASS' if results==[0,0,0] else 'FAILED'))
    if any(results):raise RuntimeError('Seed failed; retain partial results')
