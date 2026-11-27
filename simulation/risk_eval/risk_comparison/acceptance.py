import time,os,traceback
import numpy as np
from .common import ROOT,read,write,verify_contracts,FAMILIES,bind_source,sources

def physical(track):
    bind_source()
    from .environment import RiskEnv
    settings=read(ROOT/'configs/model_registry.json')['models'][0]['environment']
    manifest=read(ROOT/f'configs/{track}_manifest.json');rows=[];actual=0;traces={}
    for family in FAMILIES:
        scene=next(r['source_scene'] for r in manifest['scenes']['DEV'] if r['source_scene']['family']==family)
        env=RiskEnv(settings,track);samples=[]
        try:
            x,_=env.reset(scene)
            first=env.fingerprint().copy(); initial=x.copy()
            # NPC-only acceptance fixture: hold the ego stationary during reset setup.
            env.env.agent.set_velocity([1.,0.],0.)
            env.env.agent.set_static(True)
            for step in range(600):
                frame=env.frame()
                for b in frame['obstacles']:
                    samples.append(dict(time=frame['time'],actor_id=b['actor_id'],target_speed=b['desired_speed_mps'],
                        actual_speed=float(np.linalg.norm(b['velocity'])),position=b['position'],command=b['npc_command']))
                _,_,term,trunc,_=env.step([0.,0.]);actual+=1
                if term or trunc:break
            if not samples and family!='normal':raise AssertionError('No physical NPC')
            if samples:
                a=samples[0];last=samples[-1]
                if family=='cut_in':
                    delta=np.linalg.norm(np.asarray(last['position'])-a['position'])
                    if delta<2:raise AssertionError('NPC did not move')
                    lane=env.lanes[scene['actors'][0]['lane_change']['to_lane']]
                    lateral=lane.local_coordinates(last['position'])[1]
                    if abs(lateral)>.5:raise AssertionError('Physical cut-in not completed')
                targets=np.array([s['target_speed'] for s in samples]);speeds=np.array([s['actual_speed'] for s in samples])
                if family!='cut_in' and speeds.max()-speeds.min()<.5:raise AssertionError('NPC speed intervention absent')
                if family=='yield_recover' and speeds[-1]<scene['actors'][0]['initial_speed_mps']*.8:raise AssertionError('Recovery absent')
                metric=dict(speed_rmse_mps=float(np.sqrt(np.mean((targets-speeds)**2))),actual_min_speed=float(speeds.min()),actual_max_speed=float(speeds.max()))
            else:metric={}
            # Repeated reset must recover exact initial physical/observation state.
            xr,_=env.reset(scene)
            if not np.allclose(first,env.fingerprint(),atol=1e-4,rtol=0) or not np.array_equal(initial,xr):raise AssertionError('Reset drift')
            if track=='native_pid' and any(p.i_error!=0 or p.p_error!=0 for d in env.pids.values() for p in d.values()):raise AssertionError('PID reset failed')
            traces[family]=samples;rows.append(dict(family=family,controls=step+1,**metric))
        finally:env.close()
    dest=ROOT/'results/acceptance'/f'physical_{track}.json'
    if dest.exists():
        previous=dest.with_name(dest.stem+'_attempt1.json')
        if not previous.exists():previous.write_bytes(dest.read_bytes())
    write(dest,dict(npc_only_fixture='ego stationary collision body during reset setup; no D loaded',status='PASS',track=track,rows=rows,actual_controls=actual,traces=traces,execution_sources=sources()))
    return dest

def model(seed):
    from .model import FrozenModel
    m=FrozenModel(seed,'cuda');from toydrive import kernels as K
    from toydrive.collect import key_for
    import jax
    base=ROOT.parent/'our/RBflow/runs/rbflow_corrected_1m_20261007_v1/eval/D'/str(seed)/'TEST_ID'
    # Numerical compatibility fixture only, not a DEV/TEST selection signal.
    import gzip,json
    p=sorted(base.rglob('transitions.jsonl.gz'))[0]
    with gzip.open(p,'rt') as f:r=json.loads(next(f))
    scene=read(p.parent/'metadata.json')['scene'];x=np.asarray(r['x'],np.float32);a=np.asarray(r['action'],np.float32)
    got=m.action(x,scene['scene_seed'],0)
    reference=K.act(m.state,x,m.cfg,key_for(seed,74019,scene['scene_seed'],0))
    c=m.curves(x[None],a[None])[0]
    exact_ref=np.asarray(K.cumulative_members(m.state['risk'],m.state['prior'],x[None],a[None],m.cfg,m.state['risk_calibration']).mean(axis=-2))[0]
    if np.max(abs(got-a))>2e-6 or np.max(abs(got-reference))>2e-6 or np.max(abs(c-exact_ref))>2e-6:raise AssertionError('Frozen inference mismatch')
    m.verify()
    hashes={k:K.c.digest(m.state[k]) for k in ('actor','q','risk','prior')}
    write(ROOT/'results/acceptance'/f'model_{seed}.json',dict(status='PASS',seed=seed,runtime=m.runtime,component_hashes=hashes,
        calibration=np.asarray(m.state['risk_calibration']).tolist(),max_action_error=float(np.max(abs(got-a))),
        max_curve_error=float(np.max(abs(c-exact_ref))),observation=m.record['observation'],state_hash=m.hash_before))
    return m

def g0():
    lock=verify_contracts();assets=read(ROOT/'configs/asset_registry.json')
    from .common import sha
    if any(sha(ROOT/'assets/metadrive-0.4.3'/p)!=h for p,h in assets['files'].items()):raise ValueError('Asset changed')
    if any(v['installed']!=v['tagged'] for v in lock['native_sources'].values()):raise ValueError('Native installed/tag mismatch')
    write(ROOT/'results/acceptance/G0.json',dict(status='PASS',asset_files=len(assets['files']),native_sources=lock['native_sources']))
