"""Native paired branches; policy/tail versions and trajectory groups retained."""
import numpy as np
import jax
import jax.numpy as jnp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic
from . import kernels as K
from .environment import replay_prefix
from .storage import jsonl_gz,write_json,save_npz,save_state,load_state
from .labels import branch_labels
from .learning import choose_parent, occupancy_windows


def key_for(seed,*coordinates):
    key=jax.random.PRNGKey(int(seed))
    for value in coordinates:key=jax.random.fold_in(key,int(value))
    return key


def episode(env,state,cfg,scene,stream,visual=False,gif_stride=4):
    obs,_=env.reset(scene) if 'kind' in scene else env.reset(int(scene['seed']),scene['family'])
    observations=[];actions=[];rewards=[];events=[];infos=[]
    fingerprints=[env.fingerprint()];frames=[env.frame()];native_frames=[];native_times=[]
    geometry=env.geometry()
    if visual:native_frames.append(env.topdown());native_times.append(0.)
    terminated=truncated=False
    for step in range(env.cfg.max_steps):
        observations.append(obs.copy())
        action=K.act(state,obs,cfg,key_for(cfg.seed,stream,scene['seed'],step))
        obs,reward,terminated,truncated,info=env.step(action)
        actions.append(action);rewards.append(reward);events.append(info['unsafe']);infos.append(info)
        fingerprints.append(env.fingerprint());frames.append(env.frame())
        if visual and ((step+1)%gif_stride==0 or terminated or truncated):
            native_frames.append(env.topdown());native_times.append(env.t*env.cfg.dt)
        if terminated or truncated:break
    if not (terminated or truncated):raise RuntimeError('Episode was not closed')
    result=dict(scene=scene,observations=observations,actions=actions,rewards=rewards,events=events,
                infos=infos,fingerprints=fingerprints,frames=frames,geometry=geometry,
                terminated=terminated,truncated=truncated,actor_hash=K.c.digest(state['actor']),native_frame_times=native_times)
    return result,native_frames


def _collect_parent(env,state,cfg,round_index,i,scene,repeats=1,challenge=False,windows=8):
    import os
    started=monotonic();env.phase='train_occupancy'
    trace,_=episode(env,state,cfg,scene,stream=10000+round_index)
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,round_index,i,0x414745]))
    age,eligible=choose_parent(trace['observations'],env.obs_contract['native_dim'],env.cfg.neighbor_slots,rng,challenge)
    x=np.asarray(trace['observations'][age],np.float32)
    prefix=trace['actions'][:age];fingerprints=trace['fingerprints'][:age+1]
    z=jax.random.normal(key_for(cfg.seed,701,round_index,i),(cfg.branch_actions,2))
    raw=np.asarray(K.c.flow(state['actor'],jnp.broadcast_to(jnp.asarray(x),(cfg.branch_actions,cfg.obs_dim)),z,cfg))
    uniform=np.asarray(jax.random.uniform(key_for(cfg.seed,702,round_index,i),raw.shape,minval=-.96,maxval=.96))
    candidates=np.where((np.arange(cfg.branch_actions)<cfg.branch_actions//2)[:,None],raw,uniform)
    actor_hash=K.c.digest(state['actor']);tail_q=state.get('label_q',state['q']);tail_hash=K.c.digest(tail_q)
    parent_log=dict(parent=i,scene=scene,age=age,actor_hash=actor_hash,tail_hash=tail_hash,
        prefix_actions=prefix,prefix_fingerprints=fingerprints,observation=x,
        occupancy_terminal=trace['infos'][-1],candidates=candidates,occupancy_trace=trace,
        sampling_kind='challenge' if challenge else 'natural',challenge_eligible=eligible)
    rows=[];errors=[];branch_logs=[]
    # One bootstrap draw per trajectory, shared by all actions/repeats/windows.
    bootstrap=np.random.default_rng(np.random.SeedSequence([cfg.seed,int(scene['seed']),0x425354])).poisson(1,cfg.heads).astype(np.float32)
    for rep in range(repeats):
        labels=[];tails=[]
        for j,first in enumerate(candidates):
            env.phase='train_prefix_replay'
            error=replay_prefix(env,scene['seed'],scene if 'kind' in scene else scene['family'],prefix,fingerprints);errors.append(error)
            env.phase='train_branch';obs=env.obs.copy();rewards=[];events=[];actions=[];outcomes=[]
            terminated=truncated=False
            for t in range(env.cfg.max_steps-age):
                action=first if t==0 else K.act(state,obs,cfg,key_for(cfg.seed,703,round_index,i,rep,t))
                obs,reward,terminated,truncated,info=env.step(action)
                rewards.append(reward);events.append(info['unsafe']);actions.append(action)
                outcomes.append(dict(step=t+1,reward=reward,event=info['unsafe'],collision=info['collision'],
                    offroad=info['out_of_road'],success=info['arrive_dest'],terminated=terminated,truncated=truncated,
                    progress=info['route_completion'],position=env.frame()['ego']['position']))
                if terminated or truncated:break
            tail=None;next_actions=np.zeros((4,2),np.float32)
            if truncated and cfg.q_tail=='frozen_bootstrap':
                next_actions=np.stack([K.act(state,obs,cfg,key_for(cfg.seed,704,round_index,i,rep,s)) for s in range(4)])
                xx=jnp.broadcast_to(jnp.asarray(obs),(4,cfg.obs_dim))
                tail=float(np.asarray(K.c.q_score(tail_q,xx,jnp.asarray(next_actions))).mean())
            label=branch_labels(rewards,events,terminated,truncated,info['arrive_dest'],cfg.horizon,cfg.gamma,tail)
            labels.append(label)
            # Raw components permit an EXPLICIT re-labelling experiment later.
            tails.append(dict(mc_return=float(np.dot(rewards,cfg.gamma**np.arange(len(rewards)))),
                tail_discount=cfg.gamma**len(rewards) if truncated else 0.,tail_x=obs.copy(),tail_actions=next_actions,
                tail_used=tail is not None))
            branch_logs.append(dict(parent=i,branch=j,repeat=rep,scene=scene,actor_hash=actor_hash,
                first_action=first,replay_max_abs_error=error,label=label,actions=actions,transitions=outcomes,
                frozen_q_tail=tail,q_tail_hash=tail_hash,q_tail_protocol=cfg.q_tail))
        row=dict(x=x,actions=candidates,group_id=np.int64(scene['seed']),repeat_index=np.int32(rep),
                 sampling_kind=np.int32(challenge),age=np.int32(age),weights=bootstrap)
        for name in ('returns','q_valid','has_event','event_time','observed','cdf_known'):
            row[name]=np.asarray([v[name] for v in labels])
        for name in ('mc_return','tail_discount','tail_x','tail_actions','tail_used'):
            row[name]=np.asarray([v[name] for v in tails])
        rows.append(row)
    aux=occupancy_windows(trace,cfg.horizon,windows,
        np.random.default_rng(np.random.SeedSequence([cfg.seed,int(scene['seed']),0x57494E])))
    aux.update(weights=bootstrap,group_id=np.int64(scene['seed']))
    receipt=dict(parent=i,scene=scene,age=age,repeats=repeats,sampling_kind=int(challenge),
        challenge_eligible=eligible,replay_max_abs_error=max(errors),q_valid=sum(int(v['q_valid'].sum()) for v in rows),
        censored=sum(bool(log['label']['truncated']) for log in branch_logs),env_pid=os.getpid(),
        env_jax_backend=jax.default_backend(),env_cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        started_monotonic=started,finished_monotonic=monotonic(),elapsed_seconds=monotonic()-started)
    return rows,receipt,parent_log,branch_logs,aux


_WORKER=None


def _worker_init(state_path,environment_config,cfg):
    import os
    os.environ['JAX_PLATFORMS']='cpu';os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    from .config import Environment
    from .environment import RoadEnv
    import atexit
    global _WORKER
    state,_=load_state(state_path)
    if jax.default_backend()!='cpu':raise RuntimeError('Environment worker must use CPU JAX')
    _WORKER=(RoadEnv(Environment(**environment_config),budget=None),state,cfg)
    atexit.register(_WORKER[0].close)


def _worker_parent(task):
    import traceback
    round_index,i,scene,repeats,challenge,windows=task
    env,state,cfg=_WORKER
    before_counts=dict(env.counts);before_attempts=dict(env.attempts)
    try:payload=_collect_parent(env,state,cfg,round_index,i,scene,repeats,challenge,windows);error=None
    except BaseException:payload=None;error=traceback.format_exc()
    counts={key:env.counts.get(key,0)-before_counts.get(key,0) for key in env.counts}
    attempts={key:env.attempts.get(key,0)-before_attempts.get(key,0) for key in env.attempts}
    return dict(parent=i,payload=payload,error=error,counts=counts,attempts=attempts)


def collect(env,state,cfg,round_index,scenes,directory,env_workers=1,*,repeats=1,
            challenge_fraction=0.,windows=8,tail_q=None):
    """One occupancy plus repeated (prefix + suffix) per candidate and parent.

    Changing continuation actor creates a new label version. Frozen tail_q is
    supplied by the alignment owner, never silently refreshed within a pool.
    """
    from pathlib import Path
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    if not scenes or env_workers<1 or type(repeats) is not int or repeats<1 or type(windows) is not int or windows<1 or not 0<=challenge_fraction<=1:
        raise ValueError('Invalid branch collection settings')
    actor_hash=K.c.digest(state['actor']);tail_q=state['q'] if tail_q is None else tail_q;tail_hash=K.c.digest(tail_q)
    label_state=dict(state,label_q=tail_q)
    rows=[];auxiliary=[];parent_receipts=[];started=monotonic();before_attempted=dict(env.attempts)
    worst_case=len(scenes)*env.cfg.max_steps*(1+cfg.branch_actions*repeats)
    if env.budget is not None and env.total_steps+worst_case>env.budget:raise RuntimeError('Collection exceeds interaction ceiling')
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,round_index,0x434841]))
    # Keep at least one natural parent unless this is an explicit challenge-only diagnostic.
    n_challenge=int(len(scenes)*challenge_fraction)
    challenge=set(rng.choice(len(scenes),n_challenge,replace=False).tolist())
    tasks=[(round_index,i,scene,repeats,i in challenge,windows) for i,scene in enumerate(scenes)]
    state_path=directory/'worker_state.npz';save_state(state_path,label_state,dict(actor_hash=actor_hash,tail_hash=tail_hash,round=round_index))
    if env_workers>1:
        import os
        keys=('JAX_PLATFORMS','CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE');previous={key:os.environ.get(key) for key in keys}
        try:
            os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',XLA_PYTHON_CLIENT_PREALLOCATE='false')
            pool=ProcessPoolExecutor(max_workers=env_workers,mp_context=get_context('spawn'),initializer=_worker_init,
                                    initargs=(str(state_path),vars(env.cfg),cfg))
            futures=[pool.submit(_worker_parent,task) for task in tasks]
        finally:
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
        results=(future.result() for future in futures)
    else:
        pool=None
        def serial_results():
            for _,i,scene,rep,chall,win in tasks:
                yield dict(parent=i,payload=_collect_parent(env,label_state,cfg,round_index,i,scene,rep,chall,win),error=None,counts={},attempts={})
        results=serial_results()
    errors=[]
    try:
        with jsonl_gz(directory/'parents.jsonl.gz') as emit_parent,jsonl_gz(directory/'branches.jsonl.gz') as emit_branch:
            for result in results:
                for key,value in result['counts'].items():env.counts[key]=env.counts.get(key,0)+value
                for key,value in result['attempts'].items():env.attempts[key]=env.attempts.get(key,0)+value
                if result['error']:
                    write_json(directory/f"worker_failure_{result['parent']:04d}.json",result);errors.append(result['parent']);continue
                rr,receipt,parent_log,branch_logs,aux=result['payload']
                rows.extend(rr);auxiliary.append(aux);parent_receipts.append(receipt);emit_parent(parent_log)
                for branch in branch_logs:emit_branch(branch)
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
    if errors:raise RuntimeError(f'Environment workers failed for parents {errors}; evidence retained')
    data={name:np.stack([row[name] for row in rows]) for name in rows[0]}
    aux={name:np.stack([row[name] for row in auxiliary]) for name in auxiliary[0]}
    if K.c.digest(state['actor'])!=actor_hash:raise AssertionError('Collector changed its frozen actor')
    save_npz(directory/'data.npz',**data);save_npz(directory/'occupancy.npz',**aux)
    elapsed=monotonic()-started
    train_attempted=sum(env.attempts.get(key,0)-before_attempted.get(key,0) for key in ('train_occupancy','train_prefix_replay','train_branch'))
    write_json(directory/'receipt.json',dict(round=round_index,actor_hash=actor_hash,tail_hash=tail_hash,data_hash=K.c.digest(data),
        parents=parent_receipts,q_valid_fraction=float(data['q_valid'].mean()),known_cdf_fraction=float(data['cdf_known'].mean()),
        q_tail_protocol=cfg.q_tail,risk_scope='future H single control steps; timeout is right censoring',
        sampling='natural uniform ages plus present-observation challenge ages; no outcome selection',
        challenge_fraction=challenge_fraction,continuation_repeats=repeats,unique_parents=len(scenes),
        window_count_per_trajectory=windows,environment_workers=env_workers,
        environment_worker_pids=sorted(set(p['env_pid'] for p in parent_receipts)),collection_wall_seconds=elapsed,
        train_attempted=train_attempted,attempted_steps_per_wall_second=train_attempted/elapsed))
    return K.Batch(data,actor_hash,round_index,tail_hash,aux)
