"""Process-isolated ordinary-policy transitions with true terminal masks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import os
import hashlib
import traceback
import numpy as np
import jax.numpy as jnp
from . import kernels as K
from . import collect as C
from .storage import save_state,save_npz,write_json,jsonl_gz
from .transitions import transition_columns, REPLAY_PROTOCOL
from .replay_schedule import exploration_indices, exploration_receipt
from .online_safety import StepJournal, JournaledEnv, collection_accounting


def _one(task):
    journal_path = task[8] if len(task) == 9 else None
    task = task[:8]
    if len(task) == 7:
        scene,index,round_index,explore,phase,max_steps,collection_id=task
        policy_version=None
    else:
        scene,index,round_index,explore,phase,max_steps,collection_id,policy_version=task
    env,state,cfg=C._WORKER
    journal = StepJournal(journal_path) if journal_path else None
    if journal is not None:
        env = JournaledEnv(env, journal, Path(journal_path).parent.parent / 'STOP')
    before=dict(env.attempts);completed=dict(env.counts)
    try:
        env.phase=phase;obs,_=(env.reset(scene) if 'kind' in scene else env.reset(int(scene['seed']),scene['family']))
        xs=[];actions=[];rewards=[];next_x=[];events=[];infos=[];frames=[env.frame()]
        terminals=[];truncations=[]
        rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,round_index,index,0x455850]))
        # Disclosed open-loop exploration; no route controller or teacher.
        throttle=rng.uniform(-.15,.95);steer=0.
        start=__import__('time').monotonic();initial=env.geometry()
        term=trunc=False
        for step in range(min(env.cfg.max_steps,max_steps)):
            if explore:
                steer=.8*steer+rng.normal(0.,.012)
                action=np.array([steer,throttle+rng.normal(0.,.08)],np.float32).clip(-.96,.96)
            else:action=K.act(state,obs,cfg,C.key_for(cfg.seed,0x41524F,round_index,scene['seed'],step))
            xs.append(obs.copy());actions.append(action)
            obs,reward,term,trunc,info=env.step(action)
            next_x.append(obs.copy());rewards.append(reward);events.append(info['unsafe'])
            terminals.append(bool(term));truncations.append(bool(trunc));infos.append(info);frames.append(env.frame())
            if term or trunc:break
        if not xs:raise ValueError('An ordinary rollout must contain at least one transition')
        if not (term or trunc):
            trunc=True;truncations[-1]=True;info=dict(info,collector_truncated=True)
            infos[-1]=info
        if trunc and not term and cfg.q_tail!='frozen_bootstrap':
            raise ValueError('Ordinary collection requires explicit frozen_bootstrap for censored returns')
        tail=0.
        if trunc and not term:
            aa=np.stack([K.act(state,obs,cfg,C.key_for(cfg.seed,0x415441,round_index,index,s)) for s in range(4)])
            tail=float(np.asarray(K.c.q_score(state['q'],jnp.broadcast_to(jnp.asarray(obs),(4,cfg.obs_dim)),jnp.asarray(aa))).mean())
        returns=[];value=tail
        for reward in reversed(rewards):value=reward+cfg.gamma*value;returns.append(value)
        safe_success=bool(info.get('arrive_dest',False)) and not any(events)
        family_code = ({'clear': 0, 'brake': 1, 'cut_in': 2, 'dense': 3,
                        'occlusion': 4, 'merge': 5}[scene['kind']]
                       if 'kind' in scene else
                       ('clear','static','dynamic','mixed').index(scene['family']))
        data=dict(x=np.asarray(xs),action=np.asarray(actions),next_x=np.asarray(next_x),
                  returns=np.asarray(returns[::-1],np.float32),reward=np.asarray(rewards,np.float32),
                  terminated=np.asarray(terminals,np.float32),truncated=np.asarray(truncations,np.float32),
                  success=np.full(len(xs),safe_success,bool),
                  episode_return=np.full(len(xs),sum(rewards),np.float32),
                  family=np.full(len(xs), family_code, np.int32))
        actor_hash=K.c.digest(state['actor'])
        behavior_version=policy_version or actor_hash
        behavior='correlated_action_exploration' if explore else 'raw_flow'
        # Identity must not depend on output path: boundary resume and paired
        # arms retain the same trajectory-bootstrap assignment.
        episode_id=hashlib.sha256(repr((cfg.seed,round_index,index,scene['seed'],
            scene['family'],phase,behavior_version,bool(explore))).encode()).hexdigest()
        data.update(transition_columns(data,infos,episode_id=episode_id,actor_hash=behavior_version,
            behavior=behavior,phase=phase,collector_truncated=bool(info.get('collector_truncated',False)),
            scene_seed=int(scene['seed'])))
        # Keep the historical archive name as a checked alias in returned data.
        data['events']=data['event'].copy()
        meta=dict(scene=scene,index=index,actor_hash=actor_hash,policy_identity=behavior_version,
                  episode_id=episode_id,collection_id=collection_id,data_role=str(data['data_role'][0]),
                  source_phase=phase,replay_protocol=REPLAY_PROTOCOL,
                  transition_risk_supervision_eligible=phase.startswith('train_'),
                  behavior='correlated_action_exploration' if explore else 'raw_flow',
                  risk_supervision_eligible=not explore,terminated=term,truncated=trunc,
                  q_tail_protocol=cfg.q_tail,frozen_q_tail=tail,episode_return=sum(rewards),
                  safe_success=safe_success,steps=len(xs),event_count=sum(events),last_info=info,geometry=initial,
                  pid=os.getpid(),started_monotonic=start,finished_monotonic=__import__('time').monotonic())
        payload=dict(data=data,meta=meta,events=events,infos=infos,frames=frames);error=None
    except BaseException:payload=None;error=traceback.format_exc()
    if journal is not None:
        journal.finish('FAILED' if error else 'COMPLETE')
    return dict(index=index,payload=payload,error=error,
        attempted={k:v-before.get(k,0) for k,v in env.attempts.items()},
        completed={k:v-completed.get(k,0) for k,v in env.counts.items()})


def collect_rollouts(env,state,cfg,scenes,directory,round_index,workers=6,exploration_fraction=.5,
                     phase='train_foundation',step_quota=None,*,exploration_assignment='legacy_floor',
                     policy_version=None):
    if not scenes or workers<1 or not 0<=exploration_fraction<=1:
        raise ValueError('Invalid ordinary collection request')
    if step_quota is not None and (type(step_quota) is not int or step_quota<1):
        raise ValueError('Positive integer step quota required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    maximum=len(scenes)*env.cfg.max_steps if step_quota is None else step_quota
    if env.budget is not None and env.total_steps+maximum>env.budget:raise RuntimeError('Rollout budget exhausted')
    snapshot=directory/'worker_state.npz';save_state(snapshot,state,dict(actor_hash=K.c.digest(state['actor'])))
    quotas=[env.cfg.max_steps]*len(scenes)
    if step_quota is not None:
        quotas=[min(env.cfg.max_steps,max(0,step_quota-i*env.cfg.max_steps)) for i in range(len(scenes))]
    active=[i for i,q in enumerate(quotas) if q>0]
    # Randomize episode assignment rather than tying exploration to the first
    # families in an ordered batch. The assignment stream is independent of Risk.
    exploration=exploration_indices(active,exploration_fraction,cfg.seed,round_index,exploration_assignment)
    collection_id=hashlib.sha256(str(directory.resolve()).encode()).hexdigest()
    tasks=[(scene,i,round_index,i in exploration,phase,quotas[i],collection_id,policy_version)
           for i,scene in enumerate(scenes) if quotas[i]>0]
    tracked = policy_version is not None
    if tracked:
        rows = []
        for task in tasks:
            name = f'journals/task_{task[1]:04d}.json'
            StepJournal.register(directory / name, task[5])
            rows.append(dict(index=task[1], cap=task[5], journal=name))
        write_json(directory / 'tasks.json', dict(tasks=rows, phase=phase,
            maximum_control_steps=sum(row['cap'] for row in rows)))
        tasks = [task + (str(directory / row['journal']),) for task, row in zip(tasks, rows)]
    previous={k:os.environ.get(k) for k in ('JAX_PLATFORMS','CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE')}
    pool = None; futures = []; pairs = []; errors = []; spawned_workers = []
    failure = None; cleanup_errors = []; received = []
    try:
        try:
            os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',XLA_PYTHON_CLIENT_PREALLOCATE='false')
            pool=ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                  initializer=C._worker_init,initargs=(str(snapshot),vars(env.cfg),cfg))
            for task in tasks:
                futures.append(pool.submit(_one, task))
        finally:
            for k,v in previous.items():
                if v is None:os.environ.pop(k,None)
                else:os.environ[k]=v
        for future in as_completed(futures):
            result=future.result(); received.append(result)
            if result['error']:
                write_json(directory/f"failure_{result['index']:04d}.json",result)
                errors.append(result['index'])
                raise RuntimeError(f"Rollout task {result['index']} failed; original traceback retained")
            p=result['payload'];ep=directory/f"episode_{result['index']:04d}";ep.mkdir()
            save_npz(ep/'trajectory.npz',**p['data'])
            write_json(ep/'metadata.json',p['meta'])
            with jsonl_gz(ep/'transitions.jsonl.gz') as emit:
                for info,frame in zip(p['infos'],p['frames'][1:]):emit(dict(info=info,frame=frame))
            pairs.append((result['index'], p['data'], p['meta']))
    except BaseException:
        failure = traceback.format_exc()
        raise
    finally:
        if failure:
            (directory / 'STOP').touch()
            for future in futures:
                future.cancel()
        if pool is not None:
            # A worker can exit before affinity is queried. Preserve the
            # failure rather than masking it with ProcessLookupError.
            for pid in sorted((getattr(pool, '_processes', None) or {})):
                try:
                    spawned_workers.append(dict(pid=pid,cpu_affinity=sorted(os.sched_getaffinity(pid))))
                except OSError as exc:
                    spawned_workers.append(dict(pid=pid,cpu_affinity=None,error=repr(exc)))
            try:
                pool.shutdown(wait=True,cancel_futures=True)
            except Exception:
                cleanup_errors.append(traceback.format_exc())
        pairs.sort(key=lambda item: item[0])
        metadata = [item[2] for item in pairs]
        if tracked:
            accounting = collection_accounting(directory)
            for phase_name, count in accounting['attempts_by_phase'].items():
                env.attempts[phase_name] = env.attempts.get(phase_name, 0) + count
            for phase_name, count in accounting['completed_by_phase'].items():
                env.counts[phase_name] = env.counts.get(phase_name, 0) + count
        else:
            for result in received:
                for k,v in result['attempted'].items():env.attempts[k]=env.attempts.get(k,0)+v
                for k,v in result['completed'].items():env.counts[k]=env.counts.get(k,0)+v
            lo = sum(sum(row['attempted'].values()) for row in received)
            exact = len(received) == len(tasks)
            accounting = dict(lower=lo,upper=lo if exact else maximum,exact=exact)
        receipt = dict(episodes=metadata,errors=errors,actor_hash=K.c.digest(state['actor']),
            policy_identity=policy_version or K.c.digest(state['actor']),
            exploration=exploration_receipt(metadata,exploration_fraction,exploration_assignment),
            environment_workers=workers,active_tasks=len(tasks),
            environment_worker_pids=sorted({m['pid'] for m in metadata}),
            spawned_environment_workers=spawned_workers, accounting=accounting,
            attempted=accounting['lower'], attempted_upper=accounting['upper'],
            status='FAILED' if failure or cleanup_errors or not accounting['exact'] else 'COMPLETE',
            failure=failure,cleanup_errors=cleanup_errors,
            risk_labels='Observed one-step events; follow-up remains policy-conditioned')
        try:
            write_json(directory/'receipt.json',receipt)
        except Exception:
            if not failure:
                raise
            traceback.print_exc()
    if cleanup_errors or not accounting['exact']:
        raise RuntimeError('Collection cleanup/accounting incomplete; see receipt.json')
    arrays=[item[1] for item in pairs]
    if not arrays:
        raise RuntimeError('Collection returned no complete trajectories')
    return {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]},metadata
