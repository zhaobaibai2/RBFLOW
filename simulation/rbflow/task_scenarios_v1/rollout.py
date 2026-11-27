"""New-scene rollout and TRAIN bridge; no automatic training or evaluation."""
from __future__ import annotations
import numpy as np
from .manifest import digest, validate_scene


def rollout(env,scene,action_fn,*,step_cap=None,before_step=None,after_step=None,emit=None):
    """action_fn(observation, local_step) supplies the unmodified ego action.

    Optional callbacks implement external write-ahead accounting. Collection
    truncation does not imply safety in unobserved future intervals.
    """
    validate_scene(scene)
    limit=env.cfg.max_steps if step_cap is None else step_cap
    if type(limit) is not int or not 1<=limit<=env.cfg.max_steps:
        raise ValueError('Invalid per-episode collection cap')
    x,_=env.reset(scene)
    data={k:[] for k in ('x','action','next_x','reward','terminated','truncated')}
    infos=[]; frames=[env.frame()]; terminal=truncated=False
    for i in range(limit):
        a=np.asarray(action_fn(x.copy(),i),np.float32)
        if before_step: before_step()
        nx,reward,terminal,truncated,info=env.step(a)
        if after_step: after_step()
        for k,v in dict(x=x.copy(),action=a.copy(),next_x=nx.copy(),reward=reward,
                        terminated=terminal,truncated=truncated).items(): data[k].append(v)
        frame=env.frame(); infos.append(info); frames.append(frame)
        if emit:
            emit(dict(step=i,x=x.tolist(),action=a.tolist(),next_x=nx.tolist(),
                      reward=reward,terminated=terminal,truncated=truncated,
                      info=info,frame=frame))
        x=nx
        if terminal or truncated: break
    collector_truncated=not (terminal or truncated)
    return dict(scene=scene,data={k:np.asarray(v) for k,v in data.items()},
        infos=infos,frames=frames,geometry=env.geometry(),
        observation_contract=env.obs_contract,collector_truncated=collector_truncated,
        terminated=bool(terminal),truncated=bool(truncated or collector_truncated))


def metrics(trace):
    infos=trace['infos']; last=infos[-1]
    collision=any(i['collision'] for i in infos)
    offroad=any(i['out_of_road'] for i in infos)
    unsafe=collision or offroad
    success=bool(last['arrive_dest'])
    return dict(success=success,safe_success=success and not unsafe,
        collision=collision,offroad=offroad,unsafe=unsafe,
        timeout=bool(last['timeout']),collector_truncated=trace['collector_truncated'],
        route_completion=float(last['route_completion']),
        net_route_completion=float(last['net_route_completion']),
        mean_speed_mps=float(np.mean([i['speed_mps'] for i in infos])),
        brake_fraction=float(np.mean(trace['data']['action'][:,1]<0.)),
        return_sum=float(trace['data']['reward'].sum()),steps=len(infos))


def training_columns(trace,*,run_id,episode_ordinal,actor_hash,behavior='raw'):
    """Reuse the learner's real transition schema without changing old enums.

    Full new scene identities stay in the returned sidecar, not in the legacy
    four-family diagnostic column. There is no relabelling to a legacy family.
    """
    from toydrive.transitions import transition_columns
    if trace['scene']['role']!='TRAIN':
        raise ValueError('DEV/TEST_ID/TEST_OOD must never enter training replay')
    if not isinstance(run_id,str) or not run_id or type(episode_ordinal) is not int or episode_ordinal<0:
        raise ValueError('Unique run identity and nonnegative episode ordinal required')
    uid=digest(dict(run=run_id,episode=episode_ordinal,scene=trace['scene']['scenario_id']))
    columns=transition_columns(trace['data'],trace['infos'],episode_id=uid,
        actor_hash=actor_hash,behavior=behavior,phase='train_task_scenarios_v1',
        collector_truncated=trace['collector_truncated'])
    sidecar=dict(episode_id=uid,scenario=trace['scene'],
        observation_contract=trace['observation_contract'],
        scenario_namespace='task_scenarios_v1',
        event_semantics='collision OR offroad; timeout is censored, not an accident',
        legacy_family_column_omitted=True,legacy_scene_seed_column_omitted=True)
    return columns,sidecar
