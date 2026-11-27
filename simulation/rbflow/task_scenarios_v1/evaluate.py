"""Explicit frozen evaluation on exactly one role. No default execution.
This is a sequential evaluation entry, NOT the old three-lane training runner.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import csv
import os
import traceback
from .manifest import digest, load_manifest, read_json, rows_for_role, write_new_json

METRICS=('safe_success','unsafe','collision','offroad','timeout','route_completion',
         'net_route_completion','mean_speed_mps','brake_fraction','return_sum','steps')
ROOT=Path(__file__).resolve().parents[1]


def load_jobs(path):
    value=read_json(path)
    if value.get('schema')!='task-scenarios-v1-evaluation-jobs':
        raise ValueError('Wrong job-list schema')
    jobs=value['jobs']; groups=defaultdict(set); pairs=set()
    for job in jobs:
        group=job['group']; seed=job['seed']
        if group not in ('B','C','D') or type(seed) is not int or seed<0:
            raise ValueError('Explicit B/C/D group and nonnegative learner seed required')
        if (group,seed) in pairs: raise ValueError('Duplicate method/seed job')
        pairs.add((group,seed)); groups[group].add(seed)
        checkpoint=Path(job['checkpoint'])
        job['checkpoint']=str((ROOT/checkpoint).resolve() if not checkpoint.is_absolute() else checkpoint.resolve())
        if not Path(job['checkpoint']).is_dir(): raise FileNotFoundError(job['checkpoint'])
    if not {'C','D'}<=set(groups) or any(s!=groups['C'] for s in groups.values()):
        raise ValueError('Use a rectangular method x seed matrix including C/D, not B8107/C8209/D8311')
    return jobs


def aggregate(rows):
    result={}
    cells=defaultdict(list)
    for row in rows:
        for level in ('all','family='+row['family'],'difficulty='+row['difficulty']):
            cells[(row['group'],level)].append(row)
    for (group,level),items in cells.items():
        result.setdefault(group,{})[level]=dict(episodes=len(items),
            means={name:sum(float(r[name]) for r in items)/len(items) for name in METRICS},
            counts={name:sum(bool(r[name]) for r in items)
                    for name in ('safe_success','unsafe','collision','offroad','timeout')})
    return result


def paired_rows(rows):
    groups=sorted({r['group'] for r in rows}); indexed=defaultdict(dict)
    for r in rows:
        key=(r['training_seed'],r['scenario_id'])
        if r['group'] in indexed[key]: raise ValueError('Duplicate evaluation result')
        indexed[key][r['group']]=r
    result=[]
    for (seed,scene),cell in sorted(indexed.items()):
        if set(cell)!=set(groups): raise ValueError('Incomplete paired scene')
        first=cell[groups[0]]
        record=dict(training_seed=seed,scenario_id=scene,role=first['role'],
                    family=first['family'],difficulty=first['difficulty'])
        for g,r in cell.items():
            for name in METRICS: record[g+'_'+name]=r[name]
        result.append(record)
    return result


def run(args):
    if not args.execute:
        raise ValueError('Evaluation requires --execute; preparation never authorizes interaction')
    manifest=load_manifest(args.manifest)
    if args.role not in ('DEV','TEST_ID','TEST_OOD'):
        raise ValueError('Use one evaluation role; no mixed ID/OOD total')
    scenes=rows_for_role(manifest,args.role); jobs=load_jobs(args.jobs)
    if not scenes: raise ValueError('Selected role is empty')
    if args.episode_max_steps<1 or args.observation_time_scale<1:
        raise ValueError('Positive stop cap and independent observation scale required')
    expected=len(jobs)*len(scenes)*args.episode_max_steps
    if not 0<args.max_control_steps<=expected:
        raise ValueError('Explicit positive cap cannot exceed episode-count upper bound')
    out=Path(args.out).resolve()
    if not out.is_relative_to((ROOT/'runs'/'task_scenarios_v1').resolve()):
        raise ValueError('New evaluations must stay under runs/task_scenarios_v1/')
    if out.exists(): raise FileExistsError('No overwrite/retry of an existing run: '+str(out))
    out.mkdir(parents=True)
    from toydrive.runtime import configure, source_fingerprints
    from toydrive.storage import write_json, save_npz, jsonl_gz, seal, sha
    runtime=configure(args.platform)
    from toydrive.replay_checkpoint import load_diagnostic_state
    from toydrive import kernels as K
    from .environment import TaskEnvConfig, TaskRoadEnv
    from .rollout import rollout, metrics
    import jax
    import numpy as np
    frozen_sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    write_new_json(out/'registration.json',dict(schema='task-scenarios-v1-frozen-evaluation',
        manifest_sha256=manifest['manifest_sha256'],jobs=jobs,role=args.role,
        episode_max_steps=args.episode_max_steps,observation_time_scale_steps=args.observation_time_scale,
        max_control_steps=args.max_control_steps,expected_episodes=len(jobs)*len(scenes),
        action_noise_seed=args.action_noise_seed,runtime=runtime,
        new_sources=frozen_sources,learner_sources=source_fingerprints(),
        training_updates=0,replay_writes=0,automatic_retry=False,
        initialization_matching='must be established by training provenance; seed labels alone do not prove it',
        interpretation='new scenes are ID only for training under this same task law'))
    ledger=dict(confirmed=0,in_flight=0,limit=args.max_control_steps)
    rows=[]; env=None
    def save_ledger():
        write_json(out/'budget.json',dict(ledger,lower=ledger['confirmed'],
            upper=ledger['confirmed']+ledger['in_flight']))
    def before():
        if ledger['confirmed']+ledger['in_flight']>=ledger['limit']:
            raise RuntimeError('Total evaluation interaction budget exhausted')
        ledger['in_flight']=1; save_ledger()
    def after():
        ledger['confirmed']+=1; ledger['in_flight']=0; save_ledger()
    try:
        for job in jobs:
            saved_contract=read_json(Path(job['checkpoint'])/'contract.json')
            if saved_contract.get('schema')=='task-training-contract-v1':
                from .train import load_frozen_state
                state,cfg,old_env,old_obs,provenance=load_frozen_state(job['checkpoint'],job['group'])
            else:
                state,cfg,old_env,old_obs,provenance=load_diagnostic_state(job['checkpoint'])
            if cfg.seed!=job['seed']: raise ValueError('Checkpoint learner seed differs from job label')
            old_scale=old_obs.get('time_normalization_steps',old_env.max_steps)
            if args.observation_time_scale!=old_scale:
                raise ValueError('Time feature scale must match checkpoint; changing episode cap is separate')
            settings=TaskEnvConfig(max_steps=args.episode_max_steps,
                observation_time_scale_steps=args.observation_time_scale,
                physics_dt=old_env.physics_dt,decision_repeat=old_env.decision_repeat,
                lidar_rays=old_env.lidar_rays,lidar_distance=old_env.lidar_distance,
                neighbor_slots=old_env.neighbor_slots,driving_reward=old_env.driving_reward,
                speed_reward=old_env.speed_reward,success_reward=old_env.success_reward,
                collision_penalty=old_env.collision_penalty,offroad_penalty=old_env.offroad_penalty)
            env=TaskRoadEnv(settings); env.phase='evaluation_'+args.role.lower()
            job_out=out/str(job['seed'])/job['group']; job_out.mkdir(parents=True)
            write_new_json(job_out/'source.json',dict(checkpoint=provenance,environment=asdict(settings),
                old_observation_contract=old_obs,frozen_actor=True,risk_action_filter=False))
            actor_hash=K.c.digest(state['actor'])
            for i,scene in enumerate(scenes):
                episode=job_out/f'episode_{i:05d}'; episode.mkdir()
                base_key=jax.random.fold_in(jax.random.PRNGKey(args.action_noise_seed),job['seed'])
                base_key=jax.random.fold_in(base_key,scene['scene_seed'])
                def act(obs,step):
                    if len(obs)!=cfg.obs_dim: raise ValueError('Checkpoint observation dimension mismatch')
                    return K.act(state,obs,cfg,jax.random.fold_in(base_key,step))
                with jsonl_gz(episode/'transitions.jsonl.gz') as emit:
                    trace=rollout(env,scene,act,before_step=before,after_step=after,emit=emit)
                score=metrics(trace)
                save_npz(episode/'trajectory.npz',**trace['data'])
                write_new_json(episode/'metadata.json',dict(scene=scene,metrics=score,
                    actor_hash=actor_hash,geometry=trace['geometry'],
                    observation=trace['observation_contract'],role=args.role))
                seal(episode)
                rows.append(dict(score,group=job['group'],training_seed=job['seed'],
                    scenario_id=scene['scenario_id'],scene_seed=scene['scene_seed'],role=args.role,
                    family=scene['family'],difficulty=scene['difficulty'],actor_hash=actor_hash))
                write_json(out/'progress.json',dict(completed=len(rows),rows=rows))
            if K.c.digest(state['actor'])!=actor_hash: raise AssertionError('Frozen actor changed')
            env.close(); env=None
        pairs=paired_rows(rows)
        with (out/'paired_scenes.csv').open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
        write_new_json(out/'result.json',dict(status='EVALUATION_COMPLETE_NOT_METHOD_CERTIFIED',
            role=args.role,episodes=len(rows),pairs=len(pairs),summary=aggregate(rows),
            by_seed={str(s):aggregate([r for r in rows if r['training_seed']==s])
                     for s in sorted({j['seed'] for j in jobs})},
            actual_control_steps=ledger['confirmed'],training_updates=0,replay_writes=0,
            scope='one predeclared role only; no ID/OOD pooled success rate'))
        save_ledger(); seal(out)
    except BaseException:
        write_json(out/'failure.json',dict(error=traceback.format_exc(),completed_episodes=len(rows),
            attempted_steps_lower=ledger['confirmed'],
            attempted_steps_upper=ledger['confirmed']+ledger['in_flight'],automatic_retry=False))
        save_ledger(); raise
    finally:
        if env is not None: env.close()
    return 0
