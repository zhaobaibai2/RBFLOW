"""Fixed 16-round task learning; numerical learner and common solver unchanged."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import argparse
import os
import traceback
import numpy as np
from task_scenarios_v1.environment import TaskEnvConfig, TaskRoadEnv
from task_scenarios_v1.manifest import load_manifest, rows_for_role
from task_scenarios_v1.rollout import rollout, metrics
from toydrive.storage import read, write_json, save_state, load_state, save_npz, seal, verify, jsonl_gz
from .protocol import ROOT, validate_plan, schedule, dev_scenes, coverage, sources, identity
from .collection import worker_init, worker_ready, collect
from .diagnostics import block_evidence, trajectory_evidence


def evaluate(state, cfg, settings, scenes, out, stop_file):
    from toydrive import kernels as K
    from toydrive.collect import key_for
    from toydrive.online_safety import StepJournal, JournaledEnv
    out.mkdir(parents=True, exist_ok=False)
    StepJournal.register(out / 'steps.json', len(scenes) * settings.max_steps)
    journal = StepJournal(out / 'steps.json'); env = TaskRoadEnv(settings)
    tracked = JournaledEnv(env, journal, stop_file); tracked.phase = 'evaluation_dev'
    rows = []; frozen = K.c.digest(state)
    try:
        for i, scene in enumerate(scenes):
            if scene['role'] != 'DEV':
                raise ValueError('Only registered DEV monitoring is authorized')
            ep = out / f'episode_{i:04d}'; ep.mkdir()
            def act(x, step):
                return K.act(state, x, cfg, key_for(cfg.seed, 74019, scene['scene_seed'], step))
            with jsonl_gz(ep / 'transitions.jsonl.gz') as emit:
                trace = rollout(tracked, scene, act, emit=emit)
            evidence = trajectory_evidence(state, cfg, trace, ep)
            row = dict(metrics(trace), scenario_id=scene['scenario_id'], family=scene['family'],
                difficulty=scene['difficulty'], role='DEV', recovery=evidence['recovery'])
            save_npz(ep / 'trajectory.npz', **trace['data'])
            write_json(ep / 'metadata.json', dict(metrics=row, scene=scene))
            rows.append(row)
            write_json(out / 'progress.json', dict(rows=rows, actual_control_steps=env.total_steps))
        assert K.c.digest(state) == frozen
        journal.finish('COMPLETE')
        result = dict(rows=rows, episodes=len(rows), actual_control_steps=env.total_steps,
            actor_hash=K.c.digest(state['actor']), critic_hash=K.critic_hash(state),
            state_hash=frozen, role='DEV', frozen_policy=True)
        write_json(out / 'result.json', result); seal(out)
        return result
    except BaseException:
        journal.finish('FAILED'); raise
    finally:
        env.close()


def fresh_initial(plan, manifest, seed):
    from task_scenarios_v1.initialization import load_initial
    from toydrive.replay_kernels import initialize_replay_state
    from toydrive import kernels as K
    bridges = read(ROOT / plan['source_bridges'])
    state, cfg, old_env, old_obs, provenance = load_initial(ROOT / plan['sources'][str(seed)], bridges[str(seed)])
    if cfg.seed != seed or cfg.max_actor_rms != .03:
        raise ValueError('Registered seed or actor movement cap changed')
    state = initialize_replay_state(state, cfg)
    settings = TaskEnvConfig(max_steps=plan['episode_max_steps'],
        observation_time_scale_steps=old_obs.get('time_normalization_steps', old_env.max_steps),
        **{key: getattr(old_env, key) for key in ('physics_dt', 'decision_repeat', 'lidar_rays',
        'lidar_distance', 'neighbor_slots', 'driving_reward', 'speed_reward', 'success_reward',
        'collision_penalty', 'offroad_penalty')})
    env = TaskRoadEnv(settings)
    try:
        x, _ = env.reset(rows_for_role(manifest, 'TRAIN')[0]); obs = env.obs_contract
    finally:
        env.close()
    if len(x) != cfg.obs_dim or any(obs.get(k) != v for k, v in old_obs.items()):
        raise ValueError('Observation/normalization initialization contract changed')
    progress = dict(round=0, train_steps=0, critic_updates=0, actor_blocks=0,
        scene_cursor=0, episodes=[], coverage=coverage([]),
        initial_state_hash=K.c.digest(state), initial_actor_hash=K.c.digest(state['actor']),
        initial_prior_hash=K.c.digest(state['prior']), source=provenance,
        initialization='registered original warm-start weights; fresh FIFO/optimizers/clocks')
    return state, cfg, settings, obs, progress


def save_boundary(path, state, replay, cfg, settings, obs, progress, plan_identity, group):
    path.mkdir(parents=True, exist_ok=False)
    save_state(path / 'state.npz', state, dict(schema='task-learning-boundary-v1'))
    save_npz(path / 'replay.npz', **replay)
    write_json(path / 'contract.json', dict(schema='task-learning-contract-v1',
        algorithm=asdict(cfg), environment=asdict(settings), observation=obs,
        plan_identity=plan_identity, group=group, sources=sources()))
    write_json(path / 'progress.json', progress); seal(path)


def load_boundary(path, plan_identity, group):
    from toydrive.config import Algorithm
    from toydrive.replay_kernels import validate_replay_state
    from toydrive.transitions import validate_transitions
    path = Path(path); verify(path); contract = read(path / 'contract.json')
    if (contract['schema'] != 'task-learning-contract-v1'
            or contract['plan_identity'] != plan_identity or contract['group'] != group
            or contract['sources'] != sources()):
        raise ValueError('Learning continuation source/plan/group contract mismatch')
    state, meta = load_state(path / 'state.npz')
    if meta.get('schema') != 'task-learning-boundary-v1':
        raise ValueError('Wrong learning checkpoint schema')
    cfg = Algorithm(**contract['algorithm']); settings = TaskEnvConfig(**contract['environment'])
    with np.load(path / 'replay.npz', allow_pickle=False) as data:
        replay = {k: data[k].copy() for k in data.files}
    validate_replay_state(state, cfg); validate_transitions(replay, cfg.obs_dim)
    progress = read(path / 'progress.json'); r = progress['round']
    if (progress['train_steps'] != r * 6144 or progress['critic_updates'] != r * 1536
            or progress['actor_blocks'] != r * 4 or progress['scene_cursor'] != len(progress['episodes'])
            or r not in (4, 8, 12, 16) or len(replay['x']) != progress['train_steps']
            or int(state['replay_updates']) != progress['critic_updates']
            or sum(ep['steps'] for ep in progress['episodes']) != progress['train_steps']
            or sorted(ep['cursor'] for ep in progress['episodes']) != list(range(progress['scene_cursor']))
            or progress['coverage'] != coverage(progress['episodes'])):
        raise ValueError('Restored actual scene consumption or learner clocks disagree')
    return state, replay, cfg, settings, contract['observation'], progress


def update_blocks(state, replay, cfg, plan, group, progress, directory):
    """Interleave critic learning and four independently frozen actor blocks."""
    from toydrive import kernels as K
    from toydrive.replay_kernels import fit_replay_evaluators, build_target_from_states
    from toydrive.transitions import sample_replay_states
    from toydrive.common_endpoint_mstep import propose
    effects = []
    for updates in schedule(plan):
        block = progress['actor_blocks']; bd = directory / f'block_{block:04d}'; bd.mkdir()
        state, logs = fit_replay_evaluators(state, replay, cfg, updates=updates,
            batch_size=plan['batch_size'], next_actions=4)
        if len(logs) != updates: raise AssertionError('Critic chunk incomplete')
        progress['critic_updates'] += updates
        x, selected = sample_replay_states(replay, cfg.parents,
            np.random.SeedSequence([cfg.seed, block, 0x535441]))
        tc = build_target_from_states(state, x, cfg, 'no_risk_cfm', block)
        td = build_target_from_states(state, x, cfg, 'mean_risk_cfm', block)
        target = tc if group == 'C' else td
        save_npz(bd / 'target.npz', **target.arrays)
        reference = state; frozen = K.critic_hash(state)
        state, alogs, receipt = propose(state, target, cfg,
            steps=plan['actor_inner_steps'], backend='jax_cached')
        assert K.critic_hash(state) == frozen
        effects.append(block_evidence(reference, state, tc, td, cfg, bd))
        progress['actor_blocks'] += 1
        save_npz(bd / 'learner.npz', critic=logs, actor=alogs)
        write_json(bd / 'receipt.json', dict(block=block, optimizer=receipt, selected=selected,
            critic_updates=progress['critic_updates'], actor_blocks=progress['actor_blocks'],
            target_hash=target.array_hash, reference_actor_hash=target.actor_hash,
            frozen_critic_hash=frozen))
        print(f'{cfg.seed}/{group} block={block + 1} critic={progress["critic_updates"]}', flush=True)
    return state, effects


def run(a):
    from toydrive.runtime import configure
    runtime = configure('cuda')
    from toydrive import kernels as K
    from toydrive.replay_kernels import validate_replay_state
    from toydrive.transitions import append_transition_replay, replay_summary
    from toydrive.online_safety import install_termination_handler
    install_termination_handler()
    plan = validate_plan(read(a.plan)); manifest = load_manifest(ROOT / plan['manifest'])
    plan_identity = identity(plan, manifest)
    plan = dict(plan, manifest_sha256=manifest['manifest_sha256'])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False); pool = None
    write_json(out / 'registration.json', dict(plan=plan, plan_identity=plan_identity,
        seed=a.seed, group=a.group, runtime=runtime, sources=sources(), automatic_retry=False))
    try:
        if a.group == 'initial':
            state, cfg, settings, obs, progress = fresh_initial(plan, manifest, a.seed)
            save_state(out / 'initial_state.npz', state, dict(schema='task-learning-initial-v1'))
            write_json(out / 'initial_contract.json', dict(algorithm=asdict(cfg), environment=asdict(settings),
                observation=obs, progress=progress, sources=sources(), plan_identity=plan_identity))
            evaluation = evaluate(state, cfg, settings, dev_scenes(manifest), out / 'dev_initial', out / 'STOP')
            write_json(out / 'result.json', dict(status='INITIAL_DEV_COMPLETE', seed=a.seed,
                progress=progress, evaluation=evaluation)); seal(out)
            return
        if a.resume:
            state, replay, cfg, settings, obs, progress = load_boundary(a.resume, plan_identity, a.group)
        else:
            initial = Path(a.initial); verify(initial)
            contract = read(initial / 'initial_contract.json')
            if contract['sources'] != sources() or contract['plan_identity'] != plan_identity:
                raise ValueError('Shared initialization contract changed')
            from toydrive.config import Algorithm
            state, meta = load_state(initial / 'initial_state.npz')
            if meta.get('schema') != 'task-learning-initial-v1':
                raise ValueError('Not a registered shared initialization')
            cfg = Algorithm(**contract['algorithm']); settings = TaskEnvConfig(**contract['environment'])
            obs = contract['observation']; progress = contract['progress']; replay = None
            validate_replay_state(state, cfg)
            if K.c.digest(state) != progress['initial_state_hash']:
                raise ValueError('Shared initialization parameters changed')
        if cfg.seed != a.seed:
            raise ValueError('Seed mismatch')
        write_json(out / 'initialization.json', progress)
        ctx = get_context('spawn'); barrier = ctx.Barrier(6)
        cursor = ctx.Value('q', progress['scene_cursor'])
        keys = ('JAX_PLATFORMS', 'CUDA_VISIBLE_DEVICES', 'XLA_PYTHON_CLIENT_PREALLOCATE')
        previous = {k: os.environ.get(k) for k in keys}
        try:
            os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', XLA_PYTHON_CLIENT_PREALLOCATE='false')
            pool = ProcessPoolExecutor(max_workers=6, mp_context=ctx, initializer=worker_init,
                initargs=(asdict(settings), barrier, cursor))
            startup = [pool.submit(worker_ready) for _ in range(6)]
        finally:
            for k, value in previous.items():
                if value is None: os.environ.pop(k, None)
                else: os.environ[k] = value
        ready = [f.result() for f in startup]; assert len({r['pid'] for r in ready}) == 6
        write_json(out / 'workers.json', dict(workers=ready))
        monitors = progress.get('monitors', []); effects = progress.get('risk_effects', [])
        while progress['round'] < plan['rounds']:
            r = progress['round']; rd = out / 'updates' / f'{r:04d}'
            data, episodes = collect(pool, cursor, state, cfg, rows_for_role(manifest, 'TRAIN'),
                rd / 'collection', r, plan, out / 'STOP')
            replay = append_transition_replay(replay, data, plan['replay_capacity'])
            progress['episodes'].extend(episodes)
            progress['scene_cursor'] = int(cursor.value)
            progress['coverage'] = coverage(progress['episodes'])
            progress['train_steps'] += len(data['x'])
            state, round_effects = update_blocks(state, replay, cfg, plan, a.group, progress, rd)
            effects.extend(round_effects)
            progress['risk_effects'] = effects
            progress['round'] += 1
            write_json(rd / 'receipt.json', dict(round=progress['round'],
                replay=replay_summary(replay), coverage=progress['coverage'], scene_cursor=progress['scene_cursor']))
            if progress['round'] in plan['milestones']:
                boundary = out / 'checkpoints' / f'{progress["round"]:04d}'
                monitor = evaluate(state, cfg, settings, dev_scenes(manifest),
                    out / 'dev' / f'{progress["round"]:04d}', out / 'STOP')
                monitors.append(dict(round=progress['round'], train_steps=progress['train_steps'], **monitor))
                progress['monitors'] = monitors
                # A complete continuation boundary includes its frozen DEV
                # receipt. Resuming does not silently skip or duplicate a monitor.
                save_boundary(boundary, state, replay, cfg, settings, obs, progress, plan_identity, a.group)
                write_json(out / 'learning_curve.json', dict(monitors=monitors))
            write_json(out / 'progress.json', progress)
        pool.shutdown(wait=True); pool = None
        write_json(out / 'result.json', dict(status='TASK_LEARNING_COMPLETE', seed=a.seed, group=a.group,
            progress=progress, monitors=monitors, risk_effects=effects,
            evaluation_steps=sum(row['actual_control_steps'] for row in monitors),
            final_state_hash=K.c.digest(state), final_checkpoint=str(boundary), test_id_used=False, ood_used=False))
        seal(out)
    except BaseException:
        (out / 'STOP').touch()
        write_json(out / 'failure.json', dict(error=traceback.format_exc(), automatic_retry=False))
        raise
    finally:
        if pool is not None: pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--plan', required=True)
    p.add_argument('--out', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--group', choices=('initial', 'C', 'D'), required=True)
    p.add_argument('--initial'); p.add_argument('--resume')
    args = p.parse_args()
    if args.group != 'initial' and not (args.initial or args.resume):
        p.error('Learning requires a sealed shared initialization or continuation')
    run(args)
