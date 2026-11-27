"""Six CPU workers, exact quotas and shared persisted scene consumption."""
from dataclasses import asdict
from pathlib import Path
import os
import traceback
import numpy as np
from task_scenarios_v1.environment import TaskRoadEnv, TaskEnvConfig
from task_scenarios_v1.rollout import rollout, training_columns, metrics
from toydrive.storage import save_state, load_state, save_npz, write_json, jsonl_gz
from .protocol import queued_scene

_WORKER = None


def worker_init(settings, barrier, cursor):
    os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='',
                      XLA_PYTHON_CLIENT_PREALLOCATE='false')
    from toydrive.runtime import configure
    global _WORKER
    _WORKER = (TaskRoadEnv(TaskEnvConfig(**settings)), barrier, cursor, configure('cpu'))


def worker_ready():
    env, barrier, cursor, runtime = _WORKER
    barrier.wait(timeout=180)
    return dict(pid=os.getpid(), runtime=runtime, cpu_affinity=sorted(os.sched_getaffinity(0)))


def worker_task(task):
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.collect import key_for
    from toydrive.online_safety import StepJournal, JournaledEnv
    env, barrier, cursor, runtime = _WORKER
    path = Path(task['path']); path.mkdir()
    journal = StepJournal(task['journal'])
    tracked = JournaledEnv(env, journal, task['stop_file'])
    tracked.phase = 'train_task_learning_v1'
    consumed = 0; episodes = []; columns = []
    try:
        state, _ = load_state(task['snapshot']); cfg = Algorithm(**task['algorithm'])
        actor_hash = K.c.digest(state['actor'])
        barrier.wait(timeout=180)
        while consumed < task['quota']:
            # Claim before reset; the receipt is write-ahead evidence of real starts,
            # including failed reset attempts. No outcome-based scene replacement.
            with cursor.get_lock():
                ordinal = int(cursor.value)
                scene = queued_scene(task['scenes'], cfg.seed, ordinal)
                write_json(path / f'claim_{len(episodes):04d}.json',
                           dict(cursor=ordinal, scene=scene['scenario_id'], family=scene['family']))
                cursor.value += 1
            ep = path / f'episode_{len(episodes):04d}'; ep.mkdir()
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, ordinal, 0x455850]))
            explore = rng.random() < task['exploration_fraction']
            throttle = rng.uniform(-.15, .95); steering = 0.
            def act(x, step):
                nonlocal steering
                if explore:
                    steering = .8 * steering + rng.normal(0., .012)
                    return np.clip([steering, throttle + rng.normal(0., .08)], -.96, .96).astype(np.float32)
                return K.act(state, x, cfg, key_for(cfg.seed, 0x41524F, ordinal, step))
            with jsonl_gz(ep / 'transitions.jsonl.gz') as emit:
                trace = rollout(tracked, scene, act,
                    step_cap=min(env.cfg.max_steps, task['quota'] - consumed), emit=emit)
            data, sidecar = training_columns(trace, run_id=task['run_id'],
                episode_ordinal=ordinal, actor_hash=actor_hash,
                behavior='correlated_action_exploration' if explore else 'raw_flow')
            row = dict(metrics(trace), scenario_id=scene['scenario_id'], family=scene['family'],
                difficulty=scene['difficulty'], role=scene['role'], cursor=ordinal,
                episode_id=sidecar['episode_id'], exploration=explore)
            save_npz(ep / 'trajectory.npz', **data)
            write_json(ep / 'metadata.json', dict(sidecar, metrics=row))
            columns.append(data); episodes.append(row); consumed += len(data['x'])
        if consumed != task['quota']:
            raise AssertionError('CPU worker did not meet exact quota')
        journal.finish('COMPLETE')
        return dict(index=task['index'], error=None,
            data={k: np.concatenate([a[k] for a in columns]) for k in columns[0]},
            receipt=dict(pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                runtime=runtime, confirmed_steps=consumed, episodes=episodes))
    except BaseException:
        error = traceback.format_exc()
        write_json(path / 'failure.json', dict(error=error, completed_steps=consumed))
        journal.finish('FAILED')
        return dict(index=task['index'], error=error)
    finally:
        env.close()


def collect(pool, cursor, state, cfg, scenes, directory, round_index, plan, stop_file):
    from toydrive import kernels as K
    from toydrive.online_safety import StepJournal, collection_accounting
    directory.mkdir(parents=True, exist_ok=False)
    snapshot = directory / 'state.npz'
    save_state(snapshot, state, dict(actor_hash=K.c.digest(state['actor'])))
    quota = plan['steps_per_worker']; start = int(cursor.value); tasks = []
    for i in range(6):
        journal = directory / f'journals/task_{i:04d}.json'; StepJournal.register(journal, quota)
        tasks.append(dict(index=i, quota=quota, journal=str(journal),
            path=str(directory / f'worker_{i}'), snapshot=str(snapshot), algorithm=asdict(cfg),
            scenes=scenes, round=round_index, stop_file=str(stop_file),
            run_id=f"task-learning:{cfg.seed}:{plan['manifest_sha256']}",
            exploration_fraction=plan['exploration_fraction']))
    write_json(directory / 'tasks.json', dict(tasks=[dict(index=i, cap=quota,
        journal=f'journals/task_{i:04d}.json') for i in range(6)],
        phase='train_task_learning_v1', maximum_control_steps=6 * quota))
    futures = [pool.submit(worker_task, task) for task in tasks]
    results = [f.result() for f in futures]
    receipts = [r['receipt'] for r in results if r['error'] is None]
    accounting = collection_accounting(directory)
    write_json(directory / 'receipt.json', dict(accounting=accounting, workers=receipts,
        queue_start=start, queue_end=int(cursor.value),
        errors=[r['error'] for r in results if r['error']],
        status='FAILED' if any(r['error'] for r in results) else 'COMPLETE'))
    if any(r['error'] for r in results):
        raise RuntimeError('CPU collection failed; no automatic retry')
    assert accounting['exact'] and accounting['lower'] == 6 * quota
    assert len({r['pid'] for r in receipts}) == 6
    assert all(set(r['cpu_affinity']) <= set(os.sched_getaffinity(0)) for r in receipts)
    episodes = [ep for row in receipts for ep in row['episodes']]
    assert sorted(ep['cursor'] for ep in episodes) == list(range(start, int(cursor.value)))
    return {k: np.concatenate([r['data'][k] for r in results]) for k in results[0]['data']}, episodes
