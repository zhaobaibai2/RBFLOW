"""Registered scheduling, global scene queue, coverage and budget contracts."""
from pathlib import Path
import numpy as np
from task_scenarios_v1.manifest import FAMILIES, digest, rows_for_role
from toydrive.storage import sha

ROOT = Path(__file__).resolve().parents[1]
TOTAL_CAP = 1264824


def validate_plan(plan):
    expected = dict(schema='task-learning-v1-plan', groups=['C', 'D'],
        seeds=[8107, 8209, 8311], rounds=16, steps_per_worker=1024,
        episode_max_steps=1000, critic_updates_per_round=1536,
        critic_updates_per_actor=384, actor_inner_steps=256,
        milestones=[4, 8, 12, 16], dev_per_family=5,
        maximum_control_attempts=TOTAL_CAP, exploration_fraction=.25)
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError('Fixed learning registration mismatch: ' + key)
    if plan['replay_capacity'] < 98304:
        raise ValueError('First-stage replay must retain the full training budget')
    return plan


def schedule(plan):
    """Each entry is a distinct critic chunk followed by a newly frozen target."""
    total = plan['critic_updates_per_round']
    chunk = plan['critic_updates_per_actor']
    if total != 6 * plan['steps_per_worker'] // 4 or total % chunk:
        raise ValueError('Invalid new-transition/critic/actor cadence')
    return tuple(chunk for _ in range(total // chunk))


def dev_scenes(manifest, count=5):
    rows = rows_for_role(manifest, 'DEV')
    groups = {f: [r for r in rows if r['family'] == f] for f in FAMILIES}
    if any(len(group) < count for group in groups.values()):
        raise ValueError('Insufficient fixed DEV scenes')
    return [groups[f][i] for i in range(count) for f in FAMILIES]


def queue_order(scenes, seed, cycle):
    """Balanced shuffled strata; one global pass before any scene repeats.

    Allocation uses a process-shared lock. Methods may consume different counts
    after early ends, but share this outcome-independent sampling protocol.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, cycle, 0x515545]))
    groups = [[i for i, row in enumerate(scenes) if row['family'] == f] for f in FAMILIES]
    for group in groups:
        rng.shuffle(group)
    if len({len(g) for g in groups}) != 1 or not groups[0]:
        raise ValueError('Queue requires equal nonempty family strata')
    order = []
    for j in range(len(groups[0])):
        for family_index in rng.permutation(len(groups)):
            order.append(groups[family_index][j])
    return order


def queued_scene(scenes, seed, cursor):
    if type(cursor) is not int or cursor < 0:
        raise ValueError('Invalid actual-consumption cursor')
    cycle, offset = divmod(cursor, len(scenes))
    return scenes[queue_order(scenes, seed, cycle)[offset]]


def coverage(episodes):
    return {family: dict(starts=len(rows),
        unique_scenes=len({r['scenario_id'] for r in rows}),
        complete_ends=sum(not r['collector_truncated'] for r in rows),
        collector_truncated=sum(r['collector_truncated'] for r in rows),
        safe_success=sum(r['safe_success'] for r in rows),
        unsafe=sum(r['unsafe'] for r in rows),
        timeout=sum(r['timeout'] for r in rows))
        for family in FAMILIES for rows in [[r for r in episodes if r['family'] == family]]}


def sources():
    from task_scenarios_v1.train import sources as smoke_sources
    return dict(base=smoke_sources(), learning={p.name: sha(p)
        for p in Path(__file__).parent.glob('*.py')}, launcher={name: sha(ROOT / 'scripts' / name)
        for name in ('run_task_learning.py', 'run_local_fast.py')})


def identity(plan, manifest):
    return digest(dict(plan=plan, manifest_sha256=manifest['manifest_sha256']))
