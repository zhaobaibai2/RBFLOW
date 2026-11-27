"""Read-only identities and registration for final P1 / MMD candidate driving."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = '506a3d9974b8cd55aa5be997dfa25e0283153aba'
SEEDS = (8107, 8209, 8311)
FAMILIES = ('clear', 'static', 'dynamic', 'mixed')
ROLES = ('original', 'candidate_mmd')
SOURCE = 'runs/next_stage_pilot_20260930_v1'
CANDIDATES = 'runs/common_mstep_v2_mmd_20261001_gpu_01'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def pin(path, commit=BASE_COMMIT):
    rel = Path(path).resolve().relative_to(ROOT)
    prefix = subprocess.check_output(['git', 'rev-parse', '--show-prefix'], cwd=ROOT, text=True).strip()
    contents = subprocess.check_output(['git', 'show', f'{commit}:{prefix}{rel.as_posix()}'], cwd=ROOT)
    if hashlib.sha256(contents).hexdigest() != digest(path):
        raise ValueError(f'Source differs from pinned commit: {rel}')


def scene_keys(value):
    """Extract identities only; scores and outcomes never select new scenes."""
    result = set()
    if isinstance(value, dict):
        family = value.get('family')
        seed = value.get('scene_seed', value.get('seed'))
        if family in FAMILIES and type(seed) is int:
            result.add((family, seed))
        for item in value.values():
            result |= scene_keys(item)
    elif isinstance(value, list):
        for item in value:
            result |= scene_keys(item)
    return result


def historical_scene_inventory():
    patterns = ['runs/**/' + name for name in (
        '*scenes.json', 'results.json', 'shared_base_result.json', 'registration.json',
        'tasks.json', 'progress.json')]
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--', *patterns], cwd=ROOT).decode().split('\0')
    available = subprocess.check_output(['rg', '--files', '--hidden', '--no-ignore', 'runs'], cwd=ROOT).decode().splitlines()
    names = {name for name in tracked if name}
    names.update(name for name in available if Path(name).name.endswith('scenes.json') or
        Path(name).name in ('results.json', 'shared_base_result.json', 'registration.json', 'tasks.json', 'progress.json'))
    prefix = subprocess.check_output(['git', 'rev-parse', '--show-prefix'], cwd=ROOT, text=True).strip()
    keys, evidence = set(), []
    # Missing tracked evidence is read directly from Git, leaving deletions intact.
    batch = subprocess.Popen(['git', 'cat-file', '--batch'], cwd=ROOT,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for name in sorted(names):
            path = ROOT / name
            if path.is_file():
                raw, kind = path.read_bytes(), 'filesystem'
            else:
                batch.stdin.write(f'{BASE_COMMIT}:{prefix}{name}\n'.encode()); batch.stdin.flush()
                header = batch.stdout.readline().decode().strip().split()
                if header[-1] == 'missing':
                    raise ValueError(f'Historical manifest unavailable: {name}')
                raw = batch.stdout.read(int(header[2])); batch.stdout.read(1)
                kind = 'git_blob_preserving_worktree_deletion'
            parsed = json.loads(raw)
            found = scene_keys(parsed)
            keys |= found
            evidence.append(dict(path=name, source=kind, sha256=hashlib.sha256(raw).hexdigest(),
                                 scene_keys=len(found)))
    finally:
        batch.stdin.close(); batch.stdout.close(); batch.wait(timeout=5)
    return keys, evidence


def load_policy(descriptor):
    """Overlay an actor copy for evaluation; never expose a resume checkpoint."""
    import jax
    import numpy as np
    from toydrive import kernels as K
    from toydrive.replay_checkpoint import load_diagnostic_state
    from toydrive.storage import load_state
    checkpoint = ROOT / descriptor['checkpoint']
    if digest(checkpoint / 'seal.json') != descriptor['checkpoint_seal_sha256']:
        raise ValueError('Original checkpoint seal changed')
    state, cfg, env, obs, provenance = load_diagnostic_state(checkpoint)
    if (cfg.seed != descriptor['training_seed'] or provenance['actor_hash'] != descriptor['original_actor_hash']
            or provenance['critic_hash'] != descriptor['critic_hash']):
        raise ValueError('Original policy identity changed')
    if descriptor['role'] == 'candidate_mmd':
        path = ROOT / descriptor['actor_file']
        if digest(path) != descriptor['actor_file_sha256']:
            raise ValueError('Candidate file changed')
        copy, metadata = load_state(path)
        if set(copy) != {'actor'} or metadata != descriptor['actor_metadata']:
            raise ValueError('Actor-only copy identity changed')
        if (not metadata.get('diagnostic_copy_only') or metadata['original_actor_hash'] != provenance['actor_hash']
                or metadata['critic_hash'] != provenance['critic_hash'] or metadata['target_hash'] != descriptor['target_hash']):
            raise ValueError('Candidate belongs to a different E-M block')
        old_leaves, old_structure = jax.tree_util.tree_flatten(state['actor'])
        leaves, structure = jax.tree_util.tree_flatten(copy['actor'])
        if (structure != old_structure or any(a.shape != b.shape or a.dtype != b.dtype
                or not np.isfinite(np.asarray(b)).all() for a, b in zip(old_leaves, leaves))):
            raise ValueError('Candidate parameter contract differs')
        state = dict(state, actor=copy['actor'])
    elif descriptor['role'] != 'original':
        raise ValueError('Unknown policy role')
    if K.c.digest(state['actor']) != descriptor['actor_hash'] or K.critic_hash(state) != descriptor['critic_hash']:
        raise ValueError('Loaded evaluation identity differs')
    if env.max_steps != 400 or tuple(env.families) != FAMILIES:
        raise ValueError('Environment contract differs from 400-step four-family registration')
    return state, cfg, env, obs


def policy_descriptors():
    from toydrive import kernels as K
    from toydrive.replay_checkpoint import load_diagnostic_state
    from toydrive.storage import load_state
    records = []
    for seed in SEEDS:
        checkpoint = ROOT / SOURCE / str(seed) / 'P1/final_checkpoint'
        folder = ROOT / CANDIDATES / str(seed) / '50k'
        for path in (folder / 'result.json', folder / 'frozen_boundary.json'):
            pin(path)
        result, frozen = read(folder / 'result.json'), read(folder / 'frozen_boundary.json')
        if (result['status'] != 'COMPLETE' or result['solver_implementation'] != 'common_constrained_offline_v2'
                or result['solver'] != 'expanding_armijo_with_parent_rms' or result['boundary'] != '50k'):
            raise ValueError('Wrong candidate experiment')
        step = result['total_actor_copy_steps']
        snapshot = result['milestones'][-1]
        if snapshot['step'] != step:
            raise ValueError('Final-returned actor step does not match terminal snapshot')
        path = folder / f'actor_step_{step:04d}.npz'
        pin(path)
        state, cfg, env, _, provenance = load_diagnostic_state(checkpoint)
        if (result['actor_before_hash'] != provenance['actor_hash'] or result['critic_hash'] != provenance['critic_hash']
                or frozen['checkpoint_seal_sha256'] != provenance['seal_sha256']
                or Path(result['checkpoint']).resolve() != checkpoint.resolve() or cfg.seed != seed):
            raise ValueError('Candidate origin differs from direct P1 / 50k baseline')
        copy, metadata = load_state(path)
        shared = dict(training_seed=seed, checkpoint=str(checkpoint.relative_to(ROOT)),
                      checkpoint_seal_sha256=provenance['seal_sha256'],
                      original_actor_hash=provenance['actor_hash'], critic_hash=provenance['critic_hash'],
                      environment=read(checkpoint / 'contract.json')['environment'])
        for role in ROLES:
            record = dict(shared, role=role, actor_hash=provenance['actor_hash'])
            if role == 'candidate_mmd':
                record.update(actor_hash=snapshot['actor_hash'], actor_file=str(path.relative_to(ROOT)),
                    actor_file_sha256=digest(path), actor_metadata=metadata, target_hash=result['target_hash'],
                    final_returned_iteration=step, effective_updates=result['stop_diagnostic']['effective_updates'],
                    solver_stop_reason=result['stop_diagnostic']['reason'])
            record['policy_id'] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
            load_policy(record)
            records.append(record)
    return records


def prepare(out):
    from toydrive.step_train_branch import compact_scenes
    from toydrive.storage import seal, write_json
    out = Path(out).resolve()
    if out.exists() or not out.is_relative_to(ROOT / 'validation'):
        raise ValueError('Registration must use a fresh validation directory')
    policies = policy_descriptors()
    old, inventory = historical_scene_inventory()
    scenes = {str(seed): compact_scenes(seed, FAMILIES, 8, 128, 64, 641) for seed in SEEDS}
    new = {(row['family'], row['seed']) for rows in scenes.values() for row in rows}
    if len(new) != 192 or new & old:
        raise ValueError('Registered scenes duplicate or overlap historical identities')
    if any(Counter(row['family'] for row in rows) != Counter(dict.fromkeys(FAMILIES, 16)) for rows in scenes.values()):
        raise ValueError('Scene families are not balanced')
    schedule = [dict(training_seed=seed, pair_index=i, scene=scene,
                     policy_order=list(ROLES), action_random_stream=900002)
                for seed in SEEDS for i, scene in enumerate(scenes[str(seed)])]
    code = ['tools/frozen_mmd_eval.py', 'scripts/run_frozen_mmd_eval.py', 'scripts/run_local_fast.py',
            'toydrive/collect.py', 'toydrive/evaluate.py', 'toydrive/environment.py', 'toydrive/kernels.py',
            'toydrive/online_safety.py', 'scripts/run_mstep_sufficiency.py']
    registration = dict(schema='toydrive-frozen-final-mmd-paired-evaluation-v1',
        status='REGISTERED_AWAITING_EXECUTION_APPROVAL', base_commit=BASE_COMMIT,
        policies=policies, training_seeds=list(SEEDS), roles=list(ROLES), scenes=scenes,
        scene_formula=dict(stream=8, offset=128, count=64, namespace=641),
        pair_schedule=schedule, pairs=192, episodes=384, scenes_per_seed=64,
        max_episode_steps=400, max_attempted_control_steps=153600, per_seed_control_step_cap=51200,
        action_random_stream=900002,
        random_key_definition='key_for(original cfg.seed, 900002, scene.seed, control_step); identical coordinates for both roles',
        policy_selection='P1/50k direct original and MMD final returned actor; no milestone or boundary selection using scores',
        code_sha256={p: digest(ROOT / p) for p in code},
        resource_profile='configs/local_fast_resources.json', resource_profile_sha256=digest(ROOT / 'configs/local_fast_resources.json'),
        execution_output='runs/frozen_mmd_paired_eval_20261001_v1',
        execution_rule='One fresh registered output; no retries, replacement scenes, extra training or budget reset',
        simulator_workers_per_gpu_lane=1, evaluation_only=True, training_updates=0,
        replay_writes=0, actual_environment_steps=0, actual_episodes=0,
        historical_scene_files=len(inventory), historical_unique_scene_keys=len(old), overlap_count=0,
        inventory_scope='Available scene/result/progress/registration/task manifests plus pinned Git blobs for missing tracked manifests; all extracted keys excluded conservatively',
        reporting=['paired_scene_metrics', 'by_training_seed', 'by_family', 'seed_family', 'pooled_development_only'],
        metrics=['unsafe_collision_union_offroad', 'safe_success', 'success', 'collision', 'offroad', 'timeout', 'return', 'route_completion', 'net_route_completion', 'steps'])
    out.mkdir(parents=True)
    write_json(out / 'registration.json', registration)
    write_json(out / 'historical_scene_inventory.json', dict(files=inventory, unique_keys=len(old), overlap_count=0))
    seal(out)
    return registration


def validate_registration(directory):
    from toydrive.storage import verify
    directory = Path(directory).resolve()
    verify(directory)
    r = read(directory / 'registration.json')
    if (r['schema'] != 'toydrive-frozen-final-mmd-paired-evaluation-v1'
            or r['base_commit'] != BASE_COMMIT or r['training_seeds'] != list(SEEDS)
            or r['roles'] != list(ROLES) or r['episodes'] != 384 or r['pairs'] != 192
            or r['max_episode_steps'] != 400 or r['max_attempted_control_steps'] != 153600
            or r['per_seed_control_step_cap'] != 51200):
        raise ValueError('Frozen evaluation registration changed')
    for name, sha in r['code_sha256'].items():
        if digest(ROOT / name) != sha:
            raise ValueError('Evaluation source changed after registration: ' + name)
    if digest(ROOT / r['resource_profile']) != r['resource_profile_sha256']:
        raise ValueError('Resource profile changed')
    return r
