"""Sealed full-state forks; original strict resume checks remain in place."""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = 'bbfb9ccbf5e761f87088637453c0e8caffc1d65f'


def pinned(path):
    from .storage import sha
    path = Path(path).resolve()
    data = subprocess.check_output(['git', 'show', BASE_COMMIT + ':ToyDrive/' + str(path.relative_to(ROOT))], cwd=ROOT)
    if hashlib.sha256(data).hexdigest() != sha(path):
        raise ValueError('Changed pinned source artifact: ' + str(path))


def registration(plan):
    from .storage import read, verify, sha
    spec = plan['continuation']
    if set(spec) != {'registration', 'group'} or spec['group'] not in ('A', 'B', 'C', 'D'):
        raise ValueError('Invalid continuation group')
    path = ROOT / spec['registration']
    verify(path.parent)
    r = read(path)
    schema = ('toydrive-mean-risk-continuation-v1' if spec['group'] == 'D'
              else 'toydrive-common-mmd-continuation-v1')
    if r['schema'] != schema or spec['group'] not in r['groups']:
        raise ValueError('Wrong continuation registration')
    if spec['group'] == 'D' and (set(r['groups']) != {'D'}
            or r['groups']['D']['method'] != 'mean_risk_cfm'
            or r['groups']['D']['mstep'] != 'endpoint_mmd_common'
            or r['target_readout_ablation'] != 'ensemble_mean_same_time_readout'):
        raise ValueError('Invalid mean-risk target ablation')
    from .step_train import read_plan
    registered_plan = ROOT / r['groups'][spec['group']]['plan']
    if (sha(registered_plan) != r['groups'][spec['group']]['plan_sha256']
            or read_plan(registered_plan) != plan):
        raise ValueError('Training settings differ from the sealed continuation plan')
    for name, digest in r['code_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Registered continuation code changed: ' + name)
    if sha(ROOT / r['resource_profile']) != r['resource_profile_sha256']:
        raise ValueError('Registered resource profile changed')
    return r


def fork_checkpoint(path, cfg, env_cfg, observation, plan, method, plan_identity):
    from .storage import read, verify, sha, load_state
    from .replay_checkpoint import CHECKPOINT_SCHEMA, _restore_actor_store
    from .transitions import REPLAY_PROTOCOL, TARGET_PROTOCOL, validate_transitions
    from .replay_kernels import validate_replay_state
    from .replay_schedule import validate_progress, init_schedule
    from .experimental_mstep import policy_identity
    from .handoff import contract
    from . import kernels as K
    r = registration(plan)
    seed = cfg.seed
    descriptor = r['origins'][str(seed)]
    group = plan['continuation']['group']
    if method != r['groups'][group]['method']:
        raise ValueError('Method differs from registered continuation arm')
    path = Path(path).resolve()
    if path != (ROOT / descriptor['checkpoint']).resolve():
        raise ValueError('Fork must use its original P1/50k complete checkpoint')
    if sha(path / 'seal.json') != descriptor['checkpoint_seal_sha256']:
        raise ValueError('Original checkpoint seal differs from the verified driving registration')
    verify(path)
    old = read(path / 'contract.json')
    expected = json.loads(json.dumps(contract(cfg, env_cfg, observation)))
    for key in set(expected) - {'sources'}:
        if old.get(key) != expected[key]:
            raise ValueError('Full-state fork changed contract field: ' + key)
    # Pinned seal validates the complete historical source contract. Current
    # source changes are separately named and sealed in the new registration.
    state, metadata = load_state(path / 'state.npz')
    if (metadata.get('schema') != CHECKPOINT_SCHEMA or metadata.get('replay_protocol') != REPLAY_PROTOCOL
            or metadata.get('target_protocol') != TARGET_PROTOCOL
            or metadata.get('boundary') != 'after_complete_E_M_block'):
        raise ValueError('Fork requires a completed replay boundary')
    state = _restore_actor_store(path, state, metadata)
    validate_replay_state(state, cfg)
    if (K.c.digest(state['actor']) != descriptor['actor_hash']
            or K.critic_hash(state) != descriptor['critic_hash']
            or sha(path / 'seal.json') != descriptor['checkpoint_seal_sha256']):
        raise ValueError('Fork origin identity differs')
    with np.load(path / 'replay.npz', allow_pickle=False) as data:
        replay = {key: data[key] for key in data.files}
    validate_transitions(replay, cfg.obs_dim)
    old_progress = read(path / 'progress.json')
    validate_progress(old_progress, int(state['replay_updates']))
    if (old_progress['method'] != 'full_cfm' or old_progress['method_steps'] != 50000
            or not any(x['name'] == 'final_evaluation' for x in old_progress['history'])):
        raise ValueError('Source is not the completed original P1/50k policy')
    receipt = dict(kind='registered_full_state_continuation_fork', checkpoint=str(path),
        checkpoint_seal_sha256=sha(path/'seal.json'), source_state_hash=K.c.digest(state),
        source_actor_hash=K.c.digest(state['actor']), source_critic_hash=K.critic_hash(state),
        source_replay_sha256=sha(path/'replay.npz'), replay_imported=True,
        all_optimizers_and_rng_imported=True, source_progress=old_progress,
        inherited_training_steps=50000, source_commit=BASE_COMMIT,
        changed_source_files=r['changed_source_files'],
        changed_algorithm_fields={}, changed_experiment_group=group)
    progress = dict(method=method, plan_identity=plan_identity,
        round_index=old_progress['round_index'], cursor=old_progress['cursor'],
        method_steps=0, evaluation_steps=0, gradient_credit=old_progress['gradient_credit'],
        update_chunk=plan['steps']['update_chunk'], initialization=receipt,
        restored_training={'source':str(path/'replay.npz'), 'sha256':sha(path/'replay.npz')},
        initial_replay_size=len(replay['x']), history=[], next_stage_phase='online',
        pretrain_completed=0, tail_completed=0,
        training_manifest_sha256=None,
        initial_policy_identity=policy_identity(state, cfg, observation),
        inherited_training_steps=50000, inherited_actor_blocks=old_progress['actor_blocks'],
        inherited_critic_updates=int(state['replay_updates']))
    progress.update(init_schedule(old_progress['actor_every_critic_updates'],
        int(state['replay_updates'])-old_progress['actor_credit']))
    progress['actor_credit'] = old_progress['actor_credit']
    validate_progress(progress, int(state['replay_updates']))
    return state, replay, progress, r


def baseline(r, seed, state, cfg, observation):
    from .storage import read, sha
    from . import kernels as K
    descriptor = r['origins'][str(seed)]
    if K.c.digest(state['actor']) != descriptor['actor_hash']:
        raise ValueError('Baseline cannot be reused for a changed actor')
    path = ROOT / r['baseline_results'][str(seed)]['path']
    if sha(path) != r['baseline_results'][str(seed)]['sha256']:
        raise ValueError('Reused driving baseline changed')
    data = read(path)
    rows = [x for x in data['rows'] if x['role'] == 'original']
    expected = r['evaluation_scenes'][str(seed)]
    if (len(rows) != 64 or [(x['family'],x['scene_seed']) for x in rows]
            != [(x['family'],x['seed']) for x in expected]
            or any(x['actor_hash'] != descriptor['actor_hash'] for x in rows)):
        raise ValueError('Baseline scenes or original actor differ')
    metrics = {key:float(np.mean([row[key] for row in rows])) for key in
        ('unsafe','safe_success','success','collision','offroad','timeout','return',
         'route_completion','net_route_completion','mean_speed_mps','brake_fraction','steps')}
    return dict(name='shared_initial_evaluation', method_steps=0, evaluation_steps=0,
        inherited_training_steps=50000, metrics=metrics, source=str(path),
        scope='reused development baseline; no new interaction')
