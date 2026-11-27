"""Explicit replay-protocol warm starts and sealed E->M boundary checkpoints."""
from pathlib import Path
import fcntl
import json
import os
import numpy as np
from .transitions import REPLAY_PROTOCOL, TARGET_PROTOCOL, validate_transitions, replay_summary

CHECKPOINT_SCHEMA = 'toydrive-replay-boundary-v1'
PARENT_COMMIT = '814f6843defc50b7bc4563155afbf1f508b8496a'
# Original bytes were checked against Git blobs at PARENT_COMMIT before editing.
PARENT_CHANGED_SOURCES = {
    'rollouts.py': '08313a66bff242076d1a57677104e31ce1ecdeab30b9c5cd0b5ab69f6bfca859',
    'foundation.py': 'e6179a2f5ba5de1d1478ad360ddfb142da321285562990541cb2482d02ad2759',
}
NEW_MODULES = {'transitions.py', 'replay_kernels.py', 'replay_checkpoint.py',
               'replay_train.py', 'step_train_branch.py'}


AUDIT_BASE_COMMIT = 'bcc488ccf74c9a9f402bd2928980329dffae201f'
AUDIT_CHANGED_SOURCES = {'transitions.py': '3b123efff2d26d09f01ab0227a5bf1a7b764ce61c4977f3c65918ef1e4f1d694', 'replay_train.py': '3807c4fd3b2df7a65ce8b736ebcacfe0098ba44f1d82aca1b4c1fc263292b126', 'replay_checkpoint.py': '4887b243e0287a597e16699ec293aef59d405e409f05de640a040b78313af80c', 'rollouts.py': '32e6c09c76180384c63559f10c7d0bdd6be44e930f177205cd74d004da197b15', 'step_train.py': '3f1b903310e0299ecffd2518b47439294fcbe80cfaf19db6794ad571a4710207'}
AUDIT_NEW_MODULES = {'replay_audit.py', 'replay_diagnostics.py', 'replay_schedule.py', 'frozen_diagnostic.py'}


def audited_replay_sources(current):
    old = {k: v for k, v in current.items() if k not in AUDIT_NEW_MODULES}
    old.update(AUDIT_CHANGED_SOURCES)
    return old


def parent_source_contract(current):
    """The exact audited parent, not a blanket 'ignore source changes' switch."""
    current = audited_replay_sources(current)
    if 'step_train_branch.py' not in current:
        raise ValueError('Missing byte-preserved original step trainer')
    old = {k: v for k, v in current.items() if k not in NEW_MODULES}
    old['step_train.py'] = current['step_train_branch.py']
    old.update(PARENT_CHANGED_SOURCES)
    return old


PERFORMANCE_BRIDGE_MODULES = {'common_endpoint_mstep.py', 'experimental_mstep.py',
    'replay_checkpoint.py', 'replay_train.py', 'step_train.py', 'fixed_risk_validation.py'}


def validate_performance_bridge(old, expected, bridge, seal_sha256):
    """Pinned weights-only bridge for this controller optimization, never resume.

    All numerical, environment, observation and deployed action sources stay
    identical. The registration pins the entire historical source contract.
    """
    if (set(bridge) - {'seal_sha256', 'sources', 'action_identity_matmul_precision'}
            or not {'seal_sha256', 'sources'} <= set(bridge) or bridge['seal_sha256'] != seal_sha256
            or bridge['sources'] != old.get('sources')):
        raise ValueError('Performance bridge does not pin this exact sealed source')
    if bridge.get('action_identity_matmul_precision') not in (None, 'producer_default'):
        raise ValueError('Unaudited producer matrix precision')
    if set(old) != set(expected) or any(old[k] != expected[k] for k in expected if k != 'sources'):
        raise ValueError('Performance bridge changed a numerical or policy contract')
    if set(old['sources']) != set(expected['sources']):
        raise ValueError('Performance bridge changed source membership')
    changed = {k for k in old['sources'] if old['sources'][k] != expected['sources'][k]}
    if not changed <= PERFORMANCE_BRIDGE_MODULES:
        raise ValueError('Performance bridge changed protected numerical sources')
    return sorted(changed)


def warm_start(path, cfg, env_cfg, observation, *, migrate=False, source_bridge=None, allow_external=False):
    """Reuse checked weights only. Old readiness never qualifies this protocol.

    The earlier audited compact-v1 migration stays behind its original checks.
    The immediately preceding compact-v4 source set is checked in full using
    its explicit source mapping. Unknown source sets are rejected.
    """
    from . import kernels as K
    from . import handoff as H
    from .storage import verify, read, sha
    from .replay_kernels import initialize_replay_state
    if not migrate:
        raise ValueError('Use --migrate-legacy explicitly for a weights-only replay warm start; use --resume for replay checkpoints')
    path = Path(path).resolve(); verify(path)
    old = read(path / 'contract.json')
    expected = json.loads(json.dumps(H.contract(cfg, env_cfg, observation)))
    for key in ('environment', 'observation', 'actions', 'noise', 'normalization'):
        if old.get(key) != expected[key]:
            raise ValueError('Replay initialization cannot change ' + key)
    provenance = read(path / 'provenance.json')
    bridge_changes = None
    if source_bridge is not None:
        bridge_changes = validate_performance_bridge(old, expected, source_bridge, sha(path / 'seal.json'))
        if source_bridge.get('action_identity_matmul_precision') == 'producer_default':
            # The legacy base worker did not call runtime.configure(). Its
            # saved action bank uses JAX's default matmul setting, while replay
            # training explicitly uses highest. Verify the producer exactly;
            # restore the caller's registered training precision on exit.
            import jax
            with jax.default_matmul_precision(None):
                state, error = H._load_checked(path, cfg, provenance)
        else:
            state, error = H._load_checked(path, cfg, provenance)
        route = 'registered_JAX_controller_performance_source_bridge'
    elif allow_external:
        # Explicit external-scene migration: the observation/action contract is
        # still checked above, but the simulator source identity intentionally
        # changes because the frozen formal MetaDrive cohort is being adopted.
        state, error = H._load_checked(path, cfg, provenance)
        route = 'explicit_external_formal_scene_source_migration'
    elif old.get('sources') in (expected['sources'], audited_replay_sources(expected['sources']), parent_source_contract(expected['sources'])):
        if old.get('algorithm') != expected['algorithm'] or old.get('numerical_sources') != expected['numerical_sources']:
            raise ValueError('Replay warm start changed algorithm/scorer/pinned numerical source')
        state, error = H._load_checked(path, cfg, provenance)
        route = 'exact_current_or_audited_parent_sources'
    elif old.get('sources', {}).get('kernels.py') == H.LEGACY_KERNEL_SHA256:
        # This call preserves all old environment, mapping, parameter and
        # pinned-vendor checks. It does not broaden that legacy allowlist.
        state, legacy_receipt = H.import_for_realignment(path, cfg, env_cfg, observation)
        error = legacy_receipt['action_max_abs_error']; route = 'original_audited_legacy_realignment'
    else:
        raise ValueError('Unaudited source set; do not bypass old checkpoint checks')
    actor_before = K.c.digest((state['actor'], state['prior']))
    state = initialize_replay_state(state, cfg)
    if actor_before != K.c.digest((state['actor'], state['prior'])):
        raise AssertionError('Replay migration changed deployed actor or fixed prior')
    return state, dict(kind='explicit_replay_weights_only_migration', path=str(path),
        source_validation=route, audited_parent_commit=PARENT_COMMIT,
        seal_sha256=sha(path / 'seal.json'), action_max_abs_error=error,
        old_provenance=provenance, qualified_in_new_protocol=False,
        optimizers_reset=['actor', 'q', 'risk'], risk_calibration_reset_to=0.,
        replay_imported=False, old_success_retained_replay_not_probability_evidence=True,
        target_protocol=TARGET_PROTOCOL, performance_bridge_changed_modules=bridge_changes,
        source_action_identity_matmul_precision=(source_bridge or {}).get('action_identity_matmul_precision'))


def _restore_actor_store(path, state, metadata):
    store = metadata.get('actor_store')
    if store is None:
        return state
    from . import kernels as K
    from .storage import load_state, sha
    actor_path = (Path(path) / store['relative_path']).resolve()
    if sha(actor_path) != store['sha256']:
        raise ValueError('External actor store bytes changed')
    actor_state, actor_meta = load_state(actor_path)
    if (actor_meta.get('schema') != 'toydrive-actor-store-v1'
            or K.c.digest((actor_state['actor'], actor_state['actor_opt'])) != store['digest']):
        raise ValueError('External actor/optimizer identity changed')
    if 'actor' in state or 'actor_opt' in state:
        raise ValueError('External actor store conflicts with inline state')
    return dict(state, **actor_state)


def save_checkpoint(path, state, replay, cfg, env_cfg, observation, progress, frozen_target=None,
                    *, actor_store=None):
    from . import handoff as H
    from .replay_kernels import validate_replay_state
    from .storage import save_state, save_npz, write_json, seal, load_state, sha
    validate_replay_state(state, cfg); validate_transitions(replay, cfg.obs_dim)
    from .replay_schedule import validate_progress
    validate_progress(progress, int(state['replay_updates']))
    path = Path(path); path.mkdir(parents=True, exist_ok=False)
    metadata = dict(schema=CHECKPOINT_SCHEMA, replay_protocol=REPLAY_PROTOCOL,
                    target_protocol=TARGET_PROTOCOL, boundary='after_complete_E_M_block',
                    qualified_in_new_protocol=False)
    stored_state = state
    if actor_store is not None:
        from . import kernels as K
        root = Path(actor_store).resolve(); root.mkdir(parents=True, exist_ok=True)
        actor_state = {name: state[name] for name in ('actor', 'actor_opt')}
        digest = K.c.digest((state['actor'], state['actor_opt']))
        actor_path = root / (digest + '.npz')
        with (root / (digest + '.lock')).open('a+') as lock_stream:
            fcntl.flock(lock_stream, fcntl.LOCK_EX)
            if not actor_path.exists():
                save_state(actor_path, actor_state, dict(schema='toydrive-actor-store-v1'))
            else:
                recovered, actor_meta = load_state(actor_path)
                if (actor_meta.get('schema') != 'toydrive-actor-store-v1'
                        or K.c.digest((recovered['actor'], recovered['actor_opt'])) != digest):
                    raise ValueError('Existing content-addressed actor snapshot differs')
            actor_sha = sha(actor_path)
        metadata['actor_store'] = dict(relative_path=os.path.relpath(actor_path, path),
                                       sha256=actor_sha, digest=digest)
        stored_state = {name: value for name, value in state.items()
                        if name not in ('actor', 'actor_opt')}
    save_state(path / 'state.npz', stored_state, metadata)
    save_npz(path / 'replay.npz', **replay)
    write_json(path / 'contract.json', H.contract(cfg, env_cfg, observation))
    write_json(path / 'progress.json', progress)
    write_json(path / 'replay_summary.json', replay_summary(replay))
    if frozen_target is not None:
        frozen_target.verify(state, cfg, mode='frozen_target', round_index=progress['round_index'])
        save_npz(path / 'frozen_target.npz', **frozen_target.arrays)
        write_json(path / 'frozen_target.json', {name: getattr(frozen_target, name) for name in
            ('actor_hash', 'critic_hash', 'config_hash', 'array_hash', 'round_index', 'mode')})
    seal(path)
    return path


def load_checkpoint(path, cfg, env_cfg, observation, *, method, plan_identity):
    from . import kernels as K
    from . import handoff as H
    from .replay_kernels import validate_replay_state
    from .storage import verify, read, load_state
    path = Path(path).resolve(); verify(path)
    expected = json.loads(json.dumps(H.contract(cfg, env_cfg, observation)))
    if read(path / 'contract.json') != expected:
        raise ValueError('Replay resume contract/source mismatch')
    state, metadata = load_state(path / 'state.npz')
    if (metadata.get('schema') != CHECKPOINT_SCHEMA or metadata.get('replay_protocol') != REPLAY_PROTOCOL
            or metadata.get('target_protocol') != TARGET_PROTOCOL or metadata.get('boundary') != 'after_complete_E_M_block'):
        raise ValueError('Wrong checkpoint semantics or unfinished optimization block')
    state = _restore_actor_store(path, state, metadata)
    validate_replay_state(state, cfg)
    with np.load(path / 'replay.npz', allow_pickle=False) as f:
        replay = {k: f[k] for k in f.files}
    validate_transitions(replay, cfg.obs_dim)
    progress = read(path / 'progress.json')
    from .replay_schedule import validate_progress
    validate_progress(progress, int(state['replay_updates']))
    if progress.get('method') != method or progress.get('plan_identity') != plan_identity:
        raise ValueError('Resume cannot silently change method, data/target schedule or budget')
    for name in ('round_index', 'cursor', 'method_steps', 'evaluation_steps'):
        if type(progress.get(name)) is not int or progress[name] < 0:
            raise ValueError('Invalid replay checkpoint progress: ' + name)
    credit = progress.get('gradient_credit')
    chunk = progress.get('update_chunk')
    if type(chunk) is not int or chunk < 1:
        raise ValueError('Invalid saved update chunk')
    if type(credit) not in (int, float) or not np.isfinite(credit) or not 0 <= credit < chunk:
        raise ValueError('Invalid saved gradient credit')
    target = None
    if (path / 'frozen_target.json').exists():
        with np.load(path / 'frozen_target.npz', allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        target = K.Target(arrays=arrays, **read(path / 'frozen_target.json'))
        target.verify(state, cfg, mode='frozen_target', round_index=progress['round_index'])
    if method == 'frozen_target_cfm' and progress.get('actor_blocks', 0) > 0 and target is None:
        raise ValueError('Frozen-target continuation lost its original target bank')
    if method != 'frozen_target_cfm' and target is not None:
        raise ValueError('Unexpected frozen target in another method')
    return state, replay, progress, target


def load_diagnostic_state(path):
    """Read a sealed bcc/current replay checkpoint WITHOUT migration or learning.

    Full source checks remain, with only the exact audited bcc source mapping
    allowed. Returned provenance is never a calibration/readiness pass.
    """
    from . import kernels as K
    from . import handoff as H
    from .config import Algorithm, Environment
    from .storage import verify, read, load_state, sha
    from .replay_kernels import validate_replay_state
    path = Path(path).resolve(); verify(path)
    old = read(path / 'contract.json')
    cfg = Algorithm(**old['algorithm']); env_cfg = Environment(**old['environment'])
    expected = json.loads(json.dumps(H.contract(cfg, env_cfg, old['observation'])))
    for key in set(expected) - {'sources'}:
        if old.get(key) != expected[key]:
            raise ValueError('Diagnostic checkpoint contract mismatch: ' + key)
    if old.get('sources') not in (expected['sources'], audited_replay_sources(expected['sources'])):
        raise ValueError('Unaudited diagnostic checkpoint sources')
    state, metadata = load_state(path / 'state.npz')
    if (metadata.get('schema') != CHECKPOINT_SCHEMA or metadata.get('target_protocol') != TARGET_PROTOCOL
            or metadata.get('replay_protocol') != REPLAY_PROTOCOL
            or metadata.get('boundary') != 'after_complete_E_M_block'):
        raise ValueError('Diagnostics require a sealed completed replay boundary')
    state = _restore_actor_store(path, state, metadata)
    validate_replay_state(state, cfg)
    return state, cfg, env_cfg, old['observation'], dict(checkpoint=str(path),
        seal_sha256=sha(path / 'seal.json'), actor_hash=K.c.digest(state['actor']),
        critic_hash=K.critic_hash(state), mode='frozen_diagnostic_only', qualified=False)
