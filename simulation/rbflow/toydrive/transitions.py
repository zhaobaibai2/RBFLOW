"""Auditable one-step TRAIN replay; never infer risk labels from episode success.

FIFO retention is independent of future outcomes. Uniform sampling refers to
this retained training buffer, not to a claim of on-policy/unbiased coverage.
"""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np

REPLAY_VERSION = 1
REPLAY_PROTOCOL = 'toydrive-transition-replay-v1'
TARGET_PROTOCOL = 'first-event-member-cdf-bootstrap-v1'
EVENT_PROTOCOL = 'collision_union_offroad_v1'
EXTERNAL_EVENT_PROTOCOL = 'collision_union_offroad_v1_formal_external'
TRAIN_ROLE = 'train'
FAMILIES = ('clear', 'static', 'dynamic', 'mixed')
# Additive diagnostic metadata; -1 explicitly means unknown, never guessed.
METADATA_FIELDS = frozenset(('family', 'scene_seed'))
NUMERIC_FIELDS = ('x', 'action', 'next_x', 'reward', 'event', 'safe_terminal',
                  'bootstrap_allowed', 'terminated', 'truncated')
BOOL_FIELDS = ('event', 'collision', 'out_of_road', 'safe_terminal', 'terminated',
               'truncated', 'next_observation_valid', 'bootstrap_allowed')
TEXT_FIELDS = ('episode_id', 'behavior_version', 'behavior', 'data_role',
               'source_phase', 'truncation_reason', 'retention_policy')
FIELDS = frozenset(NUMERIC_FIELDS + BOOL_FIELDS + TEXT_FIELDS +
                   ('step_index', 'replay_version'))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def transition_columns(data, infos, *, episode_id, actor_hash, behavior,
                       phase, collector_truncated=False, scene_seed=None):
    """Build from RoadEnv.step evidence, whose observations are not autoreset.

    Time-limit and collector truncations are censored: even a finite next_x
    does not authorize continuation past the registered task boundary.
    """
    for name, value, limit in (('episode_id', episode_id, 64), ('actor_hash', actor_hash, 64),
                               ('behavior', behavior, 40), ('phase', phase, 64)):
        if not isinstance(value, str) or not value or len(value) > limit:
            raise ValueError('Invalid/overlong transition identity: ' + name)
    n = len(data['x'])
    if not n or len(infos) != n:
        raise ValueError('One info record per observed transition is required')
    required = {'unsafe', 'collision', 'out_of_road', 'arrive_dest',
                'executed_action', 'event_protocol'}
    if any(not required <= set(info) for info in infos):
        raise ValueError('Missing event/action evidence; do not guess labels')
    if any(info['event_protocol'] not in (EVENT_PROTOCOL, EXTERNAL_EVENT_PROTOCOL) for info in infos):
        raise ValueError('Changed dangerous-event semantics')
    term = np.asarray(data['terminated'], bool)
    trunc = np.asarray(data['truncated'], bool)
    event = np.asarray([i['unsafe'] for i in infos], bool)
    collision = np.asarray([i['collision'] for i in infos], bool)
    offroad = np.asarray([i['out_of_road'] for i in infos], bool)
    goal = np.asarray([i['arrive_dest'] for i in infos], bool)
    executed = np.asarray([i['executed_action'] for i in infos], np.float32)
    if executed.shape != (n, 2) or not np.allclose(executed, data['action'], atol=1e-6, rtol=0):
        raise ValueError('Recorded action differs from executed action')
    # The current RoadEnv returns the final pre-reset observation. Refuse an
    # unexpected wrapper/autoreset rather than crossing an episode boundary.
    if any(bool(i.get('autoreset', False)) or 'final_observation' in i for i in infos):
        raise ValueError('Autorestart/final-observation wrapper requires an audited adapter')
    nx = np.asarray(data['next_x'], np.float32)
    next_valid = np.isfinite(nx).all(axis=-1)
    if collector_truncated:
        trunc = trunc.copy(); trunc[-1] = True
    reasons = np.full(n, 'none', dtype='U32')
    reasons[trunc] = 'environment_time_limit'
    if collector_truncated:
        reasons[-1] = 'collector_quota'
    role = TRAIN_ROLE if phase.startswith('train_') else 'nontraining'
    result = dict(x=np.asarray(data['x'], np.float32), action=executed,
        next_x=nx, reward=np.asarray(data['reward'], np.float32),
        event=event, collision=collision, out_of_road=offroad,
        terminated=term, truncated=trunc, safe_terminal=term & goal & ~event,
        next_observation_valid=next_valid,
        bootstrap_allowed=next_valid & ~term & ~trunc,
        episode_id=np.full(n, str(episode_id), dtype='U64'),
        step_index=np.arange(n, dtype=np.int32),
        behavior_version=np.full(n, str(actor_hash), dtype='U64'),
        behavior=np.full(n, str(behavior), dtype='U40'),
        data_role=np.full(n, role, dtype='U16'),
        source_phase=np.full(n, phase, dtype='U64'),
        truncation_reason=reasons,
        replay_version=np.full(n, REPLAY_VERSION, np.int16),
        retention_policy=np.full(n, 'raw_training', dtype='U32'))
    if 'family' in data:
        result['family'] = np.asarray(data['family']).copy()
    if scene_seed is not None:
        if type(scene_seed) is not int or not 0 <= scene_seed < 100000000:
            raise ValueError('Invalid diagnostic scene seed')
        result['scene_seed'] = np.full(n, scene_seed, np.int64)
    validate_transitions(result, require_train=False, allow_extra=False)
    return result


def validate_transitions(data, obs_dim=None, *, require_train=True,
                         allow_extra=True, check_unique=True):
    missing = FIELDS - set(data)
    if missing:
        raise ValueError('Unversioned/incomplete replay; missing ' + ','.join(sorted(missing)))
    if not allow_extra and set(data) - FIELDS - METADATA_FIELDS:
        raise ValueError('Unexpected transition columns')
    n = len(data['x'])
    x = np.asarray(data['x'])
    if not n or x.ndim != 2 or (obs_dim is not None and x.shape[1] != obs_dim):
        raise ValueError('Invalid replay observation dimensions')
    for k in FIELDS:
        a = np.asarray(data[k])
        expected = x.shape if k in ('x', 'next_x') else (n, 2) if k == 'action' else (n,)
        if a.shape != expected or a.dtype.hasobject:
            raise ValueError('Invalid replay column ' + k)
    for k in METADATA_FIELDS & set(data):
        a = np.asarray(data[k]); limit = 6 if k == 'family' else 100000000
        if a.shape != (n,) or a.dtype.kind not in 'iu' or np.any((a < -1) | (a >= limit)):
            raise ValueError('Invalid diagnostic metadata: ' + k)
    for k in ('x', 'action', 'reward'):
        if not np.isfinite(data[k]).all():
            raise ValueError('Nonfinite observed transition: ' + k)
    if np.max(np.abs(data['action'])) > 1.000001:
        raise ValueError('Executed actions outside [-1,1]')
    for k in BOOL_FIELDS:
        if not np.isin(data[k], (0, 1)).all():
            raise ValueError('Non-binary replay mask: ' + k)
    b = {k: np.asarray(data[k], bool) for k in BOOL_FIELDS}
    if not np.all(np.asarray(data['replay_version']) == REPLAY_VERSION):
        raise ValueError('Unsupported replay semantic version')
    if not np.issubdtype(np.asarray(data['step_index']).dtype, np.integer) or np.any(np.asarray(data['step_index']) < 0):
        raise ValueError('Invalid episode time index')
    for k in TEXT_FIELDS:
        if np.asarray(data[k]).dtype.kind not in 'US' or np.any(np.asarray(data[k]) == ''):
            raise ValueError('Missing replay identity/provenance: ' + k)
    if require_train and (not np.all(np.asarray(data['data_role']) == TRAIN_ROLE) or
                          not all(str(v).startswith('train_') for v in data['source_phase'])):
        raise ValueError('Evaluation/validation/unknown-role data cannot enter TRAIN replay')
    if 'events' in data and not np.array_equal(data['events'], b['event']):
        raise ValueError('Historical events alias disagrees with event')
    if not np.array_equal(b['event'], b['collision'] | b['out_of_road']):
        raise ValueError('Union-event label disagrees with collision/offroad evidence')
    if np.any(b['event'] & ~b['terminated']):
        raise ValueError('RoadEnv dangerous event must be terminal')
    if np.any(b['safe_terminal'] & (~b['terminated'] | b['event'])):
        raise ValueError('Safe terminal is not an accident or episode-success broadcast')
    if np.any(b['terminated'] & ~(b['event'] | b['safe_terminal'])):
        raise ValueError('Unclassified true terminal')
    if np.any(b['terminated'] & b['truncated']):
        raise ValueError('RoadEnv terminal/truncation masks are mutually exclusive')
    legal = ~b['terminated'] & ~b['truncated'] & b['next_observation_valid']
    if np.any(b['bootstrap_allowed'] != legal):
        raise ValueError('Illegal continuation mask for RoadEnv-v1')
    if np.any(b['next_observation_valid'] & ~np.isfinite(data['next_x']).all(axis=-1)):
        raise ValueError('Claimed-valid next observation is nonfinite')
    if np.any(b['truncated'] == (np.asarray(data['truncation_reason']) == 'none')):
        raise ValueError('Truncation reason/mask disagree')
    policy = np.asarray(data['retention_policy'])
    if not np.isin(policy, ('raw_training', 'fifo_v1')).all():
        raise ValueError('Outcome-selected/unknown replay is not probability-Risk replay')
    if check_unique:
        pairs = np.rec.fromarrays([data['episode_id'], data['step_index']], names='episode,step')
        if len(np.unique(pairs)) != n:
            raise ValueError('Duplicate episode/time transition; refuse double ingestion')
    return n


def append_transition_replay(previous, data, capacity):
    """One shared, outcome-independent FIFO for reward-Q and probability Risk."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError('Positive replay capacity required')
    validate_transitions(data)
    keys = FIELDS | (METADATA_FIELDS & (set(data) | (set(previous) if previous is not None else set())))
    def column(d, k):
        return np.asarray(d[k]) if k in d else np.full(len(d['x']), -1, np.int64)
    current = {k: column(data, k) for k in keys}
    if previous is not None:
        validate_transitions(previous)
        current = {k: np.concatenate((column(previous, k), current[k])) for k in keys}
        # Check before eviction: repeated ingestion must not be hidden by FIFO.
        validate_transitions(current)
    current = {k: v[-capacity:].copy() for k, v in current.items()}
    current['retention_policy'] = np.full(len(current['x']), 'fifo_v1', dtype='U32')
    validate_transitions(current)
    return current


def replay_summary(data):
    n = validate_transitions(data)
    return dict(protocol=REPLAY_PROTOCOL, transitions=n,
        coverage=coverage_summary(data),
        episodes=int(len(np.unique(data['episode_id']))),
        events=int(np.sum(data['event'])), collisions=int(np.sum(data['collision'])),
        out_of_road=int(np.sum(data['out_of_road'])),
        safe_terminals=int(np.sum(data['safe_terminal'])),
        truncations=int(np.sum(data['truncated'])),
        bootstrap_allowed=int(np.sum(data['bootstrap_allowed'])),
        censored=int(np.sum(~(np.asarray(data['event'], bool) |
                             np.asarray(data['safe_terminal'], bool) |
                             np.asarray(data['bootstrap_allowed'], bool)))),
        retention='outcome_independent_fifo', sampling='uniform_over_retained_training_transitions',
        exploration_is_valid_one_step_evidence=True, future_exploration_is_not_reference_followup=True)


def episode_bootstrap_weights(episode_ids, heads, seed):
    """Deterministic trajectory-level Poisson masks; independent of outcomes."""
    ids = np.asarray(episode_ids)
    unique, inverse = np.unique(ids, return_inverse=True)
    weights = []
    for episode in unique:
        digest = hashlib.sha256((str(seed) + ':' + str(episode)).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
        weights.append(rng.poisson(1., heads).astype(np.float32))
    return np.asarray(weights)[inverse]


def sample_replay_states(data, count, seed):
    n = validate_transitions(data)
    if type(count) is not int or count < 1:
        raise ValueError('Positive target-state count required')
    ids = np.random.default_rng(seed).choice(n, min(n, count), replace=False)
    return np.asarray(data['x'])[ids].copy(), dict(
        episode_id=np.asarray(data['episode_id'])[ids].tolist(),
        step_index=np.asarray(data['step_index'])[ids].tolist(),
        role=TRAIN_ROLE, protocol=REPLAY_PROTOCOL, replacement=False,
        metadata={k: np.asarray(data[k])[ids].tolist() for k in sorted(METADATA_FIELDS & set(data))})


def restore_training_manifest(manifest_path, capacity):
    """Restore ONLY explicitly audited raw TRAIN episode archives, never a glob.

    Legacy archives need a manifest attesting the original RoadEnv no-autoreset
    contract. SHA256s bind all evidence, and held-out paths/roles are rejected.
    A selected ordinary_replay.npz is not a supported source.
    """
    manifest_path = Path(manifest_path).resolve()
    spec = json.loads(manifest_path.read_text())
    if spec.get('schema') != 'toydrive-raw-training-manifest-v1' or not spec.get('episodes'):
        raise ValueError('Explicit, nonempty TRAIN evidence manifest required')
    root = (manifest_path.parent / spec['root']).resolve()
    replay = None; seen = set(); restored = []
    for row in spec['episodes']:
        if row.get('role') != TRAIN_ROLE or row.get('next_observation_contract') != 'RoadEnv-v1-no-autoreset':
            raise ValueError('Missing TRAIN/next-observation provenance')
        ep = (root / row['path']).resolve()
        if not ep.is_relative_to(root) or ep in seen:
            raise ValueError('Escaped/duplicate episode path')
        if any(part.lower() in {'test', 'dev', 'eval'} or
               any(word in part.lower() for word in ('evaluation', 'validation', 'heldout', 'monitor', 'diagnostic'))
               for part in (root.name,) + ep.relative_to(root).parts):
            raise ValueError('Held-out directories cannot be restored into training')
        seen.add(ep)
        required = ('trajectory.npz', 'metadata.json', 'transitions.jsonl.gz')
        if set(row.get('sha256', {})) != set(required):
            raise ValueError('Hash-bind trajectory, metadata and step evidence')
        for name in required:
            if hashlib.sha256((ep / name).read_bytes()).hexdigest() != row['sha256'][name]:
                raise ValueError('Training evidence checksum mismatch: ' + str(ep / name))
        meta = json.loads((ep / 'metadata.json').read_text())
        if meta.get('data_role', TRAIN_ROLE) != TRAIN_ROLE:
            raise ValueError('Archive has a nontraining role')
        with np.load(ep / 'trajectory.npz', allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        with gzip.open(ep / 'transitions.jsonl.gz', 'rt', encoding='utf-8') as f:
            infos = [json.loads(line)['info'] for line in f if line.strip()]
        if 'events' not in data or len(data['events']) != len(infos):
            raise ValueError('Legacy episode has no real per-transition event evidence')
        if not np.array_equal(data['events'], [i['unsafe'] for i in infos]):
            raise ValueError('Archived event labels disagree with transition trace')
        phase = meta.get('source_phase', 'train_restored_manifest')
        restored_data = transition_columns(data, infos,
            episode_id=meta.get('episode_id', _digest(dict(path=str(ep), sha=row['sha256']))),
            actor_hash=meta.get('policy_identity', meta['actor_hash']), behavior=meta['behavior'], phase=phase,
            collector_truncated=bool(meta.get('last_info', {}).get('collector_truncated', False)),
            scene_seed=meta.get('scene', {}).get('seed'))
        replay = append_transition_replay(replay, restored_data, capacity)
        restored.append(dict(path=str(ep), transitions=len(restored_data['x'])))
    return replay, dict(summary=replay_summary(replay), restored=restored,
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())


def coverage_summary(data):
    """Retained FIFO coverage, NOT lifetime event totals or natural prevalence."""
    n = len(data['x'])
    family = np.asarray(data.get('family', np.full(n, -1)))
    def group(mask):
        return dict(transitions=int(mask.sum()), episodes=int(len(np.unique(np.asarray(data['episode_id'])[mask]))),
            events=int(np.asarray(data['event'])[mask].sum()),
            collisions=int(np.asarray(data['collision'])[mask].sum()),
            out_of_road=int(np.asarray(data['out_of_road'])[mask].sum()),
            safe_terminals=int(np.asarray(data['safe_terminal'])[mask].sum()),
            truncations=int(np.asarray(data['truncated'])[mask].sum()))
    return dict(metadata_schema='replay-coverage-v1',
        by_family={name: group(family == i) for i, name in [(-1, 'unknown')] + list(enumerate(FAMILIES))},
        by_behavior={str(v): group(np.asarray(data['behavior']) == v) for v in np.unique(data['behavior'])},
        unknown_scene_transitions=int(np.sum(np.asarray(data.get('scene_seed', np.full(n, -1))) == -1)))
