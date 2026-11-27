"""Pinned weights-only import for the pre-external-suite replay boundaries.

The source seal and complete source dictionaries are registered beforehand.
Numerical, actor/observation and one-step Risk kernels must be byte-identical.
No old replay, cursor, evaluation result or readiness is imported.
"""
from pathlib import Path
import json
from toydrive.storage import read,verify,sha,load_state

ADAPTER_CHANGES = frozenset(('environment.py','collect.py','rollouts.py','evaluate.py',
    'replay_train.py','step_train.py','replay_checkpoint.py','transitions.py',
    'common_endpoint_mstep.py','experimental_mstep.py','fixed_risk_validation.py',
    'scenario_coverage.py','formal_scenarios.py'))


def validate_bridge(old,expected,bridge,source_seal):
    if (bridge['seal_sha256']!=source_seal or old['sources']!=bridge['old_sources']
            or expected['sources']!=bridge['current_sources']):
        raise ValueError('Historical source bridge is not pinned to exact source/current bytes')
    for key in set(old)|set(expected):
        if key!='sources' and old.get(key)!=expected.get(key):
            raise ValueError('Historical import changed numerical/action contract: '+key)
    changed={k for k in set(old['sources'])|set(expected['sources'])
             if old['sources'].get(k)!=expected['sources'].get(k)}
    if not changed<=ADAPTER_CHANGES:
        raise ValueError('Historical import changed protected actor/observation/Risk kernel')
    return sorted(changed)


def load_initial(path,bridge):
    from toydrive.config import Algorithm,Environment
    from toydrive.handoff import contract
    from toydrive.replay_checkpoint import _restore_actor_store,CHECKPOINT_SCHEMA
    from toydrive.replay_kernels import validate_replay_state
    from toydrive.transitions import TARGET_PROTOCOL,REPLAY_PROTOCOL
    from toydrive import kernels as K
    path=Path(path);verify(path);old=read(path/'contract.json')
    cfg=Algorithm(**old['algorithm']);environment=Environment(**old['environment'])
    expected=json.loads(json.dumps(contract(cfg,environment,old['observation'])))
    changed=validate_bridge(old,expected,bridge,sha(path/'seal.json'))
    state,meta=load_state(path/'state.npz')
    if (meta.get('schema')!=CHECKPOINT_SCHEMA or meta.get('target_protocol')!=TARGET_PROTOCOL
            or meta.get('replay_protocol')!=REPLAY_PROTOCOL
            or meta.get('boundary')!='after_complete_E_M_block'):
        raise ValueError('Historical task import requires a sealed completed boundary')
    state=_restore_actor_store(path,state,meta);validate_replay_state(state,cfg)
    return state,cfg,environment,old['observation'],dict(checkpoint=str(path.resolve()),
        seal_sha256=sha(path/'seal.json'),actor_hash=K.c.digest(state['actor']),critic_hash=K.critic_hash(state),
        mode='pinned_new_task_weights_only',changed_adapter_sources=changed,
        protected_kernels_byte_identical=True,old_replay_imported=False,old_readiness_imported=False)
