"""Sealed transfers; legacy bases migrate only through explicit realignment."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import jax
from . import kernels as K
from .runtime import source_fingerprints
from .storage import save_state,load_state,save_npz,write_json,read,seal,verify,sha


def contract(cfg,env_cfg,observation):
    solver=('Euler endpoints' if cfg.flow_solver_steps is None else
            f'{cfg.flow_solver_method} {cfg.flow_solver_steps} endpoints; velocity nfe={cfg.nfe}')
    return dict(algorithm=asdict(cfg),environment=asdict(env_cfg),observation=observation,
        numerical_sources=K.RECEIPTS,sources=source_fingerprints(),
        actions='steering,throttle_brake; tanh '+solver,
        noise='independent standard Gaussian per decision',normalization='native plus registered neighbor encoding')


def export_bundle(path,state,cfg,env_cfg,observation,x,provenance,replay=None):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    noise=np.asarray(jax.random.normal(jax.random.PRNGKey(cfg.seed+19091),(len(x),32,2)))
    actions=K.endpoints(state['actor'],np.asarray(x),noise,cfg)
    save_state(path/'before_optimizer_switch.npz',state,dict(stage='B_complete'))
    imported=dict(state,actor_opt=K.c.adam_init(state['actor']))
    save_state(path/'state.npz',imported,dict(actor_hash=K.c.digest(state['actor']),stage='C_initial'))
    save_npz(path/'action_identity.npz',x=x,noise=noise,actions=actions)
    write_json(path/'contract.json',contract(cfg,env_cfg,observation))
    write_json(path/'provenance.json',dict(provenance,actor_hash=K.c.digest(state['actor']),
        prior_hash=K.c.digest(state['prior']),critic_hash=K.critic_hash(state),
        actor_optimizer='reset_once_at_A_B_to_C_objective_boundary',
        risk_optimizer='explicit_realignment_reset_if_migrated_otherwise_inherit',
        q_optimizer='reset_at_alignment_start_then_inherit',action_atol=1e-6))
    if replay is not None:save_npz(path/'ordinary_replay.npz',**replay)
    seal(path)
    return path


def _load_checked(path,cfg,provenance):
    state,_=load_state(path/'state.npz')
    if K.c.digest(state['actor'])!=provenance['actor_hash'] or K.c.digest(state['prior'])!=provenance['prior_hash']:
        raise ValueError('Base actor or fixed prior changed')
    if K.critic_hash(state)!=provenance['critic_hash']:raise ValueError('Aligned evaluators changed')
    with np.load(path/'action_identity.npz',allow_pickle=False) as data:
        actual=K.endpoints(state['actor'],data['x'],data['noise'],cfg)
        error=float(np.max(np.abs(actual-data['actions'])))
    if error>provenance['action_atol']:raise ValueError('Imported actor action mapping changed')
    return state,error


def import_bundle(path,cfg,env_cfg,observation,allow_unqualified=False):
    path=Path(path);verify(path)
    expected=json.loads(json.dumps(contract(cfg,env_cfg,observation)))
    if read(path/'contract.json')!=expected:
        raise ValueError('Base contract mismatch; use explicit realignment migration, never bypass this check')
    provenance=read(path/'provenance.json')
    if not provenance['qualified'] and not allow_unqualified:raise ValueError('Base/evaluator evidence insufficient for formal comparison')
    state,error=_load_checked(path,cfg,provenance)
    return state,dict(path=str(path.resolve()),seal_sha256=sha(path/'seal.json'),
        action_max_abs_error=error,provenance=provenance,kind='aligned_base_checkpoint')


# Exact old kernel hash read from the sealed 08fedd10 long-run contracts.
LEGACY_KERNEL_SHA256='51ea3503d81ecc7e0363e397aa6c0c1e7fc520985d69cd7d382d12237ea5130d'
NEW_FIELDS={'target_solver','target_kl','target_min_temperature','cfm_reference_weight',
            'occupancy_nll_weight','flow_solver_steps','flow_solver_method',
            'replay_cfm_cross_particle_guard'}


def import_for_realignment(path,cfg,env_cfg,observation):
    """Keep the old actor/prior, never inherit a pass or disable source checks.

    Accept only the audited compact-v1 kernel or this exact current source set.
    Environment, observation, old algorithm fields, upstream numerics and saved
    action identity must all match. New evaluator/target settings are recorded.
    """
    path=Path(path);verify(path)
    old=read(path/'contract.json');expected=json.loads(json.dumps(contract(cfg,env_cfg,observation)))
    # This migration validates the old deployed action mapping. Solver and
    # guard extensions may only be absent at their byte-preserving defaults.
    if (cfg.flow_solver_steps is not None or cfg.flow_solver_method!='euler'
            or cfg.replay_cfm_cross_particle_guard):
        raise ValueError('Legacy base migration requires original action/guard defaults')
    for key in ('environment','observation','actions','noise','normalization'):
        if old.get(key)!=expected[key]:raise ValueError('Realignment cannot change '+key)
    legacy=old.get('sources',{}).get('kernels.py')==LEGACY_KERNEL_SHA256
    if not legacy and old.get('sources')!=expected['sources']:
        raise ValueError('Unaudited migration source; refuse to reuse the actor')
    for name in ('environment.py','observation.py','sources.py'):
        if old['sources'].get(name)!=expected['sources'].get(name):raise ValueError('Actor/environment mapping source changed: '+name)
    for name,value in old['algorithm'].items():
        if name not in NEW_FIELDS and expected['algorithm'].get(name)!=value:
            raise ValueError('Realignment cannot silently change existing algorithm field '+name)
    if set(expected['algorithm'])-set(old['algorithm'])-NEW_FIELDS:
        raise ValueError('Unknown algorithm extension in migration')
    for name,receipt in expected['numerical_sources'].items():
        if name!='driving_revision' and old['numerical_sources'].get(name)!=receipt:
            raise ValueError('Pinned numerical mapping differs: '+name)
    provenance=read(path/'provenance.json');state,error=_load_checked(path,cfg,provenance)
    actor_before=K.c.digest((state['actor'],state['actor_opt'],state['prior']))
    state=dict(state,q_opt=K.c.adam_init(state['q']),risk_opt=K.c.adam_init(state['risk'],cfg.heads))
    if K.c.digest((state['actor'],state['actor_opt'],state['prior']))!=actor_before:raise AssertionError('Migration changed frozen actor/prior')
    return state,dict(kind='explicit_realignment_migration',path=str(path.resolve()),
        seal_sha256=sha(path/'seal.json'),action_max_abs_error=error,provenance=provenance,
        old_qualified=provenance['qualified'],qualified_in_new_protocol=False,
        evaluator_optimizer_reset=True,old_kernel_sha256=old['sources']['kernels.py'],
        new_fields={k:expected['algorithm'][k] for k in sorted(NEW_FIELDS)})
