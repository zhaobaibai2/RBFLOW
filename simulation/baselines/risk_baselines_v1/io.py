"""Strict baseline checkpoints, source identities and actual interaction ledgers."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import numpy as np
from toydrive.storage import read,write_json,sha,save_state,load_state,save_npz,seal,verify

ROOT=Path(__file__).resolve().parents[1]
BASE_COMMIT='59d3ecb59f1ae9625cf8b196a611c0166f43634e'


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def state_hash(state):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,dict):
            for k in sorted(v):h.update(k.encode());visit(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode())
            for x in v:visit(x)
        else:
            a=np.asarray(v);h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    visit(state);return h.hexdigest()


def sources():
    paths=list(Path(__file__).parent.glob('*.py'))
    for folder in ('task_scenarios_v1','task_learning_v1'):
        paths.extend((ROOT/folder).glob('*.py'))
    paths.extend(ROOT/'toydrive'/p for p in ('storage.py','transitions.py','observation.py','runtime.py','online_safety.py'))
    paths.append(ROOT/'scripts/run_risk_baselines.py')
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}


def resolve(path):
    p=Path(path);return p.resolve() if p.is_absolute() else (ROOT/p).resolve()


def new_output(path):
    p=resolve(path)
    if not p.is_relative_to((ROOT/'runs/risk_baselines_v1').resolve()):
        raise ValueError('Outputs must be new directories under ToyDrive/runs/risk_baselines_v1')
    p.mkdir(parents=True,exist_ok=False);return p


def read_requirements():
    return (ROOT/'RUN_REQUIREMENTS.md').read_text(encoding='utf-8')


def ledger(root,limit,prior=()):
    from toydrive.online_safety import read_journal
    paths={p.resolve() for r in (root,*prior) for p in Path(r).rglob('*.journal.json')}
    rows=[dict(path=str(p),**read_journal(p,int(read(p)['cap']))) for p in sorted(paths)]
    result=dict(lower=sum(r['lower'] for r in rows),upper=sum(r['upper'] for r in rows),
        exact=all(r['exact'] for r in rows),limit=limit,journals=rows,failures_included=True)
    write_json(Path(root)/'budget.json',result)
    if result['upper']>limit:raise RuntimeError('Cumulative control-attempt budget exceeded')
    return result


def save_checkpoint(path,state,replay,cfg,env_cfg,progress,plan,provenance):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    for leaf in _leaves(state):
        if not np.isfinite(np.asarray(leaf)).all():raise FloatingPointError('Nonfinite model/optimizer state')
    save_state(path/'state.npz',state,dict(schema='risk-baseline-state-v1'))
    if replay is not None:save_npz(path/'replay.npz',**replay)
    schema='risk-baseline-acceptance-checkpoint-v1' if plan.get('acceptance') else 'risk-baseline-checkpoint-v1'
    write_json(path/'contract.json',dict(schema=schema,algorithm=asdict(cfg),
        environment=asdict(env_cfg),plan=plan,plan_hash=digest(plan),sources=sources(),
        provenance=provenance,state_hash=state_hash(state),has_replay=replay is not None))
    write_json(path/'progress.json',progress);seal(path)


def _leaves(v):
    if isinstance(v,dict):
        for x in v.values():yield from _leaves(x)
    elif isinstance(v,(list,tuple)):
        for x in v:yield from _leaves(x)
    else:yield v


def load_checkpoint(path,expected_plan=None):
    from .config import AgentConfig
    from task_scenarios_v1.environment import TaskEnvConfig
    from toydrive.transitions import validate_transitions
    path=Path(path);verify(path);c=read(path/'contract.json')
    expected_schema='risk-baseline-acceptance-checkpoint-v1' if c['plan'].get('acceptance') else 'risk-baseline-checkpoint-v1'
    if c['schema']!=expected_schema or c['sources']!=sources():
        raise ValueError('Checkpoint schema/source mismatch; no relaxed loader')
    if expected_plan is not None and c['plan_hash']!=digest(expected_plan):raise ValueError('Changed resume plan')
    state,meta=load_state(path/'state.npz')
    if meta['schema']!='risk-baseline-state-v1' or state_hash(state)!=c['state_hash']:
        raise ValueError('Complete state identity mismatch')
    replay=None
    if c['has_replay']:
        with np.load(path/'replay.npz',allow_pickle=False) as f:replay={k:f[k].copy() for k in f.files}
        validate_transitions(replay)
    environment=dict(c['environment'])
    environment['families']=tuple(environment['families'])
    return state,replay,AgentConfig(**c['algorithm']),TaskEnvConfig(**environment),read(path/'progress.json'),c
