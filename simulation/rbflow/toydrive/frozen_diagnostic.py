"""Explicit CPU-only frozen-policy candidate follow-up; never used for training.

Read RUN_REQUIREMENTS.md first. This is a diagnostic, not a three-GPU training
campaign. Real environment steps are incurred ONLY when explicitly invoked.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import traceback
import numpy as np
from .replay_diagnostics import probability_diagnostics

_WORKER = None


def _init(snapshot, algorithm, environment, observation):
    from .runtime import configure
    configure('cpu')
    from .config import Algorithm, Environment
    from .environment import RoadEnv
    from .storage import load_state
    import atexit
    global _WORKER
    state, _ = load_state(snapshot)
    env = RoadEnv(Environment(**environment), budget=None)
    _WORKER = env, state, Algorithm(**algorithm), observation
    atexit.register(env.close)


def _one(task):
    i, scene, repeats = task
    env, state, cfg, observation = _WORKER
    before = dict(env.attempts)
    try:
        import jax
        import jax.numpy as jnp
        from . import kernels as K
        from .collect import episode, key_for
        from .environment import replay_prefix
        env.phase = 'diagnostic_occupancy'
        trace, _ = episode(env, state, cfg, scene, stream=735101)
        if json.loads(json.dumps(env.obs_contract)) != observation:
            raise ValueError('Live observation contract differs from frozen checkpoint')
        # Uniform age selection: no outcome selection, no "best failure" mining.
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, scene['seed'], 735102]))
        age = int(rng.integers(len(trace['observations'])))
        x = np.asarray(trace['observations'][age], np.float32)
        prefix = trace['actions'][:age]; fingerprints = trace['fingerprints'][:age+1]
        noise = jax.random.normal(key_for(cfg.seed, 735103, i), (cfg.particles, 2))
        xx = jnp.broadcast_to(jnp.asarray(x), (cfg.particles, cfg.obs_dim))
        actions = np.asarray(K.c.flow(state['actor'], xx, noise, cfg))
        q = np.asarray(K.c.q_score(state['q'], xx, jnp.asarray(actions)))
        upper, mean, std = map(np.asarray, K.a.risk_components(state['risk'], state['prior'],
            xx, jnp.asarray(actions), cfg, state['risk_calibration']))
        y = np.zeros((repeats, cfg.particles, cfg.horizon), bool)
        known = np.zeros_like(y); exposure = np.zeros((repeats, cfg.particles), np.int32)
        replay_error = 0.
        for rep in range(repeats):
            for j, first in enumerate(actions):
                env.phase = 'diagnostic_prefix'
                replay_error = max(replay_error, replay_prefix(env, scene['seed'], scene['family'], prefix, fingerprints))
                env.phase = 'diagnostic_followup'; obs = env.obs.copy()
                for t in range(cfg.horizon):
                    action = first if t == 0 else K.act(state, obs, cfg, key_for(cfg.seed, 735104, i, rep, t))
                    obs, _, term, trunc, info = env.step(action)
                    exposure[rep, j] = t+1; known[rep, j, t] = True
                    if info['unsafe']:
                        y[rep, j, t:] = True; known[rep, j, :] = True; break
                    if term:
                        if not info['arrive_dest']: raise ValueError('Unclassified diagnostic terminal')
                        known[rep, j, :] = True; break
                    if trunc: break  # Unknown future bins remain unknown, never safe-filled.
        row = dict(x=x, actions=actions, noise=np.asarray(noise), q=q, upper=upper,
                   mean=mean, std=std, actual=y, known=known, exposure=exposure)
        meta = dict(scene=scene, age=age, actor_hash=K.c.digest(state['actor']),
            critic_hash=K.critic_hash(state), replay_max_abs_error=replay_error,
            pid=os.getpid(), data_role='diagnostic', continuation='same_frozen_raw_flow',
            candidate_support='iid_current_Raw; no uniform intervention inserted')
        payload = dict(arrays=row, metadata=meta); error = None
    except BaseException:
        payload = None; error = traceback.format_exc()
    return dict(index=i, payload=payload, error=error,
                attempted={k: v-before.get(k, 0) for k, v in env.attempts.items()})


def _ranking(prediction, truth, complete):
    correct = 0.; count = 0; parents = 0; ties = 0
    for p, y, k in zip(prediction, truth, complete):
        used = False
        for j in range(len(p)):
            for l in range(j):
                if not (k[j] and k[l]) or abs(y[j]-y[l]) <= 1e-12: continue
                sign = (p[j]-p[l])*(y[j]-y[l]); count += 1; used = True
                correct += 1. if sign > 0 else .5 if sign == 0 else 0.
                ties += int(sign == 0)
        parents += int(used)
    return dict(informative_pairs=count, informative_parents=parents, prediction_ties=ties,
                accuracy_with_half_credit_for_ties=correct/count if count else None)


def summarize(arrays, cfg):
    from .learning import temperature_target
    from . import kernels as K
    q, u, mean = arrays['q'], arrays['upper'], arrays['mean']
    risk = np.asarray(K.a.priority_from_curve(u, cfg))
    probability_priority = np.asarray(K.a.priority_from_curve(mean, cfg))
    # Solve once on the entire parent bank, NOT separate temperatures per parent.
    weights = {}; temperatures = {}
    for name, score in (('q_only', q), ('mean_risk', q-cfg.risk_price*probability_priority),
                        ('full_u', q-cfg.risk_price*risk)):
        if cfg.target_solver == 'kl':
            p, receipt = temperature_target(score, cfg.target_kl, cfg.target_min_temperature)
            temperatures[name] = receipt['temperature']
        else:
            logits = (score-score.max(-1, keepdims=True))/cfg.temperature
            p = np.exp(logits); p /= p.sum(-1, keepdims=True); temperatures[name] = cfg.temperature
        weights[name] = p
    y, k = arrays['actual'], arrays['known']  # parent, repeat, candidate, horizon
    terminal = y[..., -1]; terminal_known = k[..., -1]
    complete = terminal_known.all(axis=1)
    truth = terminal.mean(axis=1)
    all_y = y.mean(axis=1)
    estimates = {}
    for name, p in dict(uniform=np.full_like(q, 1./q.shape[1]), **weights).items():
        unknown_mass = (p * ~complete).sum(-1)
        lower = (p * np.where(complete, truth, 0.)).sum(-1)
        estimates[name] = dict(per_parent_lower=lower.tolist(), per_parent_upper=(lower+unknown_mass).tolist(),
            unknown_weight=unknown_mass.tolist(), predicted_mean_risk=(p*mean[..., -1]).sum(-1).tolist(),
            predicted_u_priority=(p*risk).sum(-1).tolist(),
            note='Bounds cover missing follow-up labels only; not statistical confidence bounds')
    bins = {}
    for h in (0, 9, 19, 39):
        prediction = np.broadcast_to(mean[:, None, :, h], y[..., h].shape)
        bins[str(h+1)] = probability_diagnostics(prediction, y[..., h], k[..., h])
    target = dict(weights=weights, temperatures=temperatures, observed_risk_estimates=estimates)
    ranking = dict(full_u_priority=_ranking(risk,
                       np.asarray(K.a.priority_from_curve(all_y, cfg)), k.all(axis=(1, 3))),
                   mean_terminal=_ranking(mean[..., -1], truth, complete),
                   upper_terminal=_ranking(u[..., -1], truth, complete),
                   mean_time_priority=_ranking(probability_priority,
                       np.asarray(K.a.priority_from_curve(all_y, cfg)), k.all(axis=(1, 3))))
    return dict(scope='fixed_actor_fixed_candidate_paired_followup; diagnostic_not_training',
        parents=len(q), candidates=q.shape[1], repeats=y.shape[1],
        complete_candidate_labels=int(complete.sum()), incomplete_candidate_labels=int((~complete).sum()),
        raw_candidates_with_observed_zero_events_per_parent=((truth == 0) & complete).sum(-1).tolist(),
        observed_zero_is_not_a_safety_guarantee=True, probability_by_horizon=bins,
        action_ranking=ranking, targets=target,
        ranking_evidence_available=ranking['mean_terminal']['informative_pairs'] > 0,
        safety_or_calibration_certificate=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.config.read_text())
    if set(spec) != {'families', 'parents', 'repeats', 'scene_namespace', 'max_environment_steps'}:
        raise ValueError('Explicit diagnostic configuration required')
    for name in ('parents', 'repeats', 'scene_namespace', 'max_environment_steps'):
        if type(spec[name]) is not int or spec[name] < 1: raise ValueError(name)
    families = spec['families']
    if not families or len(families) != len(set(families)) or not set(families) <= {'clear','static','dynamic','mixed'}:
        raise ValueError('Invalid diagnostic families')
    if not 20 <= spec['scene_namespace'] <= 2000: raise ValueError('Invalid diagnostic namespace')
    out = args.out.resolve(); checkpoint = args.checkpoint.resolve()
    runs = Path(__file__).resolve().parents[1]/'runs'
    if not out.is_relative_to(runs.resolve()) or out.is_relative_to(checkpoint) or 'diagnostic' not in out.name.lower():
        raise ValueError('New output under ToyDrive/runs with diagnostic in its name is required')
    out.mkdir(parents=True, exist_ok=False)
    from .runtime import configure
    runtime = configure('cpu')
    from dataclasses import asdict
    from . import kernels as K
    from .replay_checkpoint import load_diagnostic_state
    from .storage import save_state, save_npz, write_json, seal
    from .step_train_branch import compact_scenes
    state, cfg, env_cfg, observation, provenance = load_diagnostic_state(checkpoint)
    if not set(families) <= set(env_cfg.families): raise ValueError('Family absent from checkpoint environment')
    worst = spec['parents']*env_cfg.max_steps*(1+cfg.particles*spec['repeats'])
    if worst > spec['max_environment_steps']: raise ValueError('Diagnostic worst-case interaction ceiling exceeds budget')
    frozen = K.c.digest(state)
    snapshot = out/'frozen_state.npz'; save_state(snapshot, state, dict(data_role='diagnostic', **provenance))
    scenes = compact_scenes(cfg.seed, families, 7, 0, spec['parents'], spec['scene_namespace'])
    tasks = [(i, scene, spec['repeats']) for i, scene in enumerate(scenes)]
    write_json(out/'registration.json', dict(config=spec, runtime=runtime, provenance=provenance,
        scenes=scenes, data_role='diagnostic', training_updates=0, environment_workers=6,
        observation=observation, worst_case_environment_steps=worst,
        scope='new diagnostic stream; not a claim of historically unused test scenes'))
    rows = []; failures = []; attempts = {}; metadata = []
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    try:
        with ProcessPoolExecutor(max_workers=6, mp_context=get_context('spawn'), initializer=_init,
                initargs=(str(snapshot), asdict(cfg), asdict(env_cfg), observation)) as pool:
            for result in pool.map(_one, tasks):
                for key, value in result['attempted'].items(): attempts[key] = attempts.get(key, 0)+value
                if result['error']:
                    failures.append(result); continue
                payload = result['payload']; rows.append(payload['arrays']); metadata.append(payload['metadata'])
                save_npz(out/f"parent_{result['index']:04d}.npz", **payload['arrays'])
                write_json(out/f"parent_{result['index']:04d}.json", payload['metadata'])
        if failures: raise RuntimeError('Counterfactual collection failed; inspect failure.json')
        if K.c.digest(state) != frozen: raise AssertionError('Frozen diagnostics changed state')
        arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        report = summarize(arrays, cfg)
        write_json(out/'result.json', dict(report, attempted_steps=attempts,
            total_environment_steps=sum(attempts.values()), actual_worker_pids=sorted({m['pid'] for m in metadata}),
            source=provenance, training_updates=0, status='DIAGNOSTIC_COMPLETE_NOT_CERTIFIED'))
        seal(out)
    except BaseException:
        write_json(out/'failure.json', dict(error=traceback.format_exc(), worker_failures=failures,
            attempted_steps=attempts, completed_parents=len(rows), training_updates=0))
        raise
    return 0


if __name__ == '__main__': raise SystemExit(main())
