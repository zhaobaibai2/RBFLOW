"""One fixed-budget cell of the early-critic × M-step offline matrix.

All old trajectory/checkpoint inputs are read only. New state snapshots contain
no replay copy: the immutable manifest is reloaded for recovery. No simulator
is instantiated, and no branch follow-up is inferred from historical labels.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_episodes(entries, obs_dim, *, verify_sha=True):
    from toydrive.transitions import FIELDS, METADATA_FIELDS, validate_transitions
    blocks = []
    for entry in entries:
        path = Path(entry['path'])
        if verify_sha and sha(path) != entry['sha256']:
            raise ValueError('Archived episode SHA mismatch: ' + str(path))
        with np.load(path, allow_pickle=False) as archive:
            block = {name: archive[name] for name in archive.files}
        if validate_transitions(block, obs_dim) != entry['transitions']:
            raise ValueError('Episode length changed: ' + str(path))
        blocks.append(block)
    columns = FIELDS | (METADATA_FIELDS & set.intersection(*(set(b) for b in blocks)))
    joined = {name: np.concatenate([b[name] for b in blocks]) for name in columns}
    validate_transitions(joined, obs_dim)
    return joined, blocks


def parent_interval(values, seed):
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(values), size=(1000, len(values)))
    return dict(mean=float(values.mean()), ci95=np.quantile(values[picks].mean(1),
        [.025, .975]).tolist(), parents=len(values), lower_is_better=True)


def network_rms(left, right):
    import jax
    a, b = jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)
    total = sum(float(np.square(np.asarray(x-y)).sum()) for x, y in zip(a, b))
    count = sum(np.asarray(x).size for x in a)
    return float(np.sqrt(total / count))


def evaluator_metrics(state, dev, cfg, *, seed, sample_limit=4096):
    """Observed H=1 labels for all DEV rows; bootstrap residuals are proxies."""
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.replay_kernels import first_event_target
    n = len(dev['x'])
    probabilities, qvalues = [], []
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        x, a = jnp.asarray(dev['x'][start:stop]), jnp.asarray(dev['action'][start:stop])
        curve = K.cumulative_members(state['risk'], state['prior'], x, a,
                                     cfg, state['risk_calibration'])
        probabilities.append(np.asarray(curve[..., 0].mean(-1)))
        qvalues.append(np.asarray(K.c.q_score(state['q'], x, a)))
    p = np.clip(np.concatenate(probabilities).astype(np.float64), 1e-8, 1-1e-8)
    q = np.concatenate(qvalues).astype(np.float64)
    y = np.asarray(dev['event'], np.float64)
    ids = np.random.default_rng(seed + 6251).choice(n, min(n, sample_limit), replace=False)
    x, a = jnp.asarray(dev['x'][ids]), jnp.asarray(dev['action'][ids])
    can = np.asarray(dev['bootstrap_allowed'][ids], bool)
    complete = (np.asarray(dev['event'][ids], bool) |
                np.asarray(dev['safe_terminal'][ids], bool) | can)
    nx = jnp.asarray(np.where(can[:, None], dev['next_x'][ids], 0.), jnp.float32)
    z = jax.random.normal(jax.random.PRNGKey(seed + 6252), (len(ids), 4, 2))
    next_actions = K.endpoints(state['actor'], nx, z, cfg)
    next_x = jnp.broadcast_to(nx[:, None], (len(ids), 4, cfg.obs_dim))
    q_next = np.asarray(K.c.q_score(state['target_q'], next_x,
                                   jnp.asarray(next_actions)).mean(1))
    q_target = np.asarray(dev['reward'][ids]) + cfg.gamma * np.where(can, q_next, 0.)
    q_residual = q[ids] - q_target
    next_curve = K.cumulative_members(state['target_risk'], state['prior'],
        next_x, jnp.asarray(next_actions), cfg, state['risk_calibration'])
    target_cdf = np.asarray(first_event_target(
        next_curve, np.asarray(dev['event'][ids]),
        np.asarray(dev['safe_terminal'][ids]), can))
    current_cdf = np.asarray(K.cumulative_members(state['risk'], state['prior'],
        x, a, cfg, state['risk_calibration']))
    risk_residual = current_cdf - target_cdf
    return dict(scope='historical executed one-step actions; fixed DEV scenes',
        transitions=n, scenes=len(np.unique(np.rec.fromarrays(
            [dev['episode_id']], names='episode'))),
        positive=int(y.sum()), negative=int(n-y.sum()),
        event_prevalence=float(y.mean()), brier=float(np.mean((p-y)**2)),
        nll=float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),
        always_zero_brier=float(y.mean()),
        mean_predicted_event=float(p.mean()), mean_q=float(q.mean()),
        bootstrap_rows=len(ids), bootstrap_complete_rows=int(complete.sum()),
        q_bootstrap_abs_residual=float(np.mean(np.abs(q_residual[complete])))
            if complete.any() else None,
        risk_bootstrap_cdf_abs_residual=float(np.mean(np.abs(risk_residual[complete])))
            if complete.any() else None,
        q_target_rms=network_rms(state['q'], state['target_q']),
        risk_target_rms=network_rms(state['risk'], state['target_risk']),
        historical_multistep_followup='UNAVAILABLE_POLICY_MISMATCH',
        risk_action_ranking='UNAVAILABLE_NO_PAIRED_ACTION_OUTCOMES',
        residuals_are_self_consistency_not_ground_truth=True)


def compare_distribution(before, after, frozen_target, cfg, scales, probe_round,
                         bootstrap_seed):
    import jax
    from toydrive import kernels as K
    from toydrive.endpoint_mstep import weighted_mmd2
    from toydrive.learning import weighted_energy
    x = frozen_target.arrays['x']
    z = jax.random.normal(jax.random.fold_in(
        jax.random.PRNGKey(cfg.seed + 81673), probe_round),
        frozen_target.arrays['noise'].shape)
    values = {}
    for label, model in (('before', before), ('after', after)):
        generated = K.endpoints(model['actor'], x, z, cfg)
        values[label] = dict(
            mmd2=np.asarray(weighted_mmd2(generated,
                frozen_target.arrays['target'], frozen_target.arrays['p'], scales)),
            energy=np.asarray(weighted_energy(frozen_target.arrays['target'],
                frozen_target.arrays['p'], generated)),
            longitudinal_std=np.asarray(generated[..., 1]).std(1))
    return dict(target_hash=frozen_target.array_hash, probe_hash=K.c.digest(z),
        target_tv=float(np.mean(.5 * np.abs(np.asarray(frozen_target.arrays['p'])
            - 1 / cfg.particles).sum(1))),
        mmd2=parent_interval(values['after']['mmd2'] - values['before']['mmd2'],
                             bootstrap_seed),
        energy=parent_interval(values['after']['energy'] - values['before']['energy'],
                               bootstrap_seed + 1),
        longitudinal_std_change=float(np.mean(values['after']['longitudinal_std']
                                          - values['before']['longitudinal_std'])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--cell', choices='ABCD', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.environ['TOYDRIVE_ENV_WORKERS'] = '0'
    from toydrive.runtime import configure
    runtime = configure('cuda')
    import jax
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.endpoint_mstep import frozen_kernel_scales
    from toydrive.experimental_mstep import fit_mstep, warm_start_experiment, policy_identity
    from toydrive.replay_kernels import (fit_replay_evaluators, build_target_from_states,
                                         validate_replay_state)
    from toydrive.replay_diagnostics import target_diagnostics
    from toydrive.next_stage_schedule import build_schedule, schedule_counts
    from toydrive.storage import write_json, save_state, load_state, save_npz, read

    root = Path(__file__).resolve().parents[1]
    registration = json.loads(args.registration.read_text())
    manifest = json.loads(args.manifest.read_text())
    reg_sha, manifest_sha = sha(args.registration), sha(args.manifest)
    if (registration['schema'] != 'toydrive-next-stage-offline-2x2-v1'
            or manifest['registration_sha256'] != reg_sha
            or args.seed not in registration['seeds']
            or runtime['jax_backend'] != 'gpu'
            or runtime['environment_workers'] != 0):
        raise ValueError('Registration, manifest, seed or zero-environment CUDA contract mismatch')
    cell = registration['cells'][args.cell]
    schedule = build_schedule(order=cell['schedule'],
        total_critic=registration['critic_updates_total'],
        pretrain_or_tail=registration['critic_pretrain_or_tail_updates'],
        blocks=registration['actor_blocks'],
        critic_per_block=registration['critic_updates_per_actor_block'],
        chunk=registration['critic_chunk'])
    source = root / 'runs' / registration['source'].replace('<seed>', str(args.seed))
    old_cfg = Algorithm(**read(source / 'contract.json')['algorithm'])
    cfg = replace(old_cfg, parents=registration['actor_states_per_block'],
        actor_steps=registration['actor_gradient_steps_per_block'],
        flow_solver_steps=registration['solver_steps'],
        flow_solver_method=registration['solver_method'])
    if cfg.particles != registration['candidate_actions_per_state'] or cfg.nfe != registration['velocity_nfe']:
        raise ValueError('Candidate/velocity registration differs from sealed base')
    max_cell_bytes = registration['max_new_output_bytes'] // (
        len(registration['seeds']) * len(registration['cells']))
    state, env, observation, source_receipt = warm_start_experiment(source, cfg)
    initial_state_hash = K.c.digest(state)
    data = manifest['seeds'][str(args.seed)]
    train, _ = load_episodes(data['train'], cfg.obs_dim)
    dev, dev_blocks = load_episodes(data['dev'], cfg.obs_dim)
    if len(train['x']) != data['train_transitions'] or len(dev['x']) != data['dev_transitions']:
        raise ValueError('Manifest transition total changed')
    dev_states = np.asarray([block['x'][len(block['x']) // 2]
                             for block in dev_blocks], np.float32)
    if len(dev_states) != registration['dev_distinct_scenes']:
        raise ValueError('DEV parent scene count changed')
    output = args.out.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError('Never overwrite an offline cell')
    if not output.exists() and args.resume:
        raise FileNotFoundError('No previous cell to resume')
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(output.parent).free
        if free < registration['max_new_output_bytes'] + 2 * 1024**3:
            raise OSError('Insufficient disk for registered output budget')
        output.mkdir(parents=True)
        write_json(output / 'registration.json', dict(
            schema='next-stage-offline-cell-v1', seed=args.seed, cell=args.cell,
            registration_sha256=reg_sha, manifest_sha256=manifest_sha,
            config=asdict(cfg), source=source_receipt, runtime=runtime,
            source_state_hash=initial_state_hash, source_policy_identity=policy_identity(
                state, cfg, observation), environment_steps=0,
            source_trajectory_archive_is_read_only=True))
        progress = dict(schema='next-stage-cell-progress-v1', status='RUNNING',
            completed=0, events=[], environment_steps=0,
            online_training_steps=0, source_state_hash=initial_state_hash,
            initial_evaluator=evaluator_metrics(state, dev, cfg, seed=args.seed))
        write_json(output / 'result.json', progress)
    else:
        old = read(output / 'registration.json')
        if (old['registration_sha256'] != reg_sha or old['manifest_sha256'] != manifest_sha
                or old['source_state_hash'] != initial_state_hash):
            raise ValueError('Resume source or registered data changed')
        progress = read(output / 'result.json')
        if (output / 'latest_state.npz').exists():
            state, meta = load_state(output / 'latest_state.npz')
            validate_replay_state(state, cfg)
            if (meta['registration_sha256'] != reg_sha or meta['manifest_sha256'] != manifest_sha
                    or meta['seed'] != args.seed or meta['cell'] != args.cell):
                raise ValueError('Resume state contract changed')
            if progress['completed'] > meta['completed']:
                progress['events'] = progress['events'][:meta['completed']]
                progress['completed'] = meta['completed']
            elif progress['completed'] < meta['completed']:
                raise ValueError('Resume state advanced beyond its recorded evidence')
            if int(state['replay_updates']) != schedule_counts(schedule, meta['completed'])['critic_updates']:
                raise ValueError('Resume critic update count mismatch')
        elif progress['completed'] != 0:
            raise ValueError('Resume has recorded updates but no state')
        if progress['status'] == 'COMPLETE':
            print(args.seed, args.cell, 'already complete', flush=True)
            return
    try:
        for step_index in range(progress['completed'], len(schedule)):
            kind, phase, block, dose = schedule[step_index]
            counts_before = schedule_counts(schedule, step_index)
            if int(state['replay_updates']) != counts_before['critic_updates']:
                raise AssertionError('Critic update count diverged before registered step')
            if kind == 'critic':
                actor_before = K.c.digest((state['actor'], state['actor_opt'], state['key']))
                state, logs = fit_replay_evaluators(state, train, cfg,
                    updates=dose, batch_size=registration['critic_batch_size'],
                    next_actions=registration['next_actions'])
                if K.c.digest((state['actor'], state['actor_opt'], state['key'])) != actor_before:
                    raise AssertionError('Critic-only phase changed actor, optimizer or actor RNG')
                event = dict(step_index=step_index, kind=kind, phase=phase, block=block,
                    dose=dose, critic_updates=int(state['replay_updates']),
                    mean_risk_loss=float(np.mean(logs[:, 0])),
                    mean_q_loss=float(np.mean(logs[:, 1])),
                    source_actor_unchanged=True)
                if (step_index + 1 == len(schedule) or
                    schedule[step_index + 1][0] == 'actor' or
                    (phase == 'pretrain' and schedule[step_index + 1][1] != 'pretrain') or
                    (phase == 'tail' and step_index + 1 == len(schedule))):
                    event['evaluator'] = evaluator_metrics(state, dev, cfg, seed=args.seed)
            else:
                if counts_before['actor_blocks'] != block:
                    raise AssertionError('Actor block index drift')
                ids = np.random.default_rng(np.random.SeedSequence(
                    [args.seed, block, 0x535441])).choice(len(train['x']), cfg.parents,
                                                            replace=False)
                x = np.asarray(train['x'][ids], np.float32)
                before = state
                frozen = K.c.digest(tuple(before[name] for name in (
                    'q', 'risk', 'target_q', 'target_risk', 'prior', 'risk_calibration',
                    'replay_key', 'replay_updates')))
                target = build_target_from_states(before, x, cfg, 'full_cfm', block)
                scales = frozen_kernel_scales(target.arrays['target'])
                state, logs, receipt = fit_mstep(before, target, cfg, 'full_cfm',
                                                  block, cell['mstep_kind'])
                if K.c.digest(tuple(state[name] for name in (
                    'q', 'risk', 'target_q', 'target_risk', 'prior', 'risk_calibration',
                    'replay_key', 'replay_updates'))) != frozen:
                    raise AssertionError('Actor block changed fixed evaluator')
                train_bank = build_target_from_states(before, x, cfg, 'full_cfm', 1000 + block)
                train_comparison = compare_distribution(before, state, train_bank, cfg,
                    scales, 3000 + block, args.seed + 80 + block)
                dev_comparisons = []
                for index in range(registration['dev_candidate_banks_final']
                                   if block == registration['actor_blocks']-1 else 1):
                    dev_bank = build_target_from_states(
                        before, dev_states, cfg, 'full_cfm', 2000 + 100 * block + index)
                    dev_comparisons.append(compare_distribution(before, state,
                        dev_bank, cfg, scales, 4000 + 100 * block + index,
                        args.seed + 400 + block * 10 + index))
                old_actions = np.asarray(target.arrays['target'])
                new_actions = np.asarray(K.endpoints(state['actor'], x,
                                          target.arrays['noise'], cfg))
                movement = new_actions - old_actions
                event = dict(step_index=step_index, kind=kind, phase=phase, block=block,
                    critic_updates=int(state['replay_updates']),
                    critic_hash=frozen, policy_before=policy_identity(before,cfg,observation),
                    policy_after=policy_identity(state,cfg,observation),
                    target_hash=target.array_hash,
                    target_diagnostics=target_diagnostics(target.arrays,cfg.risk_price),
                    actor_receipt=receipt, learner_log_columns=receipt['log_columns'],
                    learner_first=np.asarray(logs[0]).tolist() if len(logs) else None,
                    learner_last=np.asarray(logs[-1]).tolist() if len(logs) else None,
                    train_independent=train_comparison,
                    historical_dev=dev_comparisons,
                    endpoint_rms=float(np.sqrt(np.mean(movement**2))),
                    endpoint_max_abs=float(np.abs(movement).max()),
                    old_steering_range=[float(old_actions[...,0].min()),
                                        float(old_actions[...,0].max())],
                    new_steering_range=[float(new_actions[...,0].min()),
                                        float(new_actions[...,0].max())],
                    old_longitudinal_range=[float(old_actions[...,1].min()),
                                            float(old_actions[...,1].max())],
                    new_longitudinal_range=[float(new_actions[...,1].min()),
                                            float(new_actions[...,1].max())])
                block_dir = output / 'actor_blocks' / f'{block:02d}'
                block_dir.mkdir(parents=True, exist_ok=True)
                save_npz(block_dir / 'target.npz', **target.arrays)
                write_json(block_dir / 'receipt.json', event)
                save_npz(block_dir / 'learner.npz', values=logs)
            progress['events'].append(event)
            progress['completed'] = step_index + 1
            progress['counts'] = schedule_counts(schedule, progress['completed'])
            write_json(output / 'result.json', progress)
            save_state(output / 'latest_state.npz', state,
                dict(registration_sha256=reg_sha, manifest_sha256=manifest_sha,
                     seed=args.seed, cell=args.cell, completed=progress['completed'],
                     source_state_hash=initial_state_hash))
            if kind == 'actor':
                save_state(block_dir / 'state.npz', state,
                           dict(block=block, critic_updates=int(state['replay_updates'])))
            if step_index % 7 == 0 or kind == 'actor':
                print(args.seed, args.cell, progress['completed'],
                      progress['counts'], flush=True)
            if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > max_cell_bytes:
                raise OSError('Registered per-cell share of global output budget exceeded')
        progress['status'] = 'COMPLETE'
        progress['final_actor_hash'] = K.c.digest(state['actor'])
        progress['final_critic_hash'] = K.critic_hash(state)
        progress['final_policy_identity'] = policy_identity(state, cfg, observation)
        progress['final_evaluator'] = evaluator_metrics(state, dev, cfg, seed=args.seed)
        progress['training_data_events'] = data['train_events']
        progress['dev_data_events'] = data['dev_events']
        progress['new_environment_steps'] = 0
        progress['output_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        write_json(output / 'result.json', progress)
    except Exception as error:
        progress['status'] = 'FAILED'
        progress['error'] = repr(error)
        progress['traceback'] = traceback.format_exc()
        write_json(output / 'result.json', progress)
        raise


if __name__ == '__main__':
    main()
