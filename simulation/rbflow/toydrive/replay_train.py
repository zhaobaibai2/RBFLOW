"""Online replay-v1 method loop, separate from legacy branch follow-up training."""
import json
import math
import os
from pathlib import Path
import traceback


def _one_step_nll(probability, event):
    from .online_safety import probability_probe
    return probability_probe(probability, event)['nll']


def worker(args, plan):
    if args.cpu_affinity:
        os.sched_setaffinity(0, {int(v) for v in args.cpu_affinity.split(',')})
    if os.environ.get('JAX_RANDOM_SEED_OFFSET', '0') != '0':
        raise ValueError('Replay protocol requires JAX_RANDOM_SEED_OFFSET=0')
    import numpy as np
    import jax
    from dataclasses import asdict, replace
    from .config import Algorithm, Environment, identity
    from .environment import RoadEnv
    from . import kernels as K
    from .rollouts import collect_rollouts
    from .evaluate import evaluate
    from .storage import write_json, save_state, save_npz, read, sha
    from .runtime import snapshot, source_fingerprints
    from .step_train_branch import compact_scenes
    external_rows = None
    external_probe = None
    external_tests = None
    if getattr(args, 'external_scenario_manifest', None):
        from .formal_scenarios import role_rows
        manifest_path = Path(args.external_scenario_manifest).resolve()
        external_rows = role_rows('TRAIN', manifest_path)
        external_probe = role_rows('PROBE', manifest_path)
        external_tests = role_rows('TEST_ID', manifest_path) + role_rows('TEST_STRESS', manifest_path)
        if len(external_rows) != 48 or len(external_probe) != 48 or len(external_tests) != 48:
            raise ValueError('External formal cohort must be TRAIN=48, PROBE=48, TEST_ID+TEST_STRESS=48')
    from .transitions import (REPLAY_PROTOCOL, TARGET_PROTOCOL, append_transition_replay,
        restore_training_manifest, replay_summary, sample_replay_states, validate_transitions)
    from .replay_kernels import fit_replay_evaluators, build_target_from_states, fit_replay_policy
    from .replay_checkpoint import warm_start, save_checkpoint, load_checkpoint
    from .replay_schedule import (SCHEDULE_PROTOCOL, init_schedule, validate_schedule,
        accrue_actor_credit, consume_actor_credit, validate_progress, exploration_receipt)
    from .replay_diagnostics import target_diagnostics, actor_transaction, projection_diagnostics
    from .experimental_mstep import warm_start_experiment, fit_mstep, policy_identity, LOG_COLUMNS
    from .next_stage_schedule import pilot_collection_quota
    from .next_stage_resume import save_pretrain_slot, load_pretrain_slot
    from .online_safety import evaluator_probe, StepJournal, JournaledEnv, remaining_updates

    jax.config.update('jax_default_prng_impl', 'threefry2x32')
    jax.config.update('jax_threefry_partitionable', False)
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    if jax.default_backend() != 'gpu':
        raise RuntimeError('Local replay training requires CUDA; CPU unit tests are not GPU training')
    if args.phase != 'improve' or args.method not in ('full_cfm', 'no_risk_cfm', 'uniform_refit_cfm', 'frozen_target_cfm', 'mean_risk_cfm'):
        raise ValueError('Replay-v1 supports full, Q-only, uniform-refit and frozen-target improvement')
    if args.seed not in plan['seeds']:
        raise ValueError('Seed absent from registration')
    workers = int(os.environ.get('TOYDRIVE_ENV_WORKERS', '6'))
    if workers != 6:
        raise ValueError('Local replay trainer requires six concurrent CPU environment workers')
    settings = plan['steps']; replay_settings = plan['replay']
    experiment = plan.get('next_stage')
    continuation = plan.get('continuation')
    fixed = plan.get('fixed_validation')
    fixed_registration = None
    if fixed:
        from .fixed_risk_validation import checked_plan
        fixed_registration = checked_plan(plan, args)
    fork_source = getattr(args, 'fork_checkpoint', None)
    if experiment and args.method not in ('full_cfm', 'no_risk_cfm', 'mean_risk_cfm'):
        raise ValueError('Next-stage pilot supports only Full and Q-only targets')
    if args.method == 'mean_risk_cfm' and not getattr(args, 'external_scenario_manifest', None) and not fixed and (not continuation or continuation['group'] != 'D'
            or not fork_source or not experiment or experiment['mstep_kind'] != 'endpoint_mmd_common'):
        raise ValueError('Mean Risk requires the explicit registered D full-state common-solver fork')
    if getattr(args, 'base_evaluation_only', False) and (
            not experiment or not experiment['integration_smoke'] or args.resume):
        raise ValueError('Base-only evaluation requires fresh registered integration smoke')
    if experiment and not getattr(args, 'external_scenario_manifest', None) and not args.training_manifest and not args.resume and not fork_source:
        raise ValueError('Next-stage pilot requires the registered early TRAIN manifest')
    actor_interval = validate_schedule(replay_settings, settings['update_chunk'])
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    actor_store = None
    if experiment:
        actor_store = Path(os.environ.get('TOYDRIVE_ACTOR_STORE', str(out / 'actor_store'))).resolve()
        if not actor_store.is_relative_to((Path(__file__).resolve().parents[1] / 'runs').resolve()):
            raise ValueError('Experimental actor store must stay under ToyDrive/runs')
    environment_config = Environment(**plan.get('environment', {}))
    if experiment and experiment['pilot_evaluation']:
        base_scenes = 0 if experiment['shared_base_result'] or continuation else experiment['base_evaluation_scenes']
        monitor_scenes = (experiment['monitor_evaluation_scenes'] if experiment['midpoint_evaluation']
                          and not getattr(args, 'base_evaluation_only', False) else 0)
        if fixed:
            monitor_scenes *= len(fixed_registration['monitor_steps'])
        final_scenes = 0 if getattr(args, 'base_evaluation_only', False) else experiment['final_evaluation_scenes']
        train_steps = 0 if getattr(args, 'base_evaluation_only', False) else settings['method_steps']
        pilot_budget = train_steps + (base_scenes + monitor_scenes + final_scenes) * environment_config.max_steps
    else:
        pilot_budget = None
    env = RoadEnv(environment_config, budget=pilot_budget)
    if experiment:
        StepJournal.register(out / 'main_steps.json', pilot_budget)
        env = JournaledEnv(env, StepJournal(out / 'main_steps.json'), out / 'STOP')
    state = replay = static = None; progress = None
    plan_hash = identity(dict(plan=plan, protocol=REPLAY_PROTOCOL, target_protocol=TARGET_PROTOCOL,
                              schedule_protocol=SCHEDULE_PROTOCOL))
    source_identity = identity(source_fingerprints())
    try:
        obs, _ = env.reset(9999999, 'clear')
        cfg = replace(Algorithm(**plan.get('algorithm', {})), obs_dim=len(obs), seed=args.seed)
        if cfg.q_tail != 'frozen_bootstrap' or cfg.actor_objective != 'weighted_cfm':
            raise ValueError('Keep the registered compact Flow/CFM and legacy archive-tail settings')
        if cfg.horizon != 40 or not np.isclose(env.cfg.dt, .05, atol=1e-12, rtol=0):
            raise ValueError('Replay-v1 preserves forty 0.05-second risk bins')
        if cfg.cfm_reference_weight > 0 and cfg.actor_steps < 2:
            raise ValueError('Do not reset a squared CFM reference after a single micro-step')
        if settings['learning_starts'] < cfg.parents:
            raise ValueError('learning_starts must fund a full target-state bank before critic credit accrues')
        if max(settings['learning_starts'], cfg.parents) > settings['replay_capacity']:
            raise ValueError('Replay capacity cannot satisfy learning/target-state warmup')
        pretrain_resume = bool(args.resume and (Path(args.resume) / 'latest.json').exists())
        if fork_source:
            from .online_continuation import fork_checkpoint
            state, replay, progress, continuation_registration = fork_checkpoint(
                fork_source, cfg, env.cfg, env.obs_contract, plan, args.method, plan_hash)
        elif pretrain_resume:
            if not experiment or not args.training_manifest:
                raise ValueError('Pretrain resume requires same experimental plan and source manifest')
            saved = Path(args.resume).resolve()
            state, meta, progress = load_pretrain_slot(saved)
            if (meta.get('plan_identity') != plan_hash or meta.get('source_identity') != source_identity
                    or progress.get('plan_identity') != plan_hash
                    or progress.get('training_manifest_sha256') != sha(args.training_manifest)
                    or progress.get('method') != args.method):
                raise ValueError('Pretrain resume identity or manifest mismatch')
            replay, restored = restore_training_manifest(args.training_manifest, settings['replay_capacity'])
            validate_transitions(replay, cfg.obs_dim)
            from .replay_kernels import validate_replay_state
            validate_replay_state(state, cfg)
            if policy_identity(state, cfg, env.obs_contract) != progress['initial_policy_identity']:
                raise ValueError('Critic pretrain resume changed original policy mapping')
            static = None
        elif args.resume:
            state, replay, progress, static = load_checkpoint(args.resume, cfg, env.cfg, env.obs_contract,
                method=args.method, plan_identity=plan_hash)
        else:
            if experiment:
                source_bridge = (fixed_registration['origins'][str(args.seed)].get('source_bridge')
                                 if fixed_registration else None)
                state, source_env, source_obs, initialization = warm_start_experiment(
                    args.base_source, cfg, source_bridge=source_bridge,
                    allow_external=bool(getattr(args, 'external_scenario_manifest', None)))
                if source_env != env.cfg or source_obs != env.obs_contract:
                    raise ValueError('Experimental base environment/observation mismatch')
            else:
                state, initialization = warm_start(args.base_source, cfg, env.cfg, env.obs_contract,
                                                    migrate=args.migrate_legacy)
            restored = None
            if args.training_manifest:
                replay, restored = restore_training_manifest(args.training_manifest, settings['replay_capacity'])
                validate_transitions(replay, cfg.obs_dim)
            progress = dict(method=args.method, plan_identity=plan_hash, round_index=0, cursor=0,
                actor_blocks=0, method_steps=0, evaluation_steps=0, gradient_credit=0.,
                update_chunk=settings['update_chunk'], initialization=initialization,
                restored_training=restored, initial_replay_size=0 if replay is None else len(replay['x']), history=[])
            progress.update(init_schedule(actor_interval, int(state['replay_updates'])))
            if experiment:
                progress.update(next_stage_phase='critic_pretrain' if experiment['critic_pretrain_updates'] else 'online',
                    pretrain_completed=0, tail_completed=0,
                    training_manifest_sha256=sha(args.training_manifest) if args.training_manifest else None,
                    initial_policy_identity=policy_identity(state, cfg, env.obs_contract))
        validate_progress(progress, int(state['replay_updates']))
        if progress['actor_every_critic_updates'] != actor_interval:
            raise ValueError('Saved actor interval differs from plan')
        write_json(out / 'registration.json', dict(schema='toydrive-replay-study-v2',
            actor_schedule=SCHEDULE_PROTOCOL, actor_every_critic_updates=actor_interval,
            exploration_assignment=replay_settings['exploration_assignment'],
            readiness='not_certified; frozen_diagnostic is a separate explicit command',
            replay_protocol=REPLAY_PROTOCOL, target_protocol=TARGET_PROTOCOL, plan=plan,
            algorithm=asdict(cfg), method=args.method, seed=args.seed, runtime=snapshot(),
            sources=source_fingerprints(), observation=env.obs_contract, resume=args.resume,
            initialization=progress['initialization'], qualified_in_new_protocol=False,
            q_objective='one_step_reward_bellman_on_legal_continuations',
            risk_objective='member_first_event_distribution_ce_or_observed_first_step_survival',
            risk_discount=False, branch_collection_required=False, target_state_source='training_transition_FIFO',
            unused_legacy_method_settings=['success_replay_fraction', 'alignment_repeats', 'challenge_fraction',
                'occupancy_windows', 'algorithm.critic_steps', 'algorithm.risk_contrast_weight', 'algorithm.occupancy_nll_weight',
                'validation_parents', 'validation_repeats', 'challenge_validation_parents', 'min_base_success',
                'min_q_accuracy', 'max_q_difference_relative_rmse', 'min_risk_pairs', 'min_risk_parents',
                'min_risk_accuracy', 'min_brier_skill', 'alignment_steps', 'base_steps'],
            deployment='unchanged raw Flow; no action selector or additional controller',
            holdout_scope='registered namespace; prior use is not automatically ruled out'))
        def one_step_probe():
            if replay is None:
                return None
            return evaluator_probe(state, replay, cfg)
        if experiment:
            # Exercise the exact probe for P0 as well as critic-first arms.
            # The launchers also run this before any baseline environment step.
            write_json(out / 'initial_probe.json', one_step_probe())
            remaining_updates(progress['pretrain_completed'], experiment['critic_pretrain_updates'], settings['update_chunk'])
            remaining_updates(progress['tail_completed'], experiment['critic_tail_updates'], settings['update_chunk'])
            if args.resume and any(row['name'] == 'final_evaluation' for row in progress['history']):
                raise ValueError('Completed pilot cannot be resumed to repeat evaluation or critic-tail work')
        if experiment and not getattr(args, 'base_evaluation_only', False):
            initial_actor = K.c.digest((state['actor'], state['actor_opt'], state['key']))
            initial_policy = policy_identity(state, cfg, env.obs_contract)
            if progress['next_stage_phase'] == 'critic_pretrain':
                if replay is None:
                    raise ValueError('Critic pretrain requires restored real replay')
                if progress['pretrain_completed'] == 0:
                    progress['pretrain_initial_probe'] = one_step_probe()
                pretrain_probe_before = progress['pretrain_initial_probe']
                resume_dir = out / 'pretrain_resume'; resume_dir.mkdir()
                save_pretrain_slot(resume_dir, state, progress,
                    plan_identity=plan_hash, source_identity=source_identity)
                for completed in remaining_updates(progress['pretrain_completed'], experiment['critic_pretrain_updates'],
                                       settings['update_chunk']):
                    if (out / 'STOP').exists():
                        raise InterruptedError('STOP at critic pretrain chunk boundary')
                    state, logs = fit_replay_evaluators(state, replay, cfg,
                        updates=settings['update_chunk'], batch_size=settings['batch_size'],
                        next_actions=replay_settings['next_actions'])
                    if len(logs) != settings['update_chunk']:
                        raise AssertionError('Critic pretrain update count mismatch')
                    progress['pretrain_completed'] += len(logs)
                    progress['actor_update_origin'] += len(logs)
                    if K.c.digest((state['actor'], state['actor_opt'], state['key'])) != initial_actor:
                        raise AssertionError('Critic-only pretrain changed actor/optimizer/RNG')
                    validate_progress(progress, int(state['replay_updates']))
                    save_pretrain_slot(resume_dir, state, progress,
                        plan_identity=plan_hash, source_identity=source_identity)
                progress['next_stage_phase'] = 'online'
                write_json(out / 'pretrain_receipt.json', dict(completed=progress['pretrain_completed'],
                    actor_credit=progress['actor_credit'], actor_unchanged=True,
                    policy_identity=initial_policy, critic_updates=int(state['replay_updates']),
                    one_step_before=pretrain_probe_before, one_step_after=one_step_probe()))
        if fixed:
            from .fixed_risk_validation import record_initialization, effective_execution
            record_initialization(out, state, replay, cfg, env.obs_contract, progress,
                                  fixed_registration, fixed['group'])
            write_json(out / 'effective_execution.json', effective_execution(plan, progress))
        def scenes(stream, offset, n):
            if external_rows is not None:
                if stream in (4, 8):
                    source = external_rows
                elif stream in (6, 900001):
                    source = external_probe
                else:
                    source = external_probe
                return [dict(source[(offset + i) % len(source)]) for i in range(n)]
            if fixed and stream == 8:
                return fixed_registration['development_scenes'][str(cfg.seed)][offset:offset+n]
            if continuation and stream == 8:
                return continuation_registration['evaluation_scenes'][str(cfg.seed)][offset:offset+n]
            return compact_scenes(cfg.seed, env.cfg.families, stream, offset, n, settings['scene_namespace'])
        def evaluate_at(name, final=False):
            n = (experiment['final_evaluation_scenes' if final else 'monitor_evaluation_scenes']
                 if experiment else len(env.cfg.families) * settings['final_per_family' if final else 'monitor_per_family'])
            offset = experiment['evaluation_scene_offset'] if experiment else 0
            before = env.total_steps
            try:
                selected_scenes = (external_tests if external_rows is not None and final else
                                   external_probe if external_rows is not None else
                                   fixed_registration['final_scenes'][str(cfg.seed)] if fixed and final
                                   else scenes(8 if final or experiment else 6, offset, n))
                result = evaluate(env, state, cfg, selected_scenes, out / name,
                                  0 if experiment else 1, 4,
                                  stream=900002 if final or experiment else 900001)
            finally:
                progress['evaluation_steps'] += env.total_steps - before
            row = dict(name=name, method_steps=progress['method_steps'],
                evaluation_steps=progress['evaluation_steps'], metrics=result['overall'])
            progress['history'].append(row); write_json(out / 'learning_curve.json', progress['history'])
            print(json.dumps(row), flush=True)
            return result
        if continuation:
            from .online_continuation import baseline
            progress['history'].append(baseline(continuation_registration, cfg.seed, state, cfg, env.obs_contract))
            write_json(out / 'learning_curve.json', progress['history'])
        elif not experiment:
            evaluate_at('resumed_evaluation' if args.resume else 'initial_evaluation')
        elif not args.resume and experiment['shared_base_result'] is None:
            # One 64-scene base evaluation per seed, reused by P0/P1/P2.
            n = experiment['base_evaluation_scenes']
            offset = experiment['evaluation_scene_offset']
            before = env.total_steps
            try:
                base_scenes = external_probe if external_rows is not None else scenes(8, offset, n)
                base = evaluate(env, state, cfg, base_scenes, out / 'initial_evaluation',
                                0, 4, stream=900002)
            finally:
                progress['evaluation_steps'] += env.total_steps - before
            baseline_path = out / 'initial_evaluation' / 'results.json'
            write_json(out / 'shared_base_result.json', dict(path=str(baseline_path),
                sha256=sha(baseline_path), seed=cfg.seed, scenes=base_scenes,
                policy_identity=policy_identity(state, cfg, env.obs_contract), metrics=base['overall']))
            progress['history'].append(dict(name='initial_evaluation', method_steps=0,
                evaluation_steps=progress['evaluation_steps'], metrics=base['overall']))
            write_json(out / 'learning_curve.json', progress['history'])
        elif experiment['shared_base_result'] and not any(
                row['name'] in ('initial_evaluation', 'shared_initial_evaluation') for row in progress['history']):
            shared = read(experiment['shared_base_result'])
            baseline_path = Path(shared['path'])
            expected_scenes = scenes(8, experiment['evaluation_scene_offset'],
                                     experiment['base_evaluation_scenes'])
            if (shared.get('policy_identity') != policy_identity(state, cfg, env.obs_contract)
                    or shared.get('seed') != cfg.seed or shared.get('scenes') != expected_scenes
                    or sha(baseline_path) != shared.get('sha256')):
                raise ValueError('Shared base evaluation belongs to another policy identity')
            write_json(out / 'shared_base_result.json', shared)
            progress['history'].append(dict(name='shared_initial_evaluation', method_steps=0,
                evaluation_steps=0, metrics=shared['metrics'],
                source=str(Path(experiment['shared_base_result']).resolve())))
            write_json(out / 'learning_curve.json', progress['history'])
        if getattr(args, 'base_evaluation_only', False):
            write_json(out / 'result.json', dict(status='BASE_EVALUATION_COMPLETE', seed=cfg.seed,
                method_steps=0, evaluation_steps=progress['evaluation_steps'],
                initial_policy_identity=policy_identity(state, cfg, env.obs_contract),
                current_process_attempted=env.attempts))
            return 0
        if experiment and replay is not None and progress['method_steps'] == 0 and (not args.resume or pretrain_resume):
            checkpoint_name = 'pretrain_checkpoint' if experiment['critic_pretrain_updates'] else 'initial_checkpoint'
            save_checkpoint(out / checkpoint_name, state, replay, cfg, env.cfg,
                            env.obs_contract, progress, None, actor_store=actor_store)
        next_eval = (progress['method_steps'] // settings['eval_interval'] + 1) * settings['eval_interval']
        while progress['method_steps'] < settings['method_steps']:
            if (out / 'STOP').exists():
                raise InterruptedError('STOP at replay E->M boundary')
            r = progress['round_index']; rd = out / 'updates' / f'{r:06d}'
            rd.mkdir(parents=True, exist_ok=False)
            quota = min(settings['collect_steps'], settings['method_steps'] - progress['method_steps'])
            if fixed:
                from .fixed_risk_validation import collection_quota
                quota = collection_quota(progress['method_steps'], settings['method_steps'],
                    settings['collect_steps'], fixed_registration['monitor_steps'])
            elif experiment and experiment['midpoint_evaluation']:
                quota = pilot_collection_quota(progress['method_steps'],
                    total=settings['method_steps'], milestone=settings['method_steps'] // 2,
                    maximum=settings['collect_steps'])
            n = math.ceil(quota / env.cfg.max_steps)
            before = env.total_steps; old_steps = progress['method_steps']
            try:
                data, episodes = collect_rollouts(env, state, cfg, scenes(4, progress['cursor'], n),
                    rd / 'collection', r, workers, settings['exploration_fraction'],
                    phase='train_method', step_quota=quota,
                    exploration_assignment=replay_settings['exploration_assignment'],
                    policy_version=policy_identity(state, cfg, env.obs_contract) if experiment else None)
            finally:
                progress['method_steps'] += env.total_steps - before
            actual = progress['method_steps'] - old_steps
            if actual != len(data['x']) or not 0 < actual <= quota:
                raise AssertionError('Successful collection transition count/interaction budget mismatch')
            progress['cursor'] += n
            # This append was missing in the old formal full_cfm loop. Q and
            # Risk now see the SAME updated, outcome-independent real replay.
            replay = append_transition_replay(replay, data, settings['replay_capacity'])
            warm = settings['learning_starts']; initial_n = progress['initial_replay_size']
            eligible = max(0, initial_n + progress['method_steps'] - warm) - max(0, initial_n + old_steps - warm)
            progress['gradient_credit'] += eligible * settings['updates_per_transition']
            critic_logs = []; actor_logs_list = []; block_receipts = []
            chunk = settings['update_chunk']
            # Interleave fresh critic chunks and actor blocks. Episode length
            # changes collection cadence, but not proposals per critic update.
            while progress['gradient_credit'] + 1e-10 >= chunk:
                if (out / 'STOP').exists():
                    raise InterruptedError('STOP at critic chunk boundary')
                state, logs = fit_replay_evaluators(state, replay, cfg, updates=chunk,
                    batch_size=settings['batch_size'], next_actions=replay_settings['next_actions'])
                critic_logs.append(logs); progress['gradient_credit'] = max(0., progress['gradient_credit'] - chunk)
                if not accrue_actor_credit(progress, len(logs)):
                    continue
                actor_round = progress['actor_blocks'] + progress.get('inherited_actor_blocks', 0)
                block_dir = rd / 'actor_blocks' / f'{actor_round:06d}'
                block_dir.mkdir(parents=True, exist_ok=False)
                if static is None:
                    x, selected = sample_replay_states(replay, cfg.parents,
                        np.random.SeedSequence([cfg.seed, actor_round, 0x535441]))
                    target = build_target_from_states(state, x, cfg, args.method, actor_round)
                    if args.method == 'frozen_target_cfm': static = target
                else:
                    target = static; selected = dict(source='original_frozen_target', target_hash=static.array_hash)
                save_npz(block_dir / 'target.npz', **target.arrays)
                target_info = {key: getattr(target, key) for key in
                    ('actor_hash', 'critic_hash', 'config_hash', 'array_hash', 'round_index', 'mode')}
                write_json(block_dir / 'target.json', dict(target_info, state_source=selected,
                    diagnostics=target_diagnostics(target.arrays, cfg.risk_price)))
                # Entire state except actor/optimizer/actor RNG must stay fixed.
                fixed_keys = tuple(k for k in state if k not in ('actor', 'actor_opt', 'key'))
                evaluators = K.c.digest(tuple(state[k] for k in fixed_keys))
                before_state = state; actor_before = K.c.digest(state['actor'])
                if experiment:
                    state, alogs, trace = fit_mstep(state, target, cfg, args.method, actor_round,
                        experiment['mstep_kind'],
                        common_solver_backend=experiment.get('common_solver_backend', 'host'))
                else:
                    state, alogs, trace = fit_replay_policy(state, target, cfg, args.method, actor_round)
                if evaluators != K.c.digest(tuple(state[k] for k in fixed_keys)):
                    raise AssertionError('An E->M block changed its frozen evaluators/targets/replay RNG')
                transaction = actor_transaction(trace, actor_before, K.c.digest(state['actor']))
                if experiment:
                    transaction['proposed_gradient_steps'] = trace['proposal_gradient_steps']
                    transaction['armijo_steps_accepted'] = trace['armijo_steps_accepted']
                    transaction['outcome'] = ('full_accept' if trace['actor_changed'] else
                                              'rejected' if trace['proposal_gradient_steps'] else 'no_op')
                projection = projection_diagnostics(before_state, state, target, cfg, actor_round)
                # Spending credit is unconditional on acceptance; no hidden retries.
                consume_actor_credit(progress)
                block_receipt = dict(actor_block=actor_round, method_steps=progress['method_steps'],
                    critic_updates=int(state['replay_updates']), optimizer=trace, transaction=transaction,
                    projection=projection, target=target_info, path=str(block_dir.relative_to(out)))
                write_json(block_dir / 'receipt.json', block_receipt)
                save_npz(block_dir / 'learner.npz', actor=alogs)
                block_receipts.append(block_receipt); actor_logs_list.append(alogs)
            validate_progress(progress, int(state['replay_updates']))
            actor_width = len(LOG_COLUMNS[experiment['mstep_kind']]) if experiment else 4
            actor_logs = np.concatenate(actor_logs_list) if actor_logs_list else np.zeros((0, actor_width), np.float32)
            progress['round_index'] += 1
            save_npz(rd / 'learner.npz', critic=np.concatenate(critic_logs) if critic_logs else np.zeros((0, 6)), actor=actor_logs)
            write_json(rd / 'receipt.json', dict(method_steps=progress['method_steps'], new_transitions=len(data['x']),
                replay=replay_summary(replay), gradient_credit=progress['gradient_credit'],
                critic_updates=sum(len(v) for v in critic_logs), actor_block_records=block_receipts,
                actor_credit=progress['actor_credit'], actor_schedule=SCHEDULE_PROTOCOL,
                exploration=exploration_receipt(episodes, settings['exploration_fraction'], replay_settings['exploration_assignment']),
                actor_blocks=progress['actor_blocks'], no_branch_followup_for_training=True,
                requested_environment_workers=workers, observed_environment_pids=sorted({e['pid'] for e in episodes})))
            if fixed:
                write_json(out / 'effective_execution.json', effective_execution(plan, progress, out))
            save_state(out / 'latest.npz', state, dict(replay_protocol=REPLAY_PROTOCOL,
                target_protocol=TARGET_PROTOCOL, resumable=False, boundary_checkpoint_required=True,
                policy_identity=policy_identity(state, cfg, env.obs_contract) if experiment else None))
            if (progress['method_steps'] >= next_eval
                    and (not experiment or experiment['midpoint_evaluation']
                         and progress['method_steps'] < settings['method_steps'])):
                evaluate_at('monitor_' + str(progress['method_steps']))
                next_eval = (progress['method_steps'] // settings['eval_interval'] + 1) * settings['eval_interval']
            if (not experiment and progress['round_index'] % replay_settings['checkpoint_interval'] == 0
                    or experiment and experiment['midpoint_evaluation']
                    and (progress['method_steps'] in fixed_registration['monitor_steps'] if fixed
                         else progress['method_steps'] == settings['method_steps'] // 2)):
                save_checkpoint(out / 'checkpoints' / f"{progress['round_index']:06d}", state, replay,
                    cfg, env.cfg, env.obs_contract, progress, static, actor_store=actor_store)
        if experiment and experiment['critic_tail_updates']:
            frozen_actor = K.c.digest((state['actor'], state['actor_opt'], state['key']))
            before_tail = dict(critic_updates=int(state['replay_updates']),
                               critic_hash=K.critic_hash(state), actor_hash=K.c.digest(state['actor']),
                               one_step=one_step_probe())
            for _ in remaining_updates(progress['tail_completed'], experiment['critic_tail_updates'], settings['update_chunk']):
                if (out / 'STOP').exists():
                    raise InterruptedError('STOP at critic tail chunk boundary')
                state, logs = fit_replay_evaluators(state, replay, cfg,
                    updates=settings['update_chunk'], batch_size=settings['batch_size'],
                    next_actions=replay_settings['next_actions'])
                progress['tail_completed'] += len(logs)
                progress['actor_update_origin'] += len(logs)
                if K.c.digest((state['actor'], state['actor_opt'], state['key'])) != frozen_actor:
                    raise AssertionError('Critic-only tail changed actor/optimizer/RNG')
                validate_progress(progress, int(state['replay_updates']))
            write_json(out / 'critic_tail_receipt.json', dict(before=before_tail,
                after=dict(critic_updates=int(state['replay_updates']),
                           critic_hash=K.critic_hash(state), actor_hash=K.c.digest(state['actor']),
                           one_step=one_step_probe()),
                completed=progress['tail_completed'], actor_unchanged=True))
        final = evaluate_at('final_evaluation', final=True)
        if replay is None:
            raise ValueError('No training replay at completed boundary')
        checkpoint = save_checkpoint(out / 'final_checkpoint', state, replay, cfg, env.cfg,
                                     env.obs_contract, progress, static, actor_store=actor_store)
        if fixed:
            write_json(out / 'effective_execution.json', effective_execution(plan, progress, out))
        write_json(out / 'result.json', dict(status='FINISHED_NOT_METHOD_CERTIFIED', method=args.method,
            protocol=REPLAY_PROTOCOL, target_protocol=TARGET_PROTOCOL, seed=args.seed,
            method_steps=progress['method_steps'], evaluation_steps=progress['evaluation_steps'],
            inherited_training_steps=progress.get('inherited_training_steps', 0),
            cumulative_training_steps=progress['method_steps']+progress.get('inherited_training_steps', 0),
            added_critic_updates=int(state['replay_updates'])-progress.get('inherited_critic_updates', 0),
            checkpoint_accounted_steps_only=bool(args.resume), current_process_attempted=env.attempts,
            initialization=progress['initialization'], gradient_credit=progress['gradient_credit'],
            actor_blocks=progress['actor_blocks'], actor_credit=progress['actor_credit'],
            next_stage=experiment, pretrain_completed=progress.get('pretrain_completed', 0),
            tail_completed=progress.get('tail_completed', 0),
            final_policy_identity=policy_identity(state, cfg, env.obs_contract) if experiment else None,
            actor_schedule=SCHEDULE_PROTOCOL, actor_every_critic_updates=actor_interval,
            critic_updates=int(state['replay_updates']),
            replay=replay_summary(replay), final=final['overall'],
            final_checkpoint=str(checkpoint), safety_or_improvement_certificate=False))
        return 0
    except BaseException:
        # Record the original error BEFORE potentially large checkpoint writes.
        failure = dict(error=traceback.format_exc(), progress=progress,
            current_process_attempted=env.attempts, resume_only_from_sealed_boundary=True,
            partial_save_errors=[])
        try:
            write_json(out / 'failure.json', failure)
        except Exception:
            traceback.print_exc()
        if state is not None:
            try:
                save_state(out / 'partial.npz', state, dict(resumable=False, protocol=REPLAY_PROTOCOL))
            except Exception:
                failure['partial_save_errors'].append(traceback.format_exc())
        if replay is not None:
            try:
                save_npz(out / 'partial_replay.npz', **replay)
            except Exception:
                failure['partial_save_errors'].append(traceback.format_exc())
        try:
            write_json(out / 'failure.json', failure)
        except Exception:
            traceback.print_exc()
        raise
    finally:
        import sys
        active_error = sys.exc_info()[0] is not None
        try:
            env.close()
        except Exception:
            if not active_error:
                raise
            traceback.print_exc()  # Do not mask the training/collection error.
