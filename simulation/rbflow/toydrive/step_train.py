"""ToyDrive entry: replay-v1 improvement, with explicit branch-v4 comparison.

The byte-preserved old entry is step_train_branch.py. Base/realignment remain
there; formal replay improvement is dispatched without a branch-collection
prerequisite. Never silently reinterpret a legacy checkpoint as replay-v1.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from . import step_train_branch as legacy

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = legacy.DEFAULTS
METHODS = ('full_cfm', 'no_risk_cfm', 'uniform_refit_cfm', 'frozen_target_cfm', 'mean_risk_cfm')
REPLAY_DEFAULTS = dict(next_actions=4, checkpoint_interval=10, actor_every_critic_updates=384,
                       exploration_assignment='stochastic_round_v1')
NEXT_STAGE_DEFAULTS = dict(critic_pretrain_updates=0, critic_tail_updates=0,
                           mstep_kind='endpoint_mmd', pilot_evaluation=False,
                           shared_base_result=None, integration_smoke=False,
                           base_evaluation_scenes=64, monitor_evaluation_scenes=16,
                           final_evaluation_scenes=64, evaluation_scene_offset=0,
                           midpoint_evaluation=True)
compact_scenes = legacy.compact_scenes
diagnostics = legacy.diagnostics


def read_plan(path):
    raw = json.loads(Path(path).read_text())
    if set(raw) - {'environment', 'algorithm', 'seeds', 'steps', 'replay', 'next_stage', 'continuation', 'fixed_validation'}:
        raise ValueError('Unknown training plan key')
    if set(raw.get('steps', {})) - set(DEFAULTS):
        raise ValueError('Unknown step setting')
    settings = dict(DEFAULTS, **raw.get('steps', {}))
    for name, default in DEFAULTS.items():
        value = settings[name]
        if type(default) is int:
            if type(value) is not int or value < 1:
                raise ValueError('Positive integer required: ' + name)
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('Finite nonnegative setting required: ' + name)
    for name in ('success_replay_fraction', 'exploration_fraction', 'min_base_success',
                 'min_q_accuracy', 'min_risk_accuracy', 'challenge_fraction'):
        if settings[name] > 1:
            raise ValueError('Fraction outside [0,1]: ' + name)
    if settings['success_replay_fraction'] >= 1 or settings['updates_per_transition'] <= 0 or settings['challenge_fraction'] >= 1:
        raise ValueError('Replay/update/natural-parent setting invalid')
    if not 20 <= settings['scene_namespace'] <= 2000:
        raise ValueError('Use an explicit scene namespace in [20,2000]')
    seeds = raw.get('seeds', [8107, 8209, 8311])
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('Unique nonnegative seeds required')
    if set(raw.get('replay', {})) - set(REPLAY_DEFAULTS):
        raise ValueError('Unknown replay setting')
    replay = dict(REPLAY_DEFAULTS, **raw.get('replay', {}))
    if any(type(replay[k]) is not int or replay[k] < 1 for k in
           ('next_actions', 'checkpoint_interval', 'actor_every_critic_updates')):
        raise ValueError('Replay action count/checkpoint/actor interval must be positive integers')
    from .replay_schedule import validate_schedule
    validate_schedule(replay, settings['update_chunk'])
    experimental = raw.get('next_stage')
    if experimental is not None:
        if set(experimental) - (set(NEXT_STAGE_DEFAULTS) | {'common_solver_backend'}):
            raise ValueError('Unknown next-stage setting')
        experimental = dict(NEXT_STAGE_DEFAULTS, **experimental)
        if experimental.get('common_solver_backend', 'host') not in ('host', 'jax_cached'):
            raise ValueError('Unknown common solver backend')
        if experimental.get('common_solver_backend', 'host') != 'host' and experimental['mstep_kind'] != 'endpoint_mmd_common':
            raise ValueError('JAX controller requires the common endpoint MMD objective')
        for key in ('critic_pretrain_updates', 'critic_tail_updates'):
            value = experimental[key]
            if type(value) is not int or value < 0 or value % settings['update_chunk']:
                raise ValueError(key + ' must be a nonnegative multiple of update_chunk')
        if experimental['mstep_kind'] not in ('cfm_raw', 'cfm_production_guarded',
                                               'cfm_independent_guarded', 'endpoint_mmd', 'endpoint_mmd_common'):
            raise ValueError('Unknown next-stage M-step')
        if type(experimental['pilot_evaluation']) is not bool:
            raise ValueError('pilot_evaluation must be boolean')
        if type(experimental['integration_smoke']) is not bool or type(experimental['midpoint_evaluation']) is not bool:
            raise ValueError('Experimental smoke/evaluation flags must be boolean')
        for key in ('base_evaluation_scenes', 'monitor_evaluation_scenes',
                    'final_evaluation_scenes', 'evaluation_scene_offset'):
            if type(experimental[key]) is not int or experimental[key] < 0:
                raise ValueError('Invalid experimental evaluation count/offset')
        if experimental['base_evaluation_scenes'] < 1 or experimental['final_evaluation_scenes'] < 1:
            raise ValueError('Base/final evaluation must contain scenes')
        if experimental['midpoint_evaluation'] != (experimental['monitor_evaluation_scenes'] > 0):
            raise ValueError('Midpoint evaluation flag/count mismatch')
        shared = experimental['shared_base_result']
        if shared is not None and (type(shared) is not str or not shared):
            raise ValueError('shared_base_result must be a nonempty path')
    return dict(raw, seeds=seeds, steps=settings, replay=replay,
                **({'next_stage': experimental} if experimental is not None else {}))


def worker(args, plan):
    if args.phase in ('base', 'realign') or args.protocol == 'branch_v4':
        if args.method == 'uniform_refit_cfm':
            raise ValueError('Use replay_v1 for the explicit uniform-refit arm')
        return legacy.worker(args, plan)
    from .replay_train import worker as replay_worker
    return replay_worker(args, plan)


def matrix(args, plan):
    profile = json.loads(Path(args.resource_profile).read_text())
    groups = profile['cpu_affinities']; available = set(os.sched_getaffinity(0))
    cpus = [cpu for group in groups for cpu in group]
    if (profile['platform'] != 'cuda' or profile['gpu_workers'] != 3 or len(groups) != 3
            or len(cpus) != len(set(cpus)) or not set(cpus) <= available
            or profile['environment_workers_per_gpu_worker'] != 6):
        raise ValueError('Expected three GPU lanes and six CPU environment workers per lane')
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    methods = METHODS if args.protocol == 'replay_v1' else legacy.METHODS
    pending = [(seed, method) for seed in plan['seeds'] for method in (methods if args.phase == 'compare' else ('base',))]
    active = {}; results = []
    try:
        while pending or active:
            for lane in range(3):
                if lane in active or not pending: continue
                seed, method = pending.pop(0); job = out / str(seed) / method
                job.parent.mkdir(parents=True, exist_ok=True)
                phase = 'improve' if args.phase == 'compare' else args.phase
                command = [profile['python'], '-u', '-m', 'toydrive.step_train',
                    '--config', str(Path(args.config).resolve()), '--out', str(job), '--phase', phase,
                    '--method', method, '--seed', str(seed), '--protocol', args.protocol,
                    '--cpu-affinity', ','.join(map(str, groups[lane]))]
                if phase != 'base':
                    command += ['--base-source', str(Path(args.base_source).resolve() / str(seed) / 'base' / 'aligned_base')]
                for name in ('allow_unqualified', 'migrate_legacy'):
                    if getattr(args, name): command.append('--' + name.replace('_', '-'))
                env = dict(os.environ, JAX_PLATFORMS='cuda',
                    XLA_PYTHON_CLIENT_PREALLOCATE=str(profile['gpu_preallocate']).lower(),
                    XLA_PYTHON_CLIENT_MEM_FRACTION=str(profile['gpu_fraction_per_worker']),
                    TOYDRIVE_ENV_WORKERS='6', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                log = (job.parent / (method + '.log')).open('x')
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                active[lane] = (proc, log, seed, method, job)
            for lane, (proc, log, seed, method, job) in list(active.items()):
                code = proc.poll()
                if code is None: continue
                log.close(); row = dict(seed=seed, method=method, exit_code=code, path=str(job))
                if (job / 'result.json').exists(): row['result'] = json.loads((job / 'result.json').read_text())
                results.append(row); del active[lane]
            (out / 'matrix.json').write_text(json.dumps(dict(protocol=args.protocol, results=results,
                pending=len(pending), active=len(active)), indent=2) + '\n')
            if active: time.sleep(1)
    finally:
        interrupted = [dict(seed=v[2], method=v[3]) for v in active.values()]
        for proc, log, *_ in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            log.close()
        (out / 'matrix.json').write_text(json.dumps(dict(protocol=args.protocol, results=results,
            pending=len(pending), interrupted_jobs=interrupted), indent=2) + '\n')
    return 1 if pending or any(r['exit_code'] for r in results) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--phase', choices=('base', 'realign', 'improve', 'compare'), required=True)
    parser.add_argument('--protocol', choices=('replay_v1', 'branch_v4'), default='replay_v1')
    parser.add_argument('--matrix', action='store_true')
    parser.add_argument('--resource-profile', default=str(ROOT / 'configs/local_fast_resources.json'))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--method', choices=('base',) + tuple(dict.fromkeys(METHODS + legacy.METHODS)), default='base')
    parser.add_argument('--base-source'); parser.add_argument('--cpu-affinity')
    parser.add_argument('--allow-unqualified', action='store_true')
    parser.add_argument('--migrate-legacy', action='store_true')
    parser.add_argument('--training-manifest'); parser.add_argument('--resume')
    parser.add_argument('--external-scenario-manifest',
                        help='Use the frozen external MetaDrive TRAIN/PROBE/TEST scene cohort')
    parser.add_argument('--fork-checkpoint', help='Registered full-state P1/50k experiment fork')
    parser.add_argument('--shared-base-result', help='Registered same-seed base evaluation receipt')
    parser.add_argument('--base-evaluation-only', action='store_true',
                        help='One-scene shared-base stage of the registered integration smoke only')
    args = parser.parse_args(); plan = read_plan(args.config)
    if args.method == 'mean_risk_cfm' and not args.external_scenario_manifest and (args.protocol != 'replay_v1' or
            not (args.fork_checkpoint or plan.get('fixed_validation'))):
        raise ValueError('Mean-Risk ablation requires its explicit replay-v1 D fork')
    if plan.get('fixed_validation') and (args.resume or args.fork_checkpoint or args.matrix
            or args.phase != 'improve' or args.protocol != 'replay_v1'):
        raise ValueError('Fixed full validation requires a fresh registered foundation start')
    if args.fork_checkpoint:
        if (args.resume or args.base_source or args.training_manifest or args.migrate_legacy
                or args.matrix or args.phase != 'improve' or args.protocol != 'replay_v1'
                or not plan.get('continuation')):
            raise ValueError('Full-state fork requires its explicit continuation plan')
    elif plan.get('continuation'):
        raise ValueError('Continuation plan requires --fork-checkpoint')
    if args.shared_base_result:
        if 'next_stage' not in plan:
            raise ValueError('Shared base result applies only to next-stage pilot')
        plan['next_stage']['shared_base_result'] = str(Path(args.shared_base_result).resolve())
    if args.base_evaluation_only and (args.resume or args.matrix or args.shared_base_result
            or args.phase != 'improve' or not plan.get('next_stage', {}).get('integration_smoke')):
        raise ValueError('Base-evaluation-only is reserved for a fresh registered integration smoke')
    signal.signal(signal.SIGTERM, legacy._interrupt)
    if not Path(args.out).resolve().is_relative_to((ROOT / 'runs').resolve()):
        raise ValueError('Output must be under ToyDrive/runs')
    pretrain_resume = bool(args.resume and (Path(args.resume) / 'latest.json').exists())
    if args.resume and (args.base_source or args.migrate_legacy or
                        (args.training_manifest and not pretrain_resume)):
        raise ValueError('Resume is mutually exclusive with warm-start/migration/replay restoration')
    if pretrain_resume and (not args.training_manifest or 'next_stage' not in plan):
        raise ValueError('Experimental pretrain resume requires its immutable TRAIN manifest')
    if args.phase != 'base' and not (args.base_source or args.resume or args.fork_checkpoint):
        raise ValueError('Explicit base bundle or replay-boundary checkpoint required')
    if args.resume and (args.matrix or args.phase != 'improve' or args.protocol != 'replay_v1'):
        raise ValueError('Resume supports a single replay-v1 improvement worker')
    if args.matrix:
        if args.phase not in ('base', 'realign', 'compare') or args.training_manifest:
            raise ValueError('Matrix needs base/realign/compare; per-seed manifests require individual workers')
        return matrix(args, plan)
    if args.phase == 'compare' or args.seed is None:
        raise ValueError('Worker needs explicit phase and seed')
    if (args.phase in ('base', 'realign')) != (args.method == 'base'):
        raise ValueError('Phase/method mismatch')
    return worker(args, plan)


if __name__ == '__main__':
    raise SystemExit(main())
