"""Prepare scene JSON, or explicitly request frozen driving evaluation later."""
from __future__ import annotations
import argparse
from pathlib import Path
import os
from .manifest import generate_manifest, read_json, write_new_json, digest

ROOT=Path(__file__).resolve().parents[1]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command')
    build=sub.add_parser('build',help='Generate scene JSON only; no simulator')
    build.add_argument('--config',type=Path,default=ROOT/'configs/task_scenarios_v1.json')
    build.add_argument('--out',type=Path,required=True)
    evaluate=sub.add_parser('evaluate',help='Frozen driving evaluation, disabled by default')
    evaluate.add_argument('--manifest',type=Path,required=True)
    evaluate.add_argument('--jobs',type=Path,required=True)
    evaluate.add_argument('--role',choices=('DEV','TEST_ID','TEST_OOD'),required=True)
    evaluate.add_argument('--out',type=Path,required=True)
    evaluate.add_argument('--episode-max-steps',type=int,default=1000)
    evaluate.add_argument('--observation-time-scale',type=int,required=True)
    evaluate.add_argument('--max-control-steps',type=int,required=True)
    evaluate.add_argument('--action-noise-seed',type=int,default=74019)
    evaluate.add_argument('--platform',choices=('cuda','cpu'),default='cuda')
    evaluate.add_argument('--cpu-affinity',default='')
    evaluate.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    if args.command is None:
        parser.print_help(); return 0
    if args.command=='build':
        config=read_json(args.config)
        if set(config)!={'schema','suite_seed','counts_per_family','ood_per_cell'} or config['schema']!='task-scenarios-v1-generation-plan':
            raise ValueError('Unknown generation configuration')
        out=args.out.resolve()
        if not out.is_relative_to((ROOT/'scenarios/task_scenarios_v1').resolve()):
            raise ValueError('Use a new directory under scenarios/task_scenarios_v1/')
        if out.exists(): raise FileExistsError('Existing scene registrations are never overwritten')
        manifest=generate_manifest(config['suite_seed'],config['counts_per_family'],config['ood_per_cell'])
        out.mkdir(parents=True)
        write_new_json(out/'manifest.json',manifest)
        write_new_json(out/'generation.json',dict(status='GENERATED_NOT_SIMULATED',
            manifest_sha256=manifest['manifest_sha256'],config_sha256=digest(config),
            role_counts={k:len(v) for k,v in manifest['scenes'].items()},
            environment_steps=0,training_updates=0,feasibility_tested=False,
            algorithm_performance_tested=False))
        print(str(out/'manifest.json'))
        return 0
    if not args.execute:
        parser.error('Driving requires --execute; build only writes scene JSON')
    if not 0<=args.action_noise_seed<2**31:
        parser.error('action-noise-seed must be in [0,2**31)')
    if args.cpu_affinity:
        cpus={int(v) for v in args.cpu_affinity.split(',')}
        if not cpus or not cpus<=os.sched_getaffinity(0):
            parser.error('Requested CPUs are unavailable')
        os.sched_setaffinity(0,cpus)
    from .evaluate import run
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
