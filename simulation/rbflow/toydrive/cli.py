"""Explicit CLI; no import-time simulator start and no automatic testing."""
import argparse
import json
from pathlib import Path
from .config import load_plan


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init');init.add_argument('--config',required=True,type=Path)
    init.add_argument('--out',required=True,type=Path);init.add_argument('--seed',required=True,type=int)
    init.add_argument('--recipe',required=True);init.add_argument('--platform',choices=('cpu','cuda'),required=True)
    init.add_argument('--base-checkpoint',type=Path)
    run=sub.add_parser('train');run.add_argument('--out',required=True,type=Path)
    run.add_argument('--platform',choices=('cpu','cuda'),required=True)
    check=sub.add_parser('check');check.add_argument('--out',required=True,type=Path)
    check.add_argument('--platform',choices=('cpu','cuda'),required=True)
    verify=sub.add_parser('verify-files');verify.add_argument('--directory',required=True,type=Path)
    pipeline=sub.add_parser('three-stage');pipeline.add_argument('--config',required=True,type=Path)
    pipeline.add_argument('--out',required=True,type=Path);pipeline.add_argument('--seed',required=True,type=int)
    pipeline.add_argument('--platform',choices=('cpu','cuda'),required=True)
    args=p.parse_args(argv)
    if args.command=='verify-files':
        from .storage import verify
        verify(args.directory);print('INTEGRITY_OK_NOT_PERFORMANCE_PASS');return 0
    from .runtime import configure
    configure(args.platform)
    from . import study
    if args.command=='three-stage':
        from .stages import run as run_stages
        run_stages(load_plan(args.config),args.out,args.seed)
    elif args.command=='init':
        reg=study.initialize(load_plan(args.config),args.out,args.seed,args.recipe,args.base_checkpoint)
        print(json.dumps(dict(status='INITIALIZED_NOT_TRAINED',id=reg['id'],observation=reg['observation']),indent=2))
    elif args.command=='train': study.train(args.out)
    else:
        reg=study.check_registration(args.out)
        print(json.dumps(dict(status='REGISTRATION_OK_NOT_PERFORMANCE_PASS',id=reg['id'])))
    return 0


if __name__=='__main__': raise SystemExit(main())
