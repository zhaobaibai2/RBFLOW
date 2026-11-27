import argparse
from .common import ROOT

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('g0')
    a=sub.add_parser('physical');a.add_argument('--track',choices=['source_aligned','native_pid'],required=True)
    a=sub.add_parser('model');a.add_argument('--seed',type=int,required=True)
    for name in ('seed','launch'):
        a=sub.add_parser(name);a.add_argument('--track',choices=['source_aligned','native_pid'],required=True)
        a.add_argument('--role',choices=['DEV','TEST_ID','TEST_OOD'],required=True);a.add_argument('--out',required=True)
        a.add_argument('--workers',type=int,default=6);a.add_argument('--limit',type=int)
        a.add_argument('--manifest');a.add_argument('--reuse-root')
        if name=='seed':a.add_argument('--seed',type=int,required=True)
    a=sub.add_parser('summarize');a.add_argument('--track',required=True);a.add_argument('--role',required=True)
    a.add_argument('--root',required=True);a.add_argument('--out',required=True)
    a=sub.add_parser('plot');a.add_argument('--track',choices=['source_aligned','native_pid']);a.add_argument('--root');a.add_argument('--kind',choices=['r1','r2','control','supplement'],required=True)
    args=p.parse_args()
    if args.command=='g0':
        from .acceptance import g0;g0()
    elif args.command=='physical':
        from .acceptance import physical;print(physical(args.track))
    elif args.command=='model':
        from .acceptance import model;model(args.seed)

    elif args.command=='seed':
        from .campaign import seed_run;seed_run(args.track,args.role,args.seed,args.out,args.workers,args.limit,args.manifest,args.reuse_root)
    elif args.command=='launch':
        from .campaign import launch;launch(args.track,args.role,args.out,args.workers,args.limit,args.manifest,args.reuse_root)
    elif args.command=='summarize':
        from .analysis import summarize;summarize(args.track,args.role,args.root,args.out)

    elif args.command=='plot':
        from . import plotting
        if args.kind=='control':plotting.control()
        elif args.kind=='r1':plotting.r1(args.track,args.root)
        elif args.kind=='r2':plotting.r2(args.track)
        else:plotting.supplement(args.track,args.root)
