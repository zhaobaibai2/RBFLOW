"""No simulations, learning, or inference on import or without --execute."""
import argparse
from .io import resolve


def main():
    p=argparse.ArgumentParser(description='Explicit Task V1 risk-baseline adapters; code-only delivery, untested')
    sub=p.add_subparsers(dest='command',required=True)
    build=sub.add_parser('prepare');build.add_argument('--config',required=True);build.add_argument('--out',required=True)
    data=sub.add_parser('export-data');data.add_argument('--roots',nargs='+',required=True)
    data.add_argument('--manifest',required=True);data.add_argument('--out',required=True)
    data.add_argument('--maximum-rows',type=int,required=True)
    for command in ('train','evaluate','resume'):
        q=sub.add_parser(command);q.add_argument('--registration',required=True);q.add_argument('--out',required=True)
        q.add_argument('--execute',action='store_true')
        if command=='evaluate':
            q.add_argument('--campaign',required=True);q.add_argument('--role',choices=('DEV','TEST_ID','TEST_OOD'),required=True)
        if command=='resume':q.add_argument('--checkpoint',required=True)
    q=sub.add_parser('summarize');q.add_argument('--evaluation',required=True);q.add_argument('--out',required=True)
    q.add_argument('--reference-result',nargs='*',default=[])
    a=p.parse_args()
    if a.command=='prepare':
        from .protocol import prepare
        prepare(a.config,a.out)
    elif a.command=='export-data':
        from .data import export_dataset
        export_dataset([resolve(x) for x in a.roots],resolve(a.manifest),resolve(a.out),a.maximum_rows)
    elif a.command=='summarize':
        from .summary import summarize
        summarize(a.evaluation,a.out,a.reference_result)
    else:
        from .launcher import launch
        launch(a.registration,a.out,a.execute,
            stage='evaluate' if a.command=='evaluate' else 'train',
            campaign=getattr(a,'campaign',None),role=getattr(a,'role','TEST_ID'),
            resume_checkpoint=getattr(a,'checkpoint',None))
    return 0
