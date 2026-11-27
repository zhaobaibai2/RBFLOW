"""Seed-level paired comparison of complete saved driving evaluations."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from toydrive.storage import read,verify,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--matrix',type=Path,required=True)
    p.add_argument('--reference',default='stepwise_recover');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plan=read(a.matrix/'matrix.json')['plan']
    if a.output.exists(): raise FileExistsError('Summary output must be new')
    if a.reference not in plan['recipes']: raise ValueError('Reference is not in registered recipes')
    metrics=('safe_success','collision','offroad','timeout','route_completion','return')
    groups={};registered_env=None
    for recipe in plan['recipes']:
        groups[recipe]={}
        for seed in plan['seeds']:
            job=a.matrix/f'{recipe}_{seed}';reg=read(job/'registration.json')
            if registered_env is None: registered_env=(reg['plan']['environment'],reg['observation'])
            if registered_env!=(reg['plan']['environment'],reg['observation']): raise ValueError('Incompatible environments/observations')
            if not (job/'result.json').exists(): raise ValueError('Incomplete matrix: '+str(job))
            verify(job/'final_evaluation');r=read(job/'final_evaluation/results.json')
            groups[recipe][seed]=r
    comparison={};rng=np.random.default_rng(424242)
    for recipe in plan['recipes']:
        paired={}
        for metric in metrics:
            diffs=[]
            for seed in plan['seeds']:
                tr=groups[recipe][seed];ref=groups[a.reference][seed]
                ti=[(r['family'],r['scene_seed']) for r in tr['rows']]
                ri=[(r['family'],r['scene_seed']) for r in ref['rows']]
                if ti!=ri: raise ValueError('Unpaired evaluation scenarios')
                diffs.append(tr['overall'][metric]-ref['overall'][metric])
            d=np.asarray(diffs);boot=d[rng.integers(0,len(d),(5000,len(d)))].mean(1)
            paired[metric]=dict(seed_differences=d.tolist(),mean=float(d.mean()),
                        descriptive_seed_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
        comparison[recipe]=paired
    write_json(a.output,dict(status='COMPLETE_COMPARISON_NOT_AUTOMATIC_METHOD_PASS',reference=a.reference,
               training_seeds=plan['seeds'],comparison=comparison,
               limitations='Intervals resample training seeds; small development seed count and multiple comparisons remain limitations.'))


if __name__=='__main__':main()
