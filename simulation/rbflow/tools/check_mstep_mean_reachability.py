"""Check cached TRAIN target means without loading actors or evaluating scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.constrained_mstep import mean_reachability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--radius', type=float, default=.03)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows, checks = [], []
    for seed in (8107, 8209, 8311):
        for boundary in ('25k', '50k'):
            folder = args.source / str(seed) / boundary
            path = folder / 'fit_target.npz'
            frozen = json.loads((folder / 'frozen_boundary.json').read_text())
            with np.load(path, allow_pickle=False) as bank:
                report = mean_reachability(bank['target'], bank['p'], args.radius)
            groups = frozen['fit_scene_groups']
            if len(groups) != len(report['lower_bound_rms']):
                raise ValueError('Cached parent grouping length differs')
            for index, (bound, violation) in enumerate(zip(
                    report['lower_bound_rms'], report['violates_necessary_bound'])):
                family, scene = groups[index]
                rows.append(dict(seed=seed, boundary=boundary, fit_parent_index=index,
                                 family=family, scene_seed=scene, lower_bound_rms=bound,
                                 radius=args.radius, violates_necessary_bound=violation))
            checks.append(dict(seed=seed, boundary=boundary, parents=len(groups),
                violating_parent_count=report['violating_parent_count'],
                maximum_lower_bound_rms=max(report['lower_bound_rms']),
                source_file=str(path.resolve()),
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                actor_hash=frozen['actor_hash'], critic_hash=frozen['critic_hash'],
                target_hash=frozen['target_summaries']['fit']['array_hash']))
    args.out.mkdir(parents=True)
    with (args.out / 'parents.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'result.json').write_text(json.dumps(dict(
        status='COMPLETE', test='necessary_target_mean_bound_only', boundaries=checks,
        passing_is_sufficient=False, environment_steps=0, optimizer_steps=0,
        scorer_evaluations=0, cached_train_bank_only=True), indent=2) + '\n')
    for check in checks:
        print(check['seed'], check['boundary'], check['violating_parent_count'],
              '/', check['parents'], 'max bound', check['maximum_lower_bound_rms'])


if __name__ == '__main__':
    main()
