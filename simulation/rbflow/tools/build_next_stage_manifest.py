"""Freeze the common early TRAIN prefix and later scene-grouped DEV rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def select(rows, threshold, dev_scenes):
    ordered = sorted(rows, key=lambda row: row['path'])
    train = []
    count = 0
    cursor = 0
    while count < threshold:
        if cursor == len(ordered):
            raise ValueError('Too few archived early TRAIN transitions')
        row = ordered[cursor]
        train.append(row)
        count += int(row['rows'])
        cursor += 1
    train_scenes = {(row['family'], int(row['scene_seed'])) for row in train}
    dev, seen = [], set()
    for row in ordered[cursor:]:
        scene = row['family'], int(row['scene_seed'])
        if row['split'] != 'test' or scene in train_scenes or scene in seen:
            continue
        dev.append(row)
        seen.add(scene)
        if len(dev) == dev_scenes:
            break
    if len(dev) != dev_scenes or train_scenes & seen:
        raise ValueError('Cannot establish 128 separate historical DEV scenes')
    return train, dev


def attest(rows, obs_dim):
    from toydrive.transitions import validate_transitions
    result = []
    for row in rows:
        path = Path(row['path'])
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        n = validate_transitions(data, obs_dim)
        if (n != row['rows'] or int(np.asarray(data['event']).sum()) != row['events']
                or not np.all(data['behavior_version'] == row['actor_hash'])
                or not np.all(data['episode_id'] == row['episode_id'])):
            raise ValueError('Selected archive disagrees with prior audited inventory: ' + str(path))
        result.append(dict(path=str(path.resolve()), sha256=sha(path), bytes=path.stat().st_size,
                           transitions=n, events=row['events'], family=row['family'],
                           scene_seed=int(row['scene_seed']), episode_id=row['episode_id'],
                           behavior_version=row['actor_hash'], inventory_split=row['split']))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Manifest output must be a new file')
    root = Path(__file__).resolve().parents[1]
    registration = json.loads(args.registration.read_text())
    if registration['schema'] != 'toydrive-next-stage-offline-2x2-v1':
        raise ValueError('Wrong fixed registration')
    result = dict(schema='toydrive-next-stage-data-manifest-v1',
                  registration_sha256=sha(args.registration), seeds={},
                  selection=registration['scene_selection'], environment_steps=0)
    for seed in registration['seeds']:
        inventory = root / 'runs' / registration['inventory'].replace('<seed>', str(seed))
        prior = json.loads(inventory.read_text())
        if prior['errors']:
            raise ValueError('Archived inventory has errors')
        train, dev = select(prior['rows'], registration['train_prefix_min_transitions'],
                            registration['dev_distinct_scenes'])
        result['seeds'][str(seed)] = dict(
            inventory_path=str(inventory), inventory_sha256=sha(inventory),
            train=attest(train, 312), dev=attest(dev, 312),
            train_transitions=sum(row['rows'] for row in train),
            train_episodes=len(train), train_scenes=len({(r['family'], r['scene_seed']) for r in train}),
            train_events=sum(row['events'] for row in train),
            dev_transitions=sum(row['rows'] for row in dev),
            dev_episodes=len(dev), dev_scenes=len(dev),
            dev_events=sum(row['events'] for row in dev),
            train_last_update=Path(train[-1]['path']).parts[-4])
        print(seed, result['seeds'][str(seed)]['train_transitions'],
              result['seeds'][str(seed)]['dev_transitions'], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
