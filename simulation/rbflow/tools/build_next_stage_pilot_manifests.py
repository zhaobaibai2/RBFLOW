"""Prepare existing TRAIN prefix for the later bounded online pilot; no run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Pilot manifest directory must be new')
    previous = json.loads(args.offline_manifest.read_text())
    if previous['schema'] != 'toydrive-next-stage-data-manifest-v1':
        raise ValueError('Wrong frozen offline source')
    args.out.mkdir(parents=True)
    index = dict(schema='next-stage-pilot-training-manifests-v1',
                 offline_manifest_sha256=sha(args.offline_manifest), seeds={})
    for seed, data in previous['seeds'].items():
        episodes = []
        for archived in data['train']:
            episode = Path(archived['path']).parent
            evidence = {name: sha(episode / name) for name in
                        ('trajectory.npz', 'metadata.json', 'transitions.jsonl.gz')}
            if evidence['trajectory.npz'] != archived['sha256']:
                raise ValueError('Frozen training trajectory changed')
            episodes.append(dict(path=str(episode.relative_to(episode.parents[3])),
                                 role='train', next_observation_contract='RoadEnv-v1-no-autoreset',
                                 sha256=evidence))
        # episode.parents[3] is the full_cfm run directory for the registered
        # updates/<round>/collection/episode_<id> archive structure.
        root = Path(data['train'][0]['path']).parents[4]
        manifest = dict(schema='toydrive-raw-training-manifest-v1',
                        root=str(root), episodes=episodes,
                        source_offline_manifest_sha256=sha(args.offline_manifest),
                        note='The fixed earliest complete TRAIN prefix only; no DEV/evaluation episodes')
        path = args.out / f'{seed}.json'
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        index['seeds'][seed] = dict(path=str(path.resolve()), sha256=sha(path),
                                    episodes=len(episodes), transitions=data['train_transitions'])
    (args.out / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
