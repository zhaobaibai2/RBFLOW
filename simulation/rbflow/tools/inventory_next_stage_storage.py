"""Read-only file-level retention inventory; does not remove or copy old data."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = args.runs.resolve()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    usage = os.statvfs(runs)
    by_run = defaultdict(lambda: [0, 0])
    by_type = defaultdict(lambda: [0, 0])
    total = 0
    count = 0
    manifest = args.out / 'files.csv.gz'
    with gzip.open(manifest, 'wt', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['relative_path', 'bytes', 'type', 'retention'])
        for path in sorted(runs.rglob('*')):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(runs)
            if relative.parts[0].startswith('next_stage_storage_inventory_'):
                continue
            size = path.stat().st_size
            kind = 'jsonl.gz' if path.name.endswith('.jsonl.gz') else path.suffix or '[none]'
            # Full paths and bytes are retained; this label is a storage audit,
            # never permission to delete a particular file.
            retention = 'preserve_original_until_verified_external_backup'
            writer.writerow([str(relative), size, kind, retention])
            by_run[relative.parts[0]][0] += size
            by_run[relative.parts[0]][1] += 1
            by_type[kind][0] += size
            by_type[kind][1] += 1
            total += size
            count += 1
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report = dict(schema='toydrive-storage-inventory-v1', runs_root=str(runs),
        file_count=count, logical_file_bytes=total,
        filesystem_available_bytes=usage.f_bavail * usage.f_frsize,
        filesystem_total_bytes=usage.f_blocks * usage.f_frsize,
        file_manifest=str(manifest), file_manifest_bytes=manifest.stat().st_size,
        file_manifest_sha256=digest,
        by_run={key: dict(bytes=value[0], files=value[1]) for key, value in sorted(by_run.items())},
        by_type={key: dict(bytes=value[0], files=value[1]) for key, value in sorted(by_type.items())},
        note='Inventory only; checksum of CSV is not a backup of original bytes; no deletion authorized')
    (args.out / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
