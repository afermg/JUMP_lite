"""Stage complete reference-image median tables; never overwrite existing bytes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from staging_objects import sha, stage_object
from upload_profiles_to_staging import DESTINATION_ROOT, RefreshingS3Client


PREFIX = f'{DESTINATION_ROOT}/jump_wide/reference'
MODELS = {'dinov2': 384, 'dinov2_random': 384, 'openphenom': 384, 'subcell': 1536}
COUNTS = {'site': (7543196, 54), 'well': (1033114, 14)}


def inventory(root, level, writer):
    manifest = json.loads((root / 'COMPLETE.json').read_bytes())
    attempted, excluded = COUNTS[level]
    expected = {model: attempted - excluded for model in MODELS}
    if (manifest['level'] != level or manifest['pilot'] is not False or manifest['writer_sha256'] != sha(writer)
            or manifest['attempted'] != attempted or manifest['rows'] != expected or len(manifest['excluded']) != excluded
            or manifest['well_source_sha256'] != '6179eea2003723e6c89f79e0faa68f9353e7003e67efa73ceef5cc6414792310'):
        raise ValueError('Not a complete production-size union export')
    seen, counts = set(), Counter()
    for part in manifest['parts']:
        key = part['path']
        match = re.fullmatch(r'(\w+)/part-[0-9]{5}\.parquet', key)
        if not match or match[1] not in MODELS or key in seen:
            raise ValueError(f'Unexpected or duplicate part: {key}')
        model = match[1]
        path = root / key
        parquet = pq.ParquetFile(path)
        features = [name for name in parquet.schema_arrow.names if not name.startswith('Metadata_')]
        if (features != [f'X_{index}' for index in range(MODELS[model])] or parquet.metadata.num_rows != part['rows']
                or part['rows'] < 1 or sha(path) != part['sha256']):
            raise ValueError(f'Part failed preflight: {key}')
        counts[model] += part['rows']
        seen.add(key)
    if counts != expected or seen != {path.relative_to(root).as_posix() for path in root.rglob('*.parquet')}:
        raise ValueError('Manifest does not cover complete local dataset')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--level', choices=COUNTS, required=True)
    parser.add_argument('--writer', type=Path, required=True)
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    manifest = inventory(args.root, args.level, args.writer)
    if not args.upload:
        return
    prefix = f'{PREFIX}/{args.level}/'
    manager = RefreshingS3Client(4)

    def put(part):
        path = args.root / part['path']
        stage_object(manager, prefix + part['path'], path, part['sha256'], path.stat().st_size,
                     'application/vnd.apache.parquet')

    with ThreadPoolExecutor(4) as pool:
        for count, _ in enumerate(pool.map(put, manifest['parts']), 1):
            if count == 1 or count % 32 == 0:
                print(f'{args.level}: {count}/{len(manifest["parts"])} verified staging objects', flush=True)
    payload = json.dumps(manifest, sort_keys=True).encode()
    stage_object(manager, prefix + 'manifest.json', payload, hashlib.sha256(payload).hexdigest(), len(payload),
                 'application/json')
    print(f'{args.level}: staging manifest verified; no public writes', flush=True)


if __name__ == '__main__':
    main()
