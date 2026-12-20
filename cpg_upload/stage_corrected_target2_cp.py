"""Stage six schema-preserving Target-2 profile corrections; never write to public S3."""
import argparse
import hashlib
import json
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import pyarrow.parquet as pq

from staging_objects import sha, stage_object
from upload_profiles_to_staging import RefreshingS3Client


PREFIX = 'cpg0016-jump/source_all/workspace/publication_data/2026_jump_lite/target_2/v1.0/'
PROFILES = [f'profiles/cp_measure/jpegxl_lossy_{codec}/profiles.parquet'
            for codec in ('hq', 'mq', 'lq', 'effort_3', 'd10', 'd2_e8')]
ORDER = [*PROFILES, 'README.md', 'manifests/profiles.parquet', 'manifests/provenance.json']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    receipt = json.loads((args.root / 'COMPLETE.json').read_bytes())
    if set(receipt) != set(ORDER):
        raise ValueError('Correction receipt does not match the exact release keys')
    provenance = json.loads((args.root / ORDER[-1]).read_bytes())
    manifest = pq.read_table(args.root / ORDER[-2]).to_pylist()
    digests = {row['relative_key']: row['sha256'] for row in manifest}
    if (len(manifest) != 66 or len(digests) != 66 or any(digests[key] != receipt[key]['after'] for key in PROFILES)
            or provenance['profile_inventory']['manifest_sha256'] != receipt[ORDER[-2]]['after']
            or provenance['package_metadata']['readme_sha256'] != receipt['README.md']['after']):
        raise ValueError('Inconsistent release metadata')
    public = boto3.client('s3', region_name='us-east-1', config=Config(signature_version=UNSIGNED))
    for key in ORDER:
        if sha(args.root / key) != receipt[key]['after']:
            raise ValueError(f'Local corrected file changed: {key}')
        response = public.get_object(Bucket='cellpainting-gallery', Key=PREFIX + key)
        with response['Body'] as stream:
            digest = hashlib.sha256()
            while chunk := stream.read(2**20):
                digest.update(chunk)
        if digest.hexdigest() != receipt[key]['before']:
            raise ValueError(f'Public baseline changed: {key}')
    if not args.upload:
        return
    manager = RefreshingS3Client(1)
    for key in ORDER:
        path = args.root / key
        mime = {'.md': 'text/markdown', '.parquet': 'application/vnd.apache.parquet', '.json': 'application/json'}[path.suffix]
        stage_object(manager, PREFIX + key, path, receipt[key]['after'], path.stat().st_size, mime)
        print(f'Verified in staging: {key}', flush=True)
    print('All six cp_measure replacements and their package metadata verified; public bucket unchanged.', flush=True)


if __name__ == '__main__':
    main()
