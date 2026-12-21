"""Write a new staging object or verify an identical object on resume."""
import base64
import hashlib
import io
from pathlib import Path

from botocore.exceptions import ClientError

from upload_profiles_to_staging import ACCOUNT_ID, BUCKET


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def stage_object(manager, key, payload, checksum, size, content_type):
    remote = dict(Bucket=BUCKET, Key=key, ExpectedBucketOwner=ACCOUNT_ID)
    encoded = base64.b64encode(bytes.fromhex(checksum)).decode()
    with (payload.open('rb') if isinstance(payload, Path) else io.BytesIO(payload)) as body:
        try:
            manager.client().put_object(**remote, Body=body, ContentLength=size, ContentType=content_type,
                                        IfNoneMatch='*', ChecksumSHA256=encoded)
        except ClientError as error:
            if error.response['ResponseMetadata']['HTTPStatusCode'] != 412:
                raise
    head = manager.client().head_object(**remote, ChecksumMode='ENABLED')
    if head.get('ChecksumSHA256') != encoded or head['ContentLength'] != size:
        raise ValueError(f'Conflicting staged bytes; not overwriting {key}')
