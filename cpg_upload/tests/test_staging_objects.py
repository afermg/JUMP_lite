import base64
import hashlib
from pathlib import Path
import sys
from unittest.mock import Mock

from botocore.exceptions import ClientError
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from staging_objects import stage_object


@pytest.mark.parametrize('existing,matching', [(False, True), (True, True), (True, False)])
def test_staging_is_create_only_and_verifies_remote_bytes(existing, matching):
    manager = Mock()
    client = manager.client.return_value
    digest = hashlib.sha256(b'new')
    if existing:
        client.put_object.side_effect = ClientError({'Error': {'Code': 'PreconditionFailed'},
            'ResponseMetadata': {'HTTPStatusCode': 412}}, 'PutObject')
    checksum = base64.b64encode(digest.digest()).decode()
    client.head_object.return_value = {'ContentLength': 3, 'ChecksumSHA256': checksum if matching else 'different'}
    if matching:
        stage_object(manager, 'test', b'new', digest.hexdigest(), 3, 'application/json')
    else:
        with pytest.raises(ValueError, match='not overwriting'):
            stage_object(manager, 'test', b'new', digest.hexdigest(), 3, 'application/json')
    args = client.put_object.call_args.kwargs
    assert args['IfNoneMatch'] == '*' and args['ChecksumSHA256'] == checksum
    assert args['Bucket'] == 'staging-cellpainting-gallery'
    client.head_object.assert_called_once_with(Bucket=args['Bucket'], Key='test',
        ExpectedBucketOwner=args['ExpectedBucketOwner'], ChecksumMode='ENABLED')
