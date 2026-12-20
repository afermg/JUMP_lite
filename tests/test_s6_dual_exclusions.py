import json
import sqlite3

import numpy as np
import polars as pl
import pytest

from reproducibility.table_s6.aggregate import aggregate, digest, validated_sites
from reproducibility.table_s6.dual_exclusions import (
    CONSTANT, DUAL, EXTRA, SOURCE, additions, build_overlay,
)


def fixture(tmp_path, optional=False):
    root = tmp_path / 'source'
    root.mkdir()
    keys = ['s__b__p__A01__0', 's__b__p__A01__1', 's__b__p__B01__0']
    manifest = tmp_path / 'manifest.parquet'
    pl.DataFrame({'Metadata_Site_Key': keys}).write_parquet(manifest)
    contract = {'source': SOURCE, 'dual': True, 'models': {'dinov2': {}},
                'protocol': 'JL-table-S6-candidate-20261112', 'shards': 1,
                'shard_index': 0, 'limit': 0, 'manifest_sha256': digest(manifest)}
    (root / 'contract.json').write_text(json.dumps(contract))
    (root / 'status.json').write_text(json.dumps({'stage': 'complete', 'processed': 3, 'total': 3}))
    db = sqlite3.connect(root / 'ledger.sqlite')
    db.execute('CREATE TABLE sites(site TEXT PRIMARY KEY, output TEXT, sha256 TEXT, receipt TEXT)')
    for i, key in enumerate(keys):
        arrays = {'dinov2': np.array([[1., 2.]]), EXTRA: np.array([[3., 4.]]),
                  DUAL: np.array([[1., 2., 3., 4.]])}
        excluded = {}
        if i == 0:
            arrays = {'dinov2': arrays['dinov2']} if optional else {}
            excluded = {DUAL if optional else 'dinov2': CONSTANT}
        output = root / (key + '.npz')
        np.savez(output, **arrays)
        receipt = {'models': {k: list(v.shape) for k, v in arrays.items()}, 'excluded': excluded}
        db.execute('INSERT INTO sites VALUES(?,?,?,?)',
                   (key, output.name, digest(output), json.dumps(receipt)))
    db.commit()
    db.close()
    return manifest, root


@pytest.mark.parametrize('optional', [False, True])
def test_overlay_is_explicit_and_excludes_entire_well(tmp_path, optional):
    manifest, root = fixture(tmp_path, optional)
    before = digest(root / 'ledger.sqlite')
    with pytest.raises(ValueError, match='Unaccounted'):
        list(validated_sites(manifest, [root]))
    path = tmp_path / 'overlay.json'
    build_overlay([root], path)
    result = aggregate(manifest, [root], tmp_path / 'out', path)
    assert digest(root / 'ledger.sqlite') == before
    assert result['valid_wells_by_model'][EXTRA] == 1
    assert result['valid_wells_by_model'][DUAL] == 1
    assert result['valid_wells_by_model']['dinov2'] == (2 if optional else 1)
    assert result['exclusion_overlay']['sha256'] == digest(path)
    assert result['source_image_bytes_revalidated'] is False


@pytest.mark.parametrize('mutation', ['reason', 'output', 'receipt', 'unused', 'empty',
                                      'binding', 'unknown-producer', 'bytes', 'incomplete'])
def test_overlay_does_not_weaken_guards(tmp_path, mutation):
    manifest, root = fixture(tmp_path)
    path = tmp_path / 'overlay.json'
    value = build_overlay([root], path)
    spec = value['roots'][str(root.resolve())]
    key = next(iter(spec['entries']))
    if mutation == 'reason':
        spec['entries'][key]['add_excluded'][EXTRA] = 'fabricated'
    elif mutation == 'output':
        spec['entries'][key]['output_sha256'] = 'wrong'
    elif mutation == 'receipt':
        spec['entries'][key]['receipt_sha256'] = 'wrong'
    elif mutation == 'unused':
        spec['entries']['absent-site'] = spec['entries'][key].copy()
    elif mutation == 'empty':
        spec['entries'] = {}
    elif mutation == 'binding':
        spec['bound_files']['contract.json'] = 'wrong'
    elif mutation == 'unknown-producer':
        p = root / 'contract.json'
        c = json.loads(p.read_text())
        c['source']['reproducibility/table_s6/reprocess.py'] = 'unknown'
        p.write_text(json.dumps(c))
        spec['bound_files']['contract.json'] = digest(p)
    elif mutation == 'bytes':
        (root / (key + '.npz')).write_bytes(b'changed')
    elif mutation == 'incomplete':
        (root / 'status.json').write_text('{"stage":"running"}')
    path.chmod(0o644)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        aggregate(manifest, [root], tmp_path / 'out', path)
    assert not (tmp_path / 'out/COMPLETE.json').exists()


def test_builder_rejects_running_producer(tmp_path):
    _, root = fixture(tmp_path)
    (root / 'status.json').write_text('{"stage":"running"}')
    with pytest.raises(ValueError, match='complete'):
        build_overlay([root], tmp_path / 'overlay.json')
    assert not (tmp_path / 'overlay.json').exists()


@pytest.mark.parametrize('receipt', [
    {'models': {}, 'excluded': {}},
    {'models': {}, 'excluded': {'dinov2': 'CUDA failure'}},
    {'models': {EXTRA: [1, 2]}, 'excluded': {'dinov2': CONSTANT}},
    {'models': {'dinov2': [1, 2]}, 'excluded': {'dinov2': CONSTANT}},
])
def test_only_exact_omission_patterns_are_accepted(receipt):
    with pytest.raises(ValueError):
        additions(receipt, {'dinov2', EXTRA, DUAL})


def test_original_receipt_mutation_is_rejected(tmp_path):
    manifest, root = fixture(tmp_path)
    path = tmp_path / 'overlay.json'
    build_overlay([root], path)
    with sqlite3.connect(root / 'ledger.sqlite') as db:
        key, text = db.execute('SELECT site,receipt FROM sites ORDER BY site LIMIT 1').fetchone()
        rec = json.loads(text)
        rec['source_changed'] = True
        db.execute('UPDATE sites SET receipt=? WHERE site=?', (json.dumps(rec), key))
    with pytest.raises(ValueError, match='bound source'):
        list(validated_sites(manifest, [root], path))


def test_overlay_file_mutation_midstream_rejected(tmp_path):
    manifest, root = fixture(tmp_path)
    path = tmp_path / 'overlay.json'
    build_overlay([root], path)
    generator = validated_sites(manifest, [root], path)
    next(generator)
    path.chmod(0o644)
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='changed overlay'):
        list(generator)
