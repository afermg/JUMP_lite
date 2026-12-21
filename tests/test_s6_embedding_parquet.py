import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

from reproducibility.table_s6 import reprocess
from reproducibility.table_s6.aggregate import digest, validated_sites
from reproducibility.table_s6.convert_embeddings import convert
from reproducibility.table_s6.grouped_embeddings import COORDINATES, INCHI, JCP, SITE_SCHEMA, export, finish_part, site_metadata
from reproducibility.table_s6.embedding_parquet import FORMAT, LONG_FORMAT, decode, read_site, site_path, template, write_site


SITE = 'source_2__20210816_Batch_9__1086292433__A02__0'


@pytest.mark.parametrize('model,width,label', [('dinov2', 384, 'dinov2'), ('dinov2_random', 384, 'random'),
                                              ('openphenom', 384, 'openphenom'), ('subcell', 1536, 'clip01'),
                                              ('dinov2_dual', 768, 'dinov2_dual'),
                                              ('dinov2_dna_er_rna', 384, 'dinov2_dna_er_rna')])
def test_wide_schema_and_coordinates(tmp_path, model, width, label):
    values = np.arange(2 * width, dtype=np.float32).reshape(2, width)
    values[0, 0] = -0.
    path, checksum = write_site(tmp_path, SITE, {model: values}, {})
    table = pq.read_table((tmp_path / path).with_name(model + '.parquet'))
    assert table.schema == pa.schema([('tile', pa.int64()), ('label', pa.int64()), ('object', pa.string()),
                                      ('tp', pa.uint8()), *((f'X_{index}', pa.float32()) for index in range(width))])
    assert table.num_rows == 2
    assert table.select(['tile', 'object', 'X_1']).slice(1, 1).to_pylist() == [dict(tile=1, object=label, X_1=float(width + 1))]
    assert read_site(tmp_path, SITE, path, checksum, FORMAT)[model].tobytes() == values.tobytes()
    with pytest.raises(FileExistsError):
        write_site(tmp_path, SITE, {model: values}, {})


def test_legacy_long_reader():
    values = np.arange(768, dtype=np.float32)
    table = template('dinov2', 2).set_column(4, 'value', pa.array(values))
    output = pa.BufferOutputStream()
    pq.write_table(table, output)
    data = output.getvalue()
    assert decode(data, 'dinov2', LONG_FORMAT).tobytes() == values.tobytes()
    with pytest.raises(ValueError, match='wide'):
        decode(data, 'dinov2')


def test_pipeline_and_migration(tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.parquet'
    metadata = pa.Table.from_pylist([dict(zip(COORDINATES.names, [SITE, *SITE.split('__')[:-1], 0]))], schema=COORDINATES)
    pq.write_table(metadata, manifest)
    store = tmp_path / 'images'
    source = store / SITE
    image = zarr.open_array(source, mode='w', shape=(5, 2, 4), chunks=(5, 2, 2), dtype='u2', zarr_format=2)
    image[:] = 7
    _, evidence = reprocess.load_image(store, SITE)
    values = np.arange(768, dtype=np.float32).reshape(2, 384)
    monkeypatch.setattr(reprocess, 'Predictors', lambda *args: SimpleNamespace(models={}, provenance={'dinov2': {}}))
    monkeypatch.setattr(reprocess, 'infer_site', lambda *args: ({'dinov2': values}, {}))
    fresh = tmp_path / 'fresh'
    args = SimpleNamespace(output=fresh, manifest=manifest, store=store, overlay=None, models='dinov2',
                           allocation=None, random_checkpoint=None, random_sha256=None, codec='MQ',
                           batch_size=1, dual=False, shard_index=0, shards=1, limit=0)
    reprocess.run(args)
    reprocess.run(args)
    image[:, :, 2:] = 8
    with pytest.raises(ValueError, match='Source changed'):
        reprocess.run(args)
    final_dir = tmp_path / 'fresh-grouped'
    final_table = pq.read_table(final_dir / 'part-00000/dinov2.parquet')
    assert final_table['Metadata_Site_Key'].to_pylist() == [SITE, SITE]
    assert final_table.select(COORDINATES.names).to_pylist() == metadata.to_pylist() * 2
    assert final_table[JCP].to_pylist() == ['JCP2022_033924'] * 2
    assert final_table[INCHI].to_pylist() == ['IAZDPXIOMUYVGZ-UHFFFAOYSA-N'] * 2
    assert final_table['tile'].to_pylist() == [0, 1]
    assert json.loads((final_dir / 'manifest.json').read_bytes())['stage'] == 'complete'
    assert not list(fresh.rglob('*.npz'))
    assert list(validated_sites(manifest, [fresh]))[0][1]['dinov2'].tobytes() == values.tobytes()
    legacy = tmp_path / 'legacy'
    contract = json.loads((fresh / 'contract.json').read_text())
    del contract['output_format']
    db = reprocess.open_ledger(legacy, contract)
    np.savez(legacy / 'old.npz', dinov2=values)
    old_hash = digest(legacy / 'old.npz')
    db.execute('INSERT INTO sites VALUES(?,?,?,?)', (SITE, 'old.npz', old_hash, json.dumps(
        dict(source=evidence, models={'dinov2': [2, 384]}, excluded={}))))
    db.commit()
    db.close()
    (legacy / 'status.json').write_bytes((fresh / 'status.json').read_bytes())
    migrated = tmp_path / 'converted'
    for _ in range(2):
        assert convert(manifest, [legacy], migrated)['parquet_files'] == 1
    relative = site_path(SITE).with_name('dinov2.parquet')
    direct = pq.read_table(fresh / relative)
    assert direct.column_names == ['tile', 'label', 'object', 'tp', *(f'X_{index}' for index in range(384))]
    assert direct.num_rows == len(values)
    assert direct.equals(pq.read_table(migrated / relative))
    assert list(validated_sites(manifest, [migrated]))[0][1]['dinov2'].tobytes() == values.tobytes()
    assert digest(legacy / 'old.npz') == old_hash
    exported = tmp_path / 'grouped-from-npz'
    export(manifest, [legacy], exported)
    assert final_table.equals(pq.read_table(exported / 'part-00000/dinov2.parquet'))
    (migrated / site_path(SITE)).with_name('dinov2.parquet').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        convert(manifest, [legacy], migrated)


def test_excluded_site_has_no_parquet(tmp_path):
    relative, checksum = write_site(tmp_path, SITE, {}, {'dinov2': 'constant channel'})
    assert not list(tmp_path.rglob('*.parquet'))
    assert read_site(tmp_path, SITE, relative, checksum, FORMAT) == {}
    assert json.loads((tmp_path / relative).read_text())['excluded'] == {'dinov2': 'constant channel'}


def test_grouped_part_keeps_site_boundaries_and_exclusions(tmp_path):
    first = np.arange(384, dtype=np.float32).reshape(1, -1)
    first[0, 0] = -0.
    second = np.full((3, 384), 2., dtype=np.float32)
    rows = [('a', {'dinov2': first}, {}, {'sha256': 'a'}),
            ('b', {}, {'dinov2': 'constant'}, {'sha256': 'b'}),
            ('c', {'dinov2': second}, {}, {'sha256': 'c'})]
    directory = tmp_path / 'part-00000'
    metadata = pa.Table.from_pylist([dict(zip(SITE_SCHEMA.names, [key, 'source_4', 'batch', 'plate', 'A01', number]))
                                     for number, (key, *_) in enumerate(rows)], schema=SITE_SCHEMA)
    part = finish_part(directory, rows, metadata)
    assert finish_part(directory, rows, metadata) == part
    assert part['sites'] == 3 and part['excluded'] == {'b': {'dinov2': 'constant'}}
    table = pq.read_table(directory / 'dinov2.parquet')
    assert table['Metadata_Site_Key'].to_pylist() == ['a', 'c', 'c', 'c']
    assert table['tile'].to_pylist() == [0, 0, 1, 2]
    assert table['Metadata_Site'].to_pylist() == [0, 2, 2, 2]
    assert np.column_stack([table[f'X_{i}'].to_numpy() for i in range(384)]).tobytes() == np.concatenate([first, second]).tobytes()
    (directory / 'dinov2.parquet').write_bytes(b'damaged')
    with pytest.raises(ValueError, match='mismatch'):
        finish_part(directory, rows, metadata)


def test_annotations_preserve_order_and_unmatched_sites(tmp_path):
    keys = ['unmapped__batch__plate__A01__0', 'source_13__20220914_Run1__CP-CC9-R1-01__A02__0', SITE]
    fields = [dict(zip(COORDINATES.names, [key, *key.split('__')[:-1], 0])) for key in keys]
    path = tmp_path / 'sites.parquet'
    pq.write_table(pa.Table.from_pylist(fields, schema=COORDINATES), path)
    annotated = site_metadata(path)
    assert annotated['Metadata_Site_Key'].to_pylist() == keys
    assert annotated[JCP].to_pylist() == [None, 'JCP2022_800002', 'JCP2022_033924']
    assert annotated[INCHI].to_pylist() == [None, None, 'IAZDPXIOMUYVGZ-UHFFFAOYSA-N']


def test_inconsistent_manifest_metadata_is_rejected(tmp_path):
    metadata = pa.Table.from_pylist([dict(zip(SITE_SCHEMA.names, [SITE, 'source_4', 'batch', 'plate', 'A01', 1]))], schema=SITE_SCHEMA)
    path = tmp_path / 'bad.parquet'
    pq.write_table(metadata, path)
    with pytest.raises(ValueError, match='inconsistent'):
        site_metadata(path)


def test_only_last_full_shard_finalizes(tmp_path, monkeypatch):
    from reproducibility.table_s6 import grouped_embeddings
    roots = [tmp_path / f'shard-{index}' for index in range(2)]
    def extract(args):
        args.output.mkdir(exist_ok=True)
        (args.output / 'status.json').write_text('{"stage": "complete"}')
    calls = []
    monkeypatch.setattr(reprocess, 'extract_shard', extract)
    monkeypatch.setattr(grouped_embeddings, 'export', lambda *args: calls.append(args))
    args = SimpleNamespace(output=roots[0], shards=2, shard_index=0, limit=0, manifest=tmp_path / 'sites')
    reprocess.run(args)
    assert not calls
    args.output, args.shard_index = roots[1], 1
    reprocess.run(args)
    assert calls == [(args.manifest, roots, tmp_path / 'grouped')]
    args.limit = 1
    reprocess.run(args)
    assert len(calls) == 1
