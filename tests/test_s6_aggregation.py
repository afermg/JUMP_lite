import json
import sqlite3

import numpy as np
import polars as pl
import pytest

from reproducibility.table_s6.aggregate import aggregate, digest, validated_sites, well_medians


def site(well, index):
    return f'source_1__batch__plate__{well}__{index}'


def fixture(tmp_path, shards=2):
    keys = [site('A01', i) for i in range(3)] + [site('B01', 0)]
    manifest = tmp_path/'manifest.parquet'
    pl.DataFrame({'Metadata_Site_Key': keys}).write_parquet(manifest)
    roots = []
    for shard in range(shards):
        root = tmp_path/f'shard-{shard}'
        root.mkdir()
        roots.append(root)
        contract = {'shard_index': shard, 'shards': shards, 'limit': 0,
                    'manifest_sha256': digest(manifest), 'dual': False,
                    'models': {'dinov2': {'cuda_visible_devices': str(shard), 'weight_sha': 'fixed'}}}
        (root/'contract.json').write_text(json.dumps(contract))
        (root/'status.json').write_text(json.dumps({'stage': 'complete', 'processed': len(keys[shard::shards]), 'total': len(keys[shard::shards])}))
        db = sqlite3.connect(root/'ledger.sqlite')
        db.execute('CREATE TABLE sites(site TEXT PRIMARY KEY, output TEXT, sha256 TEXT, receipt TEXT)')
        for key in keys[shard::shards]:
            value = np.array([[0.], [1.], [2.]]) if key.endswith('__0') else np.array([[100.]])
            path = root/f'{key}.npz'
            np.savez(path, dinov2=value)
            receipt = {'models': {'dinov2': list(value.shape)}, 'excluded': {}}
            db.execute('INSERT INTO sites VALUES(?,?,?,?)', (key, path.name, digest(path), json.dumps(receipt)))
        db.commit()
        db.close()
    return manifest, roots


def test_all_tiles_median_not_site_summary(tmp_path):
    manifest, roots = fixture(tmp_path)
    result = aggregate(manifest, roots, tmp_path/'aggregate')
    f = pl.read_parquet(tmp_path/'aggregate/dinov2.parquet')
    assert f['nahualX_0'].to_list() == [2., 1.]
    assert result['valid_wells_by_model'] == {'dinov2': 2}
    assert result['source_image_bytes_revalidated'] is False
    assert (tmp_path/'aggregate/COMPLETE.json').exists()
    with pytest.raises(FileExistsError):
        aggregate(manifest, roots, tmp_path/'aggregate')


def test_exclusion_drops_entire_model_well():
    rows = [(site('A01',0), {'dinov2': np.ones((2,3))}, {}),
            (site('A01',1), {}, {'dinov2':'constant DNA'}),
            (site('B01',0), {'dinov2': np.ones((1,3))}, {})]
    result = list(well_medians(rows))
    assert result[0][1] == {}
    assert result[0][3] == 2
    assert result[0][2]['dinov2'][0]['reason'] == 'constant DNA'
    assert 'dinov2' in result[1][1]


@pytest.mark.parametrize('mutation', ['incomplete','missing','wrong-shard','bytes','contract','manifest','receipt','nan','path'])
def test_fail_closed(tmp_path, mutation):
    manifest, roots = fixture(tmp_path)
    root = roots[0]
    if mutation == 'incomplete':
        (root/'status.json').write_text('{"stage":"running"}')
    elif mutation == 'contract':
        c=json.loads((root/'contract.json').read_text())
        c['models']['dinov2']['weight_sha']='changed'
        (root/'contract.json').write_text(json.dumps(c))
    elif mutation == 'manifest':
        pl.DataFrame({'Metadata_Site_Key':[site('X01',0)]}).write_parquet(manifest)
    else:
        db=sqlite3.connect(root/'ledger.sqlite')
        key, output, _, receipt = db.execute('select * from sites order by site limit 1').fetchone()
        if mutation == 'missing':
            db.execute('delete from sites where site=?',(key,))
        if mutation == 'wrong-shard':
            db.execute('update sites set site=? where site=?',(site('A01',1),key))
        if mutation == 'bytes':
            (root/output).write_bytes(b'changed')
        if mutation == 'receipt':
            r=json.loads(receipt)
            r['models']['dinov2']=[5,99]
            db.execute('update sites set receipt=? where site=?',(json.dumps(r),key))
        if mutation == 'nan':
            np.savez(root/output,dinov2=np.array([[float('nan')],[0.],[1.]]))
            db.execute('update sites set sha256=? where site=?',(digest(root/output),key))
        if mutation == 'path':
            db.execute('update sites set output=? where site=?',('../outside.npz',key))
        db.commit()
        db.close()
    with pytest.raises(ValueError):
        aggregate(manifest,roots,tmp_path/'bad-output')
    assert not (tmp_path/'bad-output/COMPLETE.json').exists()


def test_no_partial_shard_set(tmp_path):
    manifest,roots=fixture(tmp_path)
    with pytest.raises(ValueError, match='Shard/manifest'):
        list(validated_sites(manifest,roots[:1]))


def test_historical_duckdb_median_parity():
    import duckdb
    values=np.array([[1.2,-1.5],[4.1,3.2],[8.0,6.7],[100.5,10.2]],dtype=np.float32)
    frame=pl.DataFrame({'a':values[:,0],'b':values[:,1]}).to_arrow()
    with duckdb.connect() as con:
        con.register('tiles',frame)
        expected=np.array(con.execute('select median(a), median(b) from tiles').fetchone())
    got=list(well_medians([(site('A01',0),{'dinov2':values[:3]},{}),
                           (site('A01',1),{'dinov2':values[3:]},{})]))[0][1]['dinov2']
    np.testing.assert_allclose(got,expected,rtol=1e-7,atol=1e-7)
