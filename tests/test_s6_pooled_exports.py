from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from reproducibility.table_s6 import pool_jump_wide as pooled


def test_site_and_well_exports_have_different_pooling_units(tmp_path, monkeypatch):
    well = 'source__batch__plate__A01'
    sites = [well + '__1', well + '__2']
    matrices = [np.array([[0], [0], [4]], dtype=np.float32), np.array([[8]], dtype=np.float32)]
    frozen = SimpleNamespace(UNION=tmp_path, median_declared=lambda array: np.median(array, axis=0))
    wells = pl.DataFrame({'well_id': [well], 'n_sites': [2], 'excluded_sites': [0],
                          **{name: [value] for name, value in zip(pooled.PHYSICAL, well.split('__'))},
                          pooled.JCP: ['compound'], pooled.INCHI: ['full-key']})
    pl.DataFrame({'well_id': [well, well], 'site': sites, 'source_index': [0, 1], 'origin': ['raw'] * 2,
                  'known_g9_exclusion': [False] * 2}).write_parquet(tmp_path / 'sites.parquet')

    @contextmanager
    def reader(*args):
        yield SimpleNamespace(read=lambda row: ({'model': matrices[row['source_index']]}, {}, None)), lambda: None

    monkeypatch.setattr(pooled, 'site_reader', reader)
    for level in ('well', 'site'):
        (tmp_path / level).mkdir()
    site = pooled.sites_export(tmp_path / 'site', frozen, {}, wells, {'model': 1}, True)
    result = pq.read_table(tmp_path / 'site' / site['parts'][0]['path'])
    assert result['X_0'].to_pylist() == [0, 8] and result['Metadata_N_Tiles'].to_pylist() == [3, 1]
    source = tmp_path / 'source-wells.parquet'
    pq.write_table(pa.table({'well_id': [well], 'nahualX_0': pa.array(np.median(np.vstack(matrices), axis=0))}), source)
    receipt = {'parts': [{'outputs': {'model': {'path': str(source), 'sha256': pooled.sha(source)}}}]}
    summary = pooled.wells_export(tmp_path / 'well', receipt, wells, {'model': 1}, False)
    result = pq.read_table(tmp_path / 'well' / summary['parts'][0]['path'])
    assert result['X_0'].type == pa.float32() and result['X_0'].to_pylist() == [2]
    assert result['Metadata_N_Sites'].to_pylist() == [2] and result[pooled.INCHI].to_pylist() == ['full-key']
