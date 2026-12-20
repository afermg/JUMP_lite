"""Stream completed candidate ledgers into historical-style well medians.

Median is over ALL tiles from ALL sites of a well, not median/mean of site
summaries. A model/well with any excluded site is excluded in its entirety.
This produces private candidate data, not release approval or matched scores.
"""
import argparse
from contextlib import ExitStack, closing
from copy import deepcopy
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from reproducibility.table_s6.dual_exclusions import ExclusionOverlay
from reproducibility.table_s6.embedding_parquet import read_site


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def numerical_contract(contract):
    result = deepcopy(contract)
    result.pop('shard_index')
    # Device UUID is an operational difference, not a different checkpoint.
    result['models'].get('dinov2', {}).pop('cuda_visible_devices', None)
    return result


def validated_sites(manifest, roots, exclusion_overlay=None, *, include_evidence=False):
    """Yield sorted site/arrays/exclusions after full shard coverage preflight."""
    keys = pl.read_parquet(manifest)['Metadata_Site_Key'].to_list()
    if not keys or keys != sorted(set(keys)):
        raise ValueError('Manifest must be sorted and unique')
    overlay = ExclusionOverlay(exclusion_overlay, roots) if exclusion_overlay else None
    common = None
    indices = set()
    streams = []
    with ExitStack() as stack:
        for root in roots:
            root = Path(root)
            contract = json.loads((root / 'contract.json').read_text())
            status = json.loads((root / 'status.json').read_text())
            index, shards = contract['shard_index'], contract['shards']
            if (shards != len(roots) or not 0 <= index < shards or index in indices
                    or contract['limit'] or contract['manifest_sha256'] != digest(manifest)):
                raise ValueError('Shard/manifest contract mismatch')
            indices.add(index)
            comparison = numerical_contract(contract)
            if common is not None and comparison != common:
                raise ValueError('Numerical contracts differ across shards')
            common = comparison
            expected = keys[index::shards]
            if status['stage'] != 'complete' or status['processed'] != len(expected) or status['total'] != len(expected):
                raise ValueError('Extraction incomplete; no partial cohort aggregation')
            db = stack.enter_context(closing(sqlite3.connect(f'file:{(root / "ledger.sqlite").resolve()}?mode=ro', uri=True)))
            db.execute('BEGIN')
            actual = [r[0] for r in db.execute('SELECT site FROM sites ORDER BY site')]
            if actual != expected:
                raise ValueError('Missing, unexpected or wrong-shard ledger sites')
            def records(connection, directory):
                for row in connection.execute('SELECT site, output, sha256, receipt FROM sites ORDER BY site'):
                    yield row[0], directory, *row[1:]
            streams.append(records(db, root))
        expected_models = set(common['models'])
        if not expected_models or not expected_models <= {'dinov2', 'dinov2_random', 'subcell', 'openphenom'}:
            raise ValueError('Unexpected model names')
        if common['dual']:
            expected_models.update(('dinov2_dual', 'dinov2_dna_er_rna'))
        for key, root, relative, checksum, receipt_text in heapq.merge(*streams, key=lambda r: r[0]):
            receipt = json.loads(receipt_text)
            arrays = read_site(root, key, relative, checksum, common.get('output_format'))
            excluded = (overlay.apply(root, key, checksum, receipt_text, expected_models)
                        if overlay else receipt['excluded'])
            if (set(arrays) != set(receipt['models']) or set(arrays) & set(excluded)
                    or set(arrays) | set(excluded) != expected_models):
                raise ValueError('Unaccounted models or conflicting exclusions')
            for name, array in arrays.items():
                if (array.ndim != 2 or min(array.shape) < 1 or not np.isfinite(array).all()
                        or list(array.shape) != receipt['models'][name]):
                    raise ValueError('Invalid embedding shape/finiteness/receipt')
            if common['dual'] and 'dinov2_dual' in arrays:
                if not {'dinov2', 'dinov2_dna_er_rna'} <= set(arrays):
                    raise ValueError('Dual embedding lacks constituent passes')
                if not np.array_equal(arrays['dinov2_dual'], np.concatenate(
                        [arrays['dinov2'], arrays['dinov2_dna_er_rna']], axis=1)):
                    raise ValueError('Dual concatenation differs')
            if include_evidence:
                yield key, arrays, excluded, {'shard': str(root), 'sha256': checksum, 'source': receipt['source']}
            else:
                yield key, arrays, excluded
        if overlay:
            overlay.finish()


def well_medians(sites):
    """Bounded memory: retain only the current well's tiles."""
    current, buffers, rejected, count = None, {}, {}, 0

    def finish():
        medians = {name: np.median(np.concatenate(values, axis=0), axis=0)
                   for name, values in buffers.items() if name not in rejected}
        return current, medians, rejected.copy(), count

    for key, arrays, excluded in sites:
        parts = key.split('__')
        if len(parts) != 5:
            raise ValueError('Invalid site key')
        well = '__'.join(parts[:4])
        if current is not None and well != current:
            if well < current:
                raise ValueError('Sites not sorted by well')
            yield finish()
            buffers, rejected, count = {}, {}, 0
        current = well
        count += 1
        for name, reason in excluded.items():
            rejected.setdefault(name, []).append({'site': key, 'reason': reason})
        for name, array in arrays.items():
            if name in buffers and array.shape[1] != buffers[name][0].shape[1]:
                raise ValueError('Feature dimension changed within well')
            buffers.setdefault(name, []).append(array)
    if current is not None:
        yield finish()


def aggregate(manifest, roots, output, exclusion_overlay=None):
    overlay_sha = digest(exclusion_overlay) if exclusion_overlay else None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts, batches, writers = {}, {}, {}
    coverage_rows = []
    coverage_writer = None

    def flush(model):
        rows = batches[model]
        if not rows:
            return
        schema = pa.schema([('well_id', pa.string())] +
                           [(name, pa.float32()) for name in sorted(rows[0]) if name != 'well_id'])
        table = pa.Table.from_pylist(rows, schema=schema)
        if model not in writers:
            writers[model] = pq.ParquetWriter(output / f'{model}.parquet', table.schema)
        writers[model].write_table(table)
        batches[model] = []

    def flush_coverage():
        nonlocal coverage_writer, coverage_rows
        if not coverage_rows:
            return
        table = pa.Table.from_pylist(coverage_rows)
        if coverage_writer is None:
            coverage_writer = pq.ParquetWriter(output / 'coverage.parquet', table.schema)
        coverage_writer.write_table(table)
        coverage_rows = []

    try:
        wells = 0
        for well, models, excluded, sites in well_medians(validated_sites(manifest, roots, exclusion_overlay)):
            wells += 1
            coverage_rows.append({'well_id': well, 'n_sites': sites,
                                  'valid_models_json': json.dumps(sorted(models)),
                                  'exclusions_json': json.dumps(excluded, sort_keys=True)})
            for model, vector in models.items():
                row = {'well_id': well, **{f'nahualX_{i}': float(x) for i, x in enumerate(vector)}}
                batches.setdefault(model, []).append(row)
                counts[model] = counts.get(model, 0) + 1
                if len(batches[model]) >= 256:
                    flush(model)
            if len(coverage_rows) >= 256:
                flush_coverage()
        for model in batches:
            flush(model)
        flush_coverage()
    finally:
        for writer in writers.values():
            writer.close()
        if coverage_writer is not None:
            coverage_writer.close()
    if exclusion_overlay and digest(exclusion_overlay) != overlay_sha:
        raise ValueError('Exclusion overlay changed during aggregation')
    receipt = {'protocol': 'well-median-all-tiles-v1', 'manifest_sha256': digest(manifest),
               'input_contracts': {str(r): digest(Path(r)/'contract.json') for r in roots},
               'input_output_bytes_verified': True, 'source_image_bytes_revalidated': False,
               'wells_in_manifest': wells, 'valid_wells_by_model': counts,
               'exclusion_policy': 'exclude whole model/well if any site excluded',
               'files': {p.name: digest(p) for p in output.glob('*.parquet')},
               'aggregator_sha256': digest(__file__), 'scientific_validation_complete': False}
    if exclusion_overlay:
        receipt['exclusion_overlay'] = {'path': str(exclusion_overlay), 'sha256': overlay_sha}
    # Absence of this exclusive final receipt marks any failed/partial output.
    with (output/'COMPLETE.json').open('x') as handle:
        json.dump(receipt, handle, indent=2)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--shard', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclusion-overlay', type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.manifest, args.shard, args.output, args.exclusion_overlay)))


if __name__ == '__main__':
    main()
