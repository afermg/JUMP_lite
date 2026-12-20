"""Build private JUMP-wide site and well median Parquets from the frozen union."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


PLAN_HASH = '4ecb0a1b7a6ac9d2ca17b7bcf5a12ed70ef5375a48aced2d77d425c98888e914'
WELLS_HASH = '6179eea2003723e6c89f79e0faa68f9353e7003e67efa73ceef5cc6414792310'
ANNOTATION_HASHES = {'well': 'fde9fe0678b8d9973f17e106e4cf7e62017110ee3b700f10e27122e1d5f291a1',
                     'compound': '8885960e92ebd99eb33699a79129f517e668d78dd94f0d7478d39c9825bd3c0a'}
PHYSICAL = ['Metadata_Source', 'Metadata_Batch', 'Metadata_Plate', 'Metadata_Well']
JCP, INCHI = 'Metadata_JCP2022', 'Metadata_InChIKey'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(path, checksum):
    if sha(path) != checksum:
        raise ValueError(f'Input checksum changed: {path}')
    return Path(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path):
    return json.loads(path.read_bytes())


def annotations(wells, directory):
    paths = {name: checked(directory / f'{name}.csv.gz', checksum) for name, checksum in ANNOTATION_HASHES.items()}
    mapping = pl.read_csv(paths['well'])
    compounds = pl.read_csv(paths['compound'], columns=[JCP, INCHI])
    assert compounds[INCHI].n_unique() == compounds.height and not compounds[INCHI].null_count()
    parts = pl.col('well_id').str.split_exact('__', 3).struct.rename_fields(PHYSICAL)
    annotated = (wells.with_columns(parts.alias('parts')).unnest('parts')
                 .join(mapping, on=[PHYSICAL[index] for index in (0, 2, 3)], how='left', validate='m:1')
                 .join(compounds, on=JCP, how='left', validate='m:1'))
    assert annotated.height == annotated['well_id'].n_unique() == wells.height
    return annotated


def attach(frame, wells):
    left = frame.join(wells, on='well_id', how='left', maintain_order='left', validate='m:1')
    assert not left['Metadata_Source'].null_count()
    return left.rename({'well_id': 'Metadata_Well_Key'})


def write_part(root, model, number, metadata, features):
    target = root / model / f'part-{number:05}.parquet'
    target.parent.mkdir(exist_ok=True)
    names = [f'X_{index}' for index in range(len(features))]
    table = pa.Table.from_arrays([*metadata.to_arrow().columns, *features], names=[*metadata.columns, *names])
    temporary = target.with_suffix('.partial')
    pq.write_table(table, temporary, compression='zstd', use_byte_stream_split=names,
                   use_dictionary=metadata.columns, write_statistics=metadata.columns, row_group_size=2048)
    restored = pq.ParquetFile(temporary).read(use_threads=False)
    assert restored.equals(table)
    temporary.rename(target)
    return dict(path=str(target.relative_to(root)), rows=len(table), sha256=sha(target))


@contextmanager
def site_reader(frozen, plan):
    sys.path.insert(0, str(frozen.RAW_HELPER))
    from raw_terminal_admission import CODE, check_code, consumer, lease
    validator = load_module(frozen.VALIDATOR, 'union_validator')
    raw = load_json(CODE / 'PLAN.json')
    raw_review = load_json(frozen.PRIOR / 'raw-validation-review.json')['fresh_admission']
    indexes = load_json(frozen.INDEX / 'COMPLETE.json')['chunks']
    contract = load_json(frozen.PRODUCTION / '_contracts/nonlite_tiff.json')
    code = check_code()
    with ExitStack() as stack:
        snapshots = stack.enter_context(lease.completed_codec_lease(raw['specs'], codec=raw['codec'],
                                       manifest_sha256=raw['manifest_sha256'], protocol=raw['protocol']))
        assert list(snapshots) == raw_review['lease_snapshots']
        identities, locks = {}, {}
        for item in indexes:
            ledger = Path(item['ledger'])
            lock = ledger.with_name('.' + ledger.stem + '.s6merged.lock')
            handle = stack.enter_context(os.fdopen(os.open(lock, os.O_RDONLY | os.O_NOFOLLOW), 'rb'))
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            locks[lock] = validator.identity(os.fstat(handle.fileno()))
            identities[str(ledger)] = validator.identity(ledger.lstat())

        def guard():
            frozen.inactive()
            assert consumer.live_stage(raw) == raw_review['stage_evidence'] and check_code() == code
            assert all(validator.identity(path.lstat()) == identity for path, identity in locks.items())
            assert all(validator.identity(Path(path).lstat()) == identity for path, identity in identities.items())

        guard()
        yield frozen.Reader(contract, raw, validator, indexes, identities), guard
        guard()
    for path, checksum in plan['bindings'].items():
        checked(path, checksum)


def sites_export(root, frozen, plan, wells, dimensions, pilot):
    sites = pl.read_parquet(frozen.UNION / 'sites.parquet')
    if pilot:
        sites = sites.filter(pl.col('well_id').is_in(wells['well_id'].implode()))
    sites = sites.sort('origin', 'source_index')
    parts, excluded = [], []
    counts = Counter()
    with site_reader(frozen, plan) as (reader, guard), ThreadPoolExecutor(4) as workers, duckdb.connect() as reference:
        def pool_site(row):
            arrays, exclusions, _ = reader.read(row)
            assert set(arrays) | set(exclusions) == set(dimensions)
            return {model: (len(matrix), frozen.median_declared(matrix)) for model, matrix in arrays.items()}, exclusions, arrays if pilot else None

        for number, block in enumerate(sites.iter_slices(8192)):
            guard()
            vectors = {model: [] for model in dimensions}
            positions = {model: [] for model in dimensions}
            tiles = {model: [] for model in dimensions}
            block_rows = block.to_dicts()
            for start in range(0, len(block_rows), 64):
                small = block_rows[start:start + 64]
                for position, (medians, missing, original) in enumerate(workers.map(pool_site, small), start):
                    for model, (count, vector) in medians.items():
                        if pilot:
                            matrix = original[model]
                            reference.register('tile_values', pa.table({'feature': np.tile(np.arange(len(vector)), count), 'value': matrix.ravel()}))
                            expected = reference.sql('select median(value) from tile_values group by feature order by feature').fetchnumpy()
                            np.testing.assert_array_equal(vector, next(iter(expected.values())))
                        positions[model].append(position)
                        tiles[model].append(count)
                        vectors[model].append(vector)
                    if missing:
                        excluded.append(dict(site=block_rows[position]['site'], models=missing))
            ids = (block.select('well_id', pl.col('site').alias('Metadata_Site_Key'),
                                pl.col('site').str.split('__').list.last().cast(pl.Int64).alias('Metadata_Site')))
            meta = attach(ids, wells.drop('n_sites', 'excluded_sites'))
            for model, width in dimensions.items():
                if not vectors[model]:
                    continue
                values = np.stack(vectors[model]).T.copy()
                assert values.shape == (width, len(tiles[model]))
                part_meta = meta[positions[model]].with_columns(pl.Series('Metadata_N_Tiles', tiles[model], dtype=pl.UInt32))
                parts.append(write_part(root, model, number, part_meta, [pa.array(column) for column in values]))
                counts[model] += len(part_meta)
            print(f'site part {number}: {len(block)} sites', flush=True)
    assert len(excluded) == sites['known_g9_exclusion'].sum()
    assert all(counts[model] + sum(model in row['models'] for row in excluded) == sites.height for model in dimensions)
    return dict(parts=parts, rows=dict(counts), excluded=excluded, attempted=sites.height)


def wells_export(root, receipt, wells, dimensions, pilot):
    parts, counts = [], Counter()
    expected_ids = sorted(wells.filter(pl.col('excluded_sites') == 0)['well_id'])
    selected = set(expected_ids)
    for model, width in dimensions.items():
        names = [f'nahualX_{index}' for index in range(width)]
        seen = []
        for start in range(0, len(receipt['parts']), 16):
            tables = []
            for part in receipt['parts'][start:start + 16]:
                source = part['outputs'][model]
                path = Path(source['path'])
                if pilot and not selected.intersection(pq.ParquetFile(path).read(columns=['well_id']).column(0).to_pylist()):
                    continue
                checked(path, source['sha256'])
                table = pq.ParquetFile(path).read(use_threads=False)
                assert table.column_names == ['well_id', *names]
                if pilot:
                    table = pl.from_arrow(table).filter(pl.col('well_id').is_in(list(selected))).to_arrow()
                tables.append(table)
            if not tables:
                continue
            table = pa.concat_tables(tables)
            ids = pl.from_arrow(table.select(['well_id']))
            seen.extend(ids['well_id'])
            metadata = attach(ids, wells.drop('excluded_sites')).rename({'n_sites': 'Metadata_N_Sites'})
            parts.append(write_part(root, model, start // 16, metadata, table.columns[1:]))
        assert seen == expected_ids
        counts[model] = len(seen)
        print(f'well {model}: {len(seen)} wells', flush=True)
    return dict(parts=parts, rows=dict(counts), excluded=wells.filter(pl.col('excluded_sites') > 0)['well_id'].to_list(), attempted=wells.height)


def main(args):
    if not __debug__:
        raise RuntimeError('Source validation requires assertions enabled')
    plan = load_json(checked(args.bundle / 'AGGREGATION_PLAN_V2.json', PLAN_HASH))
    receipt = load_json(checked(args.bundle / 'aggregation-full-v2/COMPLETE.json', WELLS_HASH))
    for path, checksum in plan['bindings'].items():
        checked(path, checksum)
    frozen = load_module(checked(args.bundle / 'aggregate_union_v2.py', plan['consumer_sha256']), 'frozen_union')
    recipes = load_json(frozen.PRODUCTION / '_contracts/nonlite_tiff.json')['recipes']
    dimensions = {model: recipe['feature_dim'] for model, recipe in recipes.items()}
    wells = pl.read_parquet(frozen.UNION / 'wells.parquet').select('well_id', 'n_sites', 'excluded_sites')
    if args.pilot:
        selection = load_json(frozen.RAW_HELPER / 'aggregation-site-union-pilot-v3/COMPLETE.json')['selected_wells']
        wells = wells.filter(pl.col('well_id').is_in(selection))
    wells = annotations(wells, args.annotations)
    args.output.mkdir(parents=True, exist_ok=False)
    result = (sites_export(args.output, frozen, plan, wells, dimensions, args.pilot) if args.level == 'site'
              else wells_export(args.output, receipt, wells, dimensions, args.pilot))
    result.update(level=args.level, pilot=args.pilot, statistic='coordinatewise median of all eligible tiles at this level',
                  plan_sha256=PLAN_HASH, well_source_sha256=WELLS_HASH, annotation_hashes=ANNOTATION_HASHES,
                  unannotated_manifest_wells=wells[JCP].null_count(), private_candidate=True, writer_sha256=sha(__file__))
    frozen.save(args.output / 'COMPLETE.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('bundle', 'annotations', 'output'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--level', choices=('site', 'well'), required=True)
    parser.add_argument('--pilot', action='store_true')
    main(parser.parse_args())
