"""Finalize completed Table S6 shards as grouped, wide, lossless Parquets."""
import argparse
from contextlib import closing
import fcntl
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from reproducibility.table_s6.aggregate import digest, validated_sites
from reproducibility.table_s6.embedding_parquet import MODELS, wide_schema


FORMAT = 'grouped-wide-x-tile-parquet-v3'
GROUP_SIZE = 256
COORDINATES = pa.schema([(name, pa.string()) for name in ('Metadata_Site_Key', 'Metadata_Source', 'Metadata_Batch',
                                                          'Metadata_Plate', 'Metadata_Well')] + [('Metadata_Site', pa.int64())])
JCP, INCHI = 'Metadata_JCP2022', 'Metadata_InChIKey'
SITE_SCHEMA = pa.schema([*COORDINATES, (JCP, pa.string()), (INCHI, pa.string())])
METADATA = Path(__file__).resolve().parents[2] / 'metadata'
WELLS = METADATA / 'jump_lite_v1_perturbation_metadata.parquet'
COMPOUNDS = METADATA / 'jump_lite_v1_compound_inchikey.tsv'


def site_metadata(manifest):
    fields = pq.ParquetFile(manifest).read(columns=COORDINATES.names).cast(COORDINATES)
    rebuilt = pc.binary_join_element_wise(*(pc.cast(col, pa.string()) for col in fields.columns[1:]), '__')
    if any(col.null_count for col in fields.columns) or not pc.all(pc.equal(rebuilt, fields.column(0))).as_py():
        raise ValueError('Missing or inconsistent site metadata')
    physical = COORDINATES.names[1:-1]
    kind = 'Metadata_Perturbation_Type'
    wells = pl.read_parquet(WELLS, columns=[*physical, JCP, kind])
    compounds = pl.read_csv(COMPOUNDS, separator='\t')
    if compounds[INCHI].null_count() or compounds[INCHI].n_unique() != compounds.height:
        raise ValueError('Compound InChIKeys must be unique and non-null')
    annotations = wells.join(compounds, on=JCP, how='left', validate='m:1')
    if annotations.filter((pl.col(kind) == 'compound') != pl.col(INCHI).is_not_null()).height:
        raise ValueError('Compound lookup does not match well annotations')
    annotated = pl.from_arrow(fields).join(annotations.drop(kind), on=physical, how='left',
                                            validate='m:1', maintain_order='left')
    return annotated.to_arrow().cast(SITE_SCHEMA)


def serialized(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def write_model(path, model, entries, metadata):
    sizes = [len(values) for _, values in entries]
    matrices = [values for _, values in entries]
    width = MODELS[model][1]
    if any(values.dtype != np.float32 or values.shape != (size, width) or not size
           for values, size in zip(matrices, sizes)):
        raise ValueError(f'Invalid matrix: {model}')
    indices = pc.index_in(pa.array([key for key, _ in entries]), value_set=metadata.column(0))
    site_fields = metadata.take(indices).take(pa.array(np.repeat(np.arange(len(entries)), sizes)))
    tiles = np.concatenate([np.arange(size, dtype=np.int64) for size in sizes])
    schema = pa.schema([*SITE_SCHEMA, *wide_schema(model)])
    features = wide_schema(model).names[4:]
    values = np.concatenate(matrices).T.copy()
    table = pa.Table.from_arrays([*site_fields.columns, pa.array(tiles), pa.array(np.zeros(len(tiles), dtype=np.int64)),
                                  pa.repeat(MODELS[model][0], len(tiles)), pa.array(np.zeros(len(tiles), dtype=np.uint8)),
                                  *(pa.array(column) for column in values)], schema=schema)
    pq.write_table(table, path, compression='zstd', use_dictionary=[*SITE_SCHEMA.names, 'object'],
                   use_byte_stream_split=features, write_statistics=SITE_SCHEMA.names, store_schema=False)
    restored = pq.ParquetFile(path).read(use_threads=False)
    coords = [*SITE_SCHEMA.names, 'tile', 'label', 'object', 'tp']
    if (restored.schema != schema or not restored.select(coords).equals(table.select(coords))
            or any(column.null_count or column.to_numpy().tobytes() != values[index].tobytes()
                   for index, column in enumerate(restored.select(features).columns))):
        raise ValueError(f'Grouped Parquet readback mismatch: {model}')
    return dict(sites=len(entries), rows=len(tiles), bytes=path.stat().st_size, sha256=digest(path))


def finish_part(directory, rows, metadata):
    if metadata.column(0).to_pylist() != [row[0] for row in rows]:
        raise ValueError('Manifest metadata does not match grouped sites')
    inputs = [(key, evidence['sha256'], excluded) for key, _, excluded, evidence in rows]
    source_hash = hashlib.sha256(serialized(inputs)).hexdigest()
    models = sorted({model for _, arrays, _, _ in rows for model in arrays})
    excluded = {key: reasons for key, _, reasons, _ in rows if reasons}
    summary = dict(first_site=rows[0][0], last_site=rows[-1][0], sites=len(rows),
                   source_sha256=source_hash, excluded=excluded)
    if directory.exists():
        prior = json.loads((directory / 'part.json').read_bytes())
        files = prior.pop('files')
        if (prior != summary or set(files) != set(models)
                or {path.name for path in directory.iterdir()} != {'part.json', *(name + '.parquet' for name in models)}):
            raise ValueError(f'Grouped part or source changed: {directory}')
        for model in models:
            path = directory / (model + '.parquet')
            if files[model] != dict(sites=sum(model in arrays for _, arrays, _, _ in rows),
                                    rows=sum(len(arrays[model]) for _, arrays, _, _ in rows if model in arrays),
                                    bytes=path.stat().st_size, sha256=digest(path)):
                raise ValueError(f'Grouped file mismatch: {path}')
    else:
        with TemporaryDirectory(dir=directory.parent, prefix='.writing-') as temporary:
            pending = Path(temporary) / 'part'
            pending.mkdir()
            files = {model: write_model(pending / (model + '.parquet'), model,
                                        [(key, arrays[model]) for key, arrays, _, _ in rows if model in arrays], metadata)
                     for model in models}
            (pending / 'part.json').write_bytes(serialized(dict(**summary, files=files)))
            pending.rename(directory)
    return dict(part=directory.name, receipt_sha256=digest(directory / 'part.json'), **summary, files=files)


def export(manifest, roots, output, overlay=None, limit=None, min_free_gib=0, group_size=GROUP_SIZE):
    roots = [Path(root).resolve() for root in roots]
    output = Path(output).resolve()
    if (not roots or group_size < 1 or (limit is not None and limit < 1) or min_free_gib < 0
            or any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots)):
        raise ValueError('Invalid grouping options or overlapping directories')
    contract = dict(format=FORMAT, group_size=group_size, limit=limit, manifest_sha256=digest(manifest),
                    annotations_sha256={path.name: digest(path) for path in (WELLS, COMPOUNDS)},
                    writer_sha256=digest(__file__), schema_code_sha256=digest(Path(__file__).with_name('embedding_parquet.py')),
                    inputs={str(root): digest(root / 'contract.json') for root in roots},
                    overlay_sha256=digest(overlay) if overlay else None)
    codec = json.loads((roots[0] / 'contract.json').read_bytes())['codec']
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output.mkdir(exist_ok=True)
        binding = output / 'contract.json'
        if binding.exists():
            if binding.read_bytes() != serialized(contract):
                raise ValueError('Grouped export contract changed')
        elif any(output.iterdir()):
            raise ValueError('Not an empty grouped export directory')
        else:
            binding.write_bytes(serialized(contract))
        metadata = site_metadata(manifest)
        parts = []
        with closing(validated_sites(manifest, roots, overlay, include_evidence=True)) as source:
            rows = source if limit is None else islice(source, limit)
            while batch := list(islice(rows, group_size)):
                if shutil.disk_usage(output).free < min_free_gib * 2**30:
                    raise RuntimeError('Free-space reserve reached')
                parts.append(finish_part(output / f'part-{len(parts):05d}', batch,
                                         metadata.slice(len(parts) * group_size, len(batch))))
                if len(parts) == 1 or len(parts) % 100 == 0:
                    print(f'{codec}: {len(parts)} groups verified', flush=True)
        if {path.name for path in output.glob('part-*')} != {part['part'] for part in parts}:
            raise ValueError('Unexpected grouped export parts')
        result = dict(format=FORMAT, codec=codec, stage='complete' if limit is None else 'sample',
                      sites=sum(part['sites'] for part in parts), manifest_sha256=contract['manifest_sha256'],
                      annotations_sha256=contract['annotations_sha256'], parts=parts)
        destination = output / 'manifest.json'
        encoded = serialized(result)
        if destination.exists() and destination.read_bytes() != encoded:
            raise ValueError('Previously finalized manifest differs')
        temporary = output / 'manifest.tmp'
        temporary.write_bytes(encoded)
        temporary.replace(destination)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--shards', required=True, type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--exclusion-overlay', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--group-size', type=int, default=GROUP_SIZE)
    parser.add_argument('--min-free-gib', type=int, default=0)
    args = parser.parse_args()
    result = export(args.manifest, args.shards, args.output, args.exclusion_overlay, args.limit,
                    args.min_free_gib, args.group_size)
    print(f"{result['stage']}: {result['sites']} sites, {len(result['parts'])} groups", flush=True)


if __name__ == '__main__':
    main()
