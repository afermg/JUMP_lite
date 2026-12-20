"""Lossless wide Table S6 tile embeddings, with historical format readers."""
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


LONG_FORMAT = 'aliby-tile-parquet-v1'
FORMAT = 'wide-x-tile-parquet-v2'
MODELS = {'dinov2': ('dinov2', 384), 'dinov2_random': ('random', 384),
          'openphenom': ('openphenom', 384), 'subcell': ('clip01', 1536),
          'dinov2_dual': ('dinov2_dual', 768), 'dinov2_dna_er_rna': ('dinov2_dna_er_rna', 384)}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def site_path(key):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', key) or key in ('.', '..'):
        raise ValueError('Invalid site key')
    return Path('sites') / sha(key.encode())[:2] / key / 'index.json'


@lru_cache(maxsize=32)
def template(model, tiles):
    obj, width = MODELS[model]
    rows = tiles * width
    return pa.table({'tile': np.repeat(np.arange(tiles, dtype='int64'), width),
                     'label': np.zeros(rows, dtype='int64'), 'branch': ['nahual'] * rows,
                     'metric': [f'X_{index}' for index in range(width)] * tiles,
                     'value': np.zeros(rows, dtype='float32'), 'object': [obj] * rows,
                     'tp': np.zeros(rows, dtype='uint8')})


@lru_cache(maxsize=8)
def wide_schema(model):
    return pa.schema([('tile', pa.int64()), ('label', pa.int64()), ('object', pa.string()), ('tp', pa.uint8()),
                      *((f'X_{index}', pa.float32()) for index in range(MODELS[model][1]))])


@lru_cache(maxsize=32)
def coordinates(model, tiles):
    return pa.table({'tile': np.arange(tiles, dtype='int64'), 'label': np.zeros(tiles, dtype='int64'),
                     'object': [MODELS[model][0]] * tiles, 'tp': np.zeros(tiles, dtype='uint8')})


def wide_table(values, model):
    columns = np.ascontiguousarray(values.T)
    return pa.Table.from_arrays([*coordinates(model, len(values)).columns, *(pa.array(column) for column in columns)],
                                schema=wide_schema(model))


def decode(data, model, storage=FORMAT):
    table = pq.ParquetFile(pa.BufferReader(data)).read(use_threads=False)
    if storage == FORMAT:
        if (not table.num_rows or not table.schema.equals(wide_schema(model))
                or not table.select(['tile', 'label', 'object', 'tp']).equals(coordinates(model, table.num_rows))):
            raise ValueError(f'Invalid wide tile schema or coordinates: {model}')
        values = np.column_stack([column.to_numpy() for column in table.columns[4:]])
        if not np.isfinite(values).all():
            raise ValueError(f'Null or nonfinite embedding: {model}')
        return values
    if storage != LONG_FORMAT:
        raise ValueError(f'Unknown tile format: {storage}')
    tiles, remainder = divmod(table.num_rows, MODELS[model][1])
    if not tiles or remainder:
        raise ValueError(f'Invalid tile count: {model}')
    expected = template(model, tiles)
    if (not table.schema.equals(expected.schema) or table['value'].null_count
            or not table.drop(['value']).equals(expected.drop(['value']))):
        raise ValueError(f'Invalid tile Parquet schema or coordinates: {model}')
    values = table['value'].to_numpy().reshape(tiles, -1)
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite values: {model}')
    return values


def read_site(root, key, relative, checksum, storage=None):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Output path escapes shard')
    data = path.read_bytes()
    if sha(data) != checksum:
        raise ValueError(f'Output checksum mismatch: {key}')
    if storage is None and path.suffix == '.npz':
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    if storage not in (FORMAT, LONG_FORMAT) or path != root / site_path(key):
        raise ValueError(f'Unexpected output format or path: {key}')
    index = json.loads(data)
    if index['format'] != storage or index['site'] != key or not set(index['files']) <= MODELS.keys():
        raise ValueError(f'Invalid site index: {key}')
    if {entry.name for entry in path.parent.iterdir()} != {'index.json', *(f'{model}.parquet' for model in index['files'])}:
        raise ValueError(f'Unexpected or missing site files: {key}')
    result = {}
    for model, digest in index['files'].items():
        payload = (path.parent / f'{model}.parquet').read_bytes()
        if sha(payload) != digest:
            raise ValueError(f'Parquet checksum mismatch: {key}/{model}')
        result[model] = decode(payload, model, storage)
    return result


def write_site(root, key, features, excluded):
    relative = site_path(key)
    destination = Path(root) / relative.parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    files = {}
    with TemporaryDirectory(dir=destination.parent, prefix='.writing-') as tmp:
        pending = Path(tmp) / 'site'
        pending.mkdir()
        for model, values in features.items():
            if (model not in MODELS or model in excluded or values.dtype != np.float32 or values.ndim != 2
                    or not len(values) or values.shape[1] != MODELS[model][1] or not np.isfinite(values).all()):
                raise ValueError(f'Invalid tile matrix: {key}/{model}')
            table = wide_table(values, model)
            path = pending / f'{model}.parquet'
            with path.open('xb') as handle:
                pq.write_table(table, handle, compression='zstd', use_dictionary=['object'],
                               write_statistics=False, store_schema=False)
                handle.flush()
                os.fsync(handle.fileno())
            data = path.read_bytes()
            if decode(data, model).tobytes() != values.tobytes():
                raise ValueError(f'Lossy conversion: {key}/{model}')
            files[model] = sha(data)
        index = json.dumps(dict(format=FORMAT, site=key, files=files, excluded=excluded), sort_keys=True).encode()
        with (pending / relative.name).open('xb') as handle:
            handle.write(index)
            handle.flush()
            os.fsync(handle.fileno())
        sync_directory(pending)
        pending.rename(destination)
        sync_directory(destination.parent)
    return relative, sha(index)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
