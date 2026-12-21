"""Version-isolated Table S6 extraction, with per-site resumable byte receipts.

This is a new scientific protocol, never a patch to the historical producer.
Original images, profiles, services and publications are read-only inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import time

import numpy as np
import polars as pl

from prep.model_inputs import STORED_CHANNELS, model_group_inputs
from reproducibility.table_s6.dual_dino import FROZEN, MODEL_REPO, RUNTIME, FrozenDino
from reproducibility.table_s6.embedding_parquet import FORMAT, read_site, write_site
from src.zarr_completeness import expected_chunk_keys

MODELS = ('dinov2', 'dinov2_random', 'openphenom', 'subcell')


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


class UndefinedInput(ValueError):
    """A constant channel has no defined published standardization."""


def prepare_tiles(image: np.ndarray, group: str, indices=None) -> np.ndarray:
    settings = model_group_inputs()[group]
    if image.ndim != 3 or image.shape[0] != 5 or image.dtype.kind not in 'uif':
        raise ValueError('Expected real five-channel CYX image')
    if not np.isfinite(image).all():
        raise ValueError('Nonfinite source pixels')
    indices = settings['selected_channels'] if indices is None else indices
    values = image[indices].astype(np.float64)
    if settings['clip_outliers']:
        low = np.percentile(values, .5, axis=(-2, -1), keepdims=True)
        high = np.percentile(values, 99.5, axis=(-2, -1), keepdims=True)
        if (high <= low).any():
            raise UndefinedInput('Undefined 0.5/99.5 percentile range')
        values = np.clip((values - low) / (high - low), 0, 1)
    if settings['convert_8bit']:
        values = (values * 255).astype(np.uint8)
    if settings['standard_scale']:
        std = values.std(axis=(-2, -1), keepdims=True)
        if (std <= 0).any():
            raise UndefinedInput('Undefined z-score for constant channel')
        values = (values - values.mean(axis=(-2, -1), keepdims=True)) / std
    size = settings['tile_size']
    if min(values.shape[-2:]) < size:
        raise ValueError('No complete model tile')
    tiles = np.stack([values[:, y:y + size, x:x + size]
                      for y in range(0, values.shape[1] - size + 1, size)
                      for x in range(0, values.shape[2] - size + 1, size)])
    return np.ascontiguousarray(tiles, dtype=np.float32)


def infer_site(image, predictors, batch_size=8, include_dual=True):
    result, rejected = {}, {}
    for name, predictor in predictors.items():
        group = 'dinov2' if name == 'dinov2_random' else name
        try:
            tiles = prepare_tiles(image, group)
        except UndefinedInput as exc:
            rejected[name] = str(exc)
            if name == 'dinov2' and include_dual:
                rejected.update(dict.fromkeys(('dinov2_dual', 'dinov2_dna_er_rna'), str(exc)))
            continue
        output = np.concatenate([predictor(tiles[i:i + batch_size])
                                 for i in range(0, len(tiles), batch_size)])
        dim = 1536 if name == 'subcell' else 384
        if output.shape != (len(tiles), dim) or not np.isfinite(output).all():
            raise ValueError(f'{name}: nonfinite or invalid shape {output.shape}')
        result[name] = output.astype(np.float32)
        if name == 'dinov2' and include_dual:
            try:
                other = prepare_tiles(image, 'dinov2', [1, 2, 4])
            except UndefinedInput as exc:
                rejected['dinov2_dual'] = str(exc)
                rejected['dinov2_dna_er_rna'] = str(exc)
                continue
            output2 = np.concatenate([predictor(other[i:i + batch_size])
                                      for i in range(0, len(other), batch_size)])
            if output2.shape != output.shape or not np.isfinite(output2).all():
                raise ValueError('Dual DINO shape/finiteness mismatch')
            result['dinov2_dna_er_rna'] = output2.astype(np.float32)
            result['dinov2_dual'] = np.concatenate([result[name], output2], axis=1).astype(np.float32)
    return result, rejected


def source_inventory():
    root = Path(__file__).resolve().parents[2]
    return {str(path.relative_to(root)): file_sha(path) for path in [
        root / 'prep/model_inputs.py', root / 'src/zarr_completeness.py', Path(__file__).resolve(),
        root / 'reproducibility/table_s6/dual_dino.py', root / 'reproducibility/table_s6/embedding_parquet.py']}


class Predictors:
    """Frozen local weights; no serving endpoint, download, or training."""
    def __init__(self, allocation, random_path, expected_random_sha, names=MODELS):
        if Path(sys.prefix).resolve() != RUNTIME.resolve():
            raise RuntimeError('Use the frozen model-env-v2 interpreter')
        import torch
        torch.set_num_threads(2)
        # Explicitly shared pilot allocation: cap this process, never evict peers.
        torch.cuda.set_per_process_memory_fraction(0.08, device=0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.models, self.provenance = {}, {}
        dino = FrozenDino(device='cuda:0', allocation_reference=allocation)
        self.models['dinov2'] = dino
        self.provenance['dinov2'] = dino.provenance
        if 'dinov2_random' in names:
            data = Path(random_path).read_bytes()
            if sha(data) != expected_random_sha:
                raise ValueError('Frozen random checkpoint changed')
            model = torch.hub.load(str(MODEL_REPO / 'dinov2'), 'dinov2_vits14', source='local', pretrained=False)
            model.load_state_dict(torch.load(io.BytesIO(data), map_location='cpu', weights_only=True), strict=True)
            self.models['dinov2_random'] = self.wrap(model)
            self.provenance['dinov2_random'] = {'checkpoint': str(random_path), 'sha256': sha(data),
                'historical_random_weights_identical': False, 'shared_across_all_codecs': True}
        if 'subcell' in names:
            import yaml
            repository = MODEL_REPO / 'SubCellPortable'
            sys.path.insert(0, str(repository))
            from vit_model import ViTPoolClassifier
            config_path = repository / 'models/rybg/mae_contrast_supcon_model/model_config.yaml'
            checkpoint = config_path.parent / 'encoder.pth'
            if file_sha(checkpoint) != '493ff6d17e108e89b805f79a17cf09c2f237458637ed847e3ae7d187295f387d':
                raise ValueError('SubCell checkpoint differs from frozen reference')
            config = yaml.safe_load(config_path.read_text())['model_config']
            model = ViTPoolClassifier(config)
            model.load_model_dict(checkpoint, [])
            self.models['subcell'] = self.wrap(model, kind='subcell')
            self.provenance['subcell'] = {'checkpoint': str(checkpoint), 'sha256': file_sha(checkpoint),
                'config_sha256': file_sha(config_path),
                'source_sha256': {str(p.relative_to(repository)): file_sha(p) for p in sorted(repository.rglob('*.py')) if '.venv' not in p.parts}}
        if 'openphenom' in names:
            snapshot = Path(os.environ.get('JUMP_S6_OPENPHENOM_SNAPSHOT', Path.home() / '.cache/huggingface/hub/models--recursionpharma--OpenPhenom/snapshots/0f92333685f6e9f031b804c70fe246f9b05ae90d')).expanduser()
            package = FROZEN / 'runtime/openphenom_source_v1'
            for source in snapshot.glob('*.py'):
                if source.read_bytes() != (package / source.name).read_bytes():
                    raise ValueError('Frozen OpenPhenom source differs')
            sys.path.insert(0, str(package.parent))
            from openphenom_source_v1.huggingface_mae import MAEModel
            weight_file = snapshot / 'model.safetensors'
            if file_sha(weight_file) != 'f6e5f1c97101331b1574c9e4b99623260191c55eea5d98e40460849c0e4c4d47':
                raise ValueError('OpenPhenom checkpoint differs from frozen reference')
            model = MAEModel.from_pretrained(snapshot, local_files_only=True)
            self.models['openphenom'] = self.wrap(model, kind='openphenom')
            self.provenance['openphenom'] = {'snapshot': str(snapshot),
                'files': {p.name: file_sha(p) for p in sorted(snapshot.iterdir()) if p.is_file()}}
        self.models = {name: self.models[name] for name in names}

    @staticmethod
    def wrap(model, kind='dinov2'):
        import torch
        model.requires_grad_(False).eval().to(device='cuda:0', dtype=torch.float32)

        def predict(batch):
            with torch.inference_mode(), torch.autocast('cuda', enabled=False):
                value = torch.from_numpy(batch).to('cuda:0')
                if kind == 'openphenom':
                    value = torch.cat([value, torch.zeros_like(value[:, :1])], dim=1)
                    out = model.predict(value)
                elif kind == 'subcell':
                    out = model(value).pool_op
                else:
                    out = model(value)
                return out.detach().float().cpu().numpy()
        return predict


def file_identity(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f'Empty or non-file source object: {path}')
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns


@contextmanager
def verified_source(store, key, overlay):
    site = overlay / key if overlay is not None and (overlay / key).is_dir() else store / key
    metadata_files = [site / name for name in ('.zarray', 'zarr.json') if (site / name).is_file()]
    if len(metadata_files) != 1:
        raise ValueError(f'Expected exactly one array metadata file: {site}')
    metadata_file, = metadata_files
    before = {metadata_file: file_identity(metadata_file)}
    data = metadata_file.read_bytes()
    metadata = json.loads(data)
    chunks = list(expected_chunk_keys(metadata['zarr_format'], metadata))
    if not chunks:
        raise ValueError(f'No source chunks: {site}')
    for chunk in chunks:
        before[site / chunk] = file_identity(site / chunk)
    evidence = {'path': str(site), 'metadata_sha256': sha(data),
                'chunks_sha256': {chunk: file_sha(site / chunk) for chunk in chunks}}
    yield site, evidence
    if any(file_identity(path) != identity for path, identity in before.items()):
        raise ValueError(f'Source changed while reading: {key}')


def load_image(store: Path, key: str, overlay: Path | None = None):
    import zarr
    from imagecodecs.numcodecs import Jpegxl
    import numcodecs
    numcodecs.register_codec(Jpegxl)
    with verified_source(store, key, overlay) as (site, evidence):
        image = np.asarray(zarr.open_array(site, mode='r')[:])
    return image, {**evidence,
                   'decoded_sha256': sha(np.ascontiguousarray(image).tobytes()), 'shape': list(image.shape), 'dtype': str(image.dtype)}


def open_ledger(root, contract):
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'contract.json'
    encoded = canonical(contract)
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError('Refusing changed extraction contract')
    else:
        if any(root.iterdir()):
            raise ValueError('Nonempty output without a contract')
        with path.open('x') as handle:
            handle.write(encoded)
    db = sqlite3.connect(root / 'ledger.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS sites (site TEXT PRIMARY KEY, output TEXT NOT NULL, sha256 TEXT NOT NULL, receipt TEXT NOT NULL)')
    db.commit()
    return db


def extract_shard(args):
    import fcntl
    names = tuple(args.models.split(','))
    if not names or not set(names) <= set(MODELS):
        raise ValueError('Unknown model')
    # One process per shard, never two writers to the same ledger.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / (args.output.name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = pl.read_parquet(args.manifest)
        keys = manifest['Metadata_Site_Key'].to_list()
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate site manifest')
        keys = keys[args.shard_index::args.shards]
        if args.limit:
            keys = keys[:args.limit]
        models = Predictors(args.allocation, args.random_checkpoint, args.random_sha256, names)
        contract = {'protocol': 'JL-table-S6-candidate-20261112', 'output_format': FORMAT, 'models': models.provenance,
            'settings': model_group_inputs(), 'stored_channels': list(STORED_CHANNELS),
            'codec': args.codec, 'manifest_sha256': file_sha(args.manifest), 'source': source_inventory(),
            'batch_size': args.batch_size, 'dual': args.dual, 'store': str(args.store),
            'overlay': str(args.overlay) if args.overlay else None,
            'shard_index': args.shard_index, 'shards': args.shards,
            'limit': args.limit, 'constant_channel_policy': 'explicit per-model exclusion; never emit NaN/zero embeddings'}
        db = open_ledger(args.output, contract)
        started = time.time()
        produced, excluded = Counter(), Counter()

        def save_status(processed, last_site, last_exclusions):
            status = {'stage': 'complete' if processed == len(keys) else 'running',
                'processed': processed, 'total': len(keys), 'elapsed_seconds': time.time() - started,
                'model_sites': dict(produced), 'excluded_model_sites': dict(excluded),
                'last_site': last_site, 'last_exclusions': last_exclusions,
                'updated_unix': time.time(), 'scientific_validation_complete': False}
            tmp = args.output / 'status.tmp'
            tmp.write_text(canonical(status))
            os.replace(tmp, args.output / 'status.json')
            print(canonical(status), flush=True)

        for index, key in enumerate(keys):
            if '/' in key or '\\' in key or key in ('.', '..'):
                raise ValueError('Unsafe site key')
            previous = db.execute('SELECT output, sha256, receipt FROM sites WHERE site=?', (key,)).fetchone()
            if previous:
                read_site(args.output, key, previous[0], previous[1], FORMAT)
                prior_receipt = json.loads(previous[2])
                produced.update(prior_receipt['models'].keys())
                excluded.update(prior_receipt['excluded'].keys())
                source = prior_receipt['source']
                with verified_source(args.store, key, args.overlay) as (_, evidence):
                    if any(source.get(field) != value for field, value in evidence.items()):
                        raise ValueError(f'Source changed: {key}')
                continue
            image, source = load_image(args.store, key, args.overlay)
            features, rejected = infer_site(image, models.models, args.batch_size, args.dual)
            output, checksum = write_site(args.output, key, features, rejected)
            receipt = {'source': source, 'models': {name: list(value.shape) for name, value in features.items()}, 'excluded': rejected}
            db.execute('INSERT INTO sites VALUES (?,?,?,?)', (key, str(output), checksum, canonical(receipt)))
            db.commit()
            produced.update(features.keys())
            excluded.update(rejected.keys())
            if index % 16 == 0:
                save_status(index + 1, key, rejected)
        save_status(len(keys), keys[-1] if keys else None, {})
        db.close()


def run(args):
    from reproducibility.table_s6.grouped_embeddings import export

    roots = getattr(args, 'grouped_shards', None)
    if roots is None:
        roots = ([args.output] if args.shards == 1 else
                 [args.output.parent / f'shard-{index}' for index in range(args.shards)])
    if len(roots) != args.shards or roots[args.shard_index].resolve() != args.output.resolve():
        raise ValueError('Supply --grouped-shards in shard-index order for nonstandard paths')
    extract_shard(args)
    if args.limit:
        return
    if not all((root / 'status.json').is_file() and
               json.loads((root / 'status.json').read_bytes())['stage'] == 'complete' for root in roots):
        return
    output = getattr(args, 'grouped_output', None) or (
        args.output.with_name(args.output.name + '-grouped') if args.shards == 1 else args.output.parent / 'grouped')
    export(args.manifest, roots, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--overlay', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--grouped-output', type=Path, help='Final grouped directory, shared across shards')
    p.add_argument('--grouped-shards', nargs='+', type=Path, help='All checkpoint paths in shard-index order (default: shard-N siblings)')
    p.add_argument('--codec', required=True)
    p.add_argument('--allocation', required=True)
    p.add_argument('--random-checkpoint', type=Path, required=True)
    p.add_argument('--random-sha256', required=True)
    p.add_argument('--models', default=','.join(MODELS))
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--dual', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1 or args.limit < 0 or args.shards < 1 or not 0 <= args.shard_index < args.shards:
        p.error('Invalid batch/limit/shard')
    run(args)


if __name__ == '__main__':
    main()
