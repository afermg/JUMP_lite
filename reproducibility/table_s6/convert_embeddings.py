"""Convert completed Table S6 NPZ shards to a separate, ledger-backed Parquet shard."""
import argparse
from contextlib import closing
import fcntl
from itertools import islice
import json
from pathlib import Path
import shutil
import sqlite3

from reproducibility.table_s6.aggregate import digest, validated_sites
from reproducibility.table_s6.embedding_parquet import FORMAT, read_site, sha, site_path, write_site


def convert(manifest, roots, output, overlay=None, limit=None, min_free_gib=0):
    roots = [Path(root).resolve() for root in roots]
    output = Path(output).resolve()
    if not roots or any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError('Use a separate conversion directory')
    if limit is not None and limit <= 0:
        raise ValueError('Limit must be positive')
    if min_free_gib < 0:
        raise ValueError('Free-space reserve must be nonnegative')
    contract = json.loads((roots[0] / 'contract.json').read_text())
    if contract.get('output_format') is not None:
        raise ValueError('Expected an archived NPZ input')
    contract.update(shards=1, shard_index=0, limit=limit or 0, output_format=FORMAT,
                    conversion={'inputs': {str(root): digest(root / 'contract.json') for root in roots},
                                'overlay_sha256': digest(overlay) if overlay else None,
                                'writer_sha256': digest(Path(__file__).with_name('embedding_parquet.py'))})
    encoded = json.dumps(contract, sort_keys=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / (output.name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(exist_ok=True)
        binding = output / 'contract.json'
        if binding.exists():
            if binding.read_text() != encoded:
                raise ValueError('Conversion contract changed')
        elif any(output.iterdir()):
            raise ValueError('Output already contains unbound files')
        else:
            with binding.open('x') as handle:
                handle.write(encoded)
        with closing(sqlite3.connect(output / 'ledger.sqlite')) as ledger:
            ledger.execute('CREATE TABLE IF NOT EXISTS sites (site TEXT PRIMARY KEY, output TEXT, sha256 TEXT, receipt TEXT)')
            count = files = 0
            with closing(validated_sites(manifest, roots, overlay, include_evidence=True)) as rows:
                for key, arrays, excluded, evidence in (rows if limit is None else islice(rows, limit)):
                    if count % 128 == 0 and shutil.disk_usage(output).free < min_free_gib * 2**30:
                        raise RuntimeError('Free-space reserve reached; conversion paused')
                    receipt = json.dumps({'source': evidence['source'], 'converted_from': evidence['sha256'],
                                          'models': {name: list(value.shape) for name, value in arrays.items()},
                                          'excluded': excluded}, sort_keys=True)
                    prior = ledger.execute('SELECT output, sha256, receipt FROM sites WHERE site=?', (key,)).fetchone()
                    relative = site_path(key)
                    if prior or (output / relative).exists():
                        checksum = prior[1] if prior else sha((output / relative).read_bytes())
                        if prior and (prior[0] != str(relative) or prior[2] != receipt):
                            raise ValueError(f'Conversion receipt changed: {key}')
                        restored = read_site(output, key, relative, checksum, FORMAT)
                        if (restored.keys() != arrays.keys() or json.loads((output / relative).read_bytes())['excluded'] != excluded
                                or any(restored[name].shape != values.shape or restored[name].dtype != values.dtype
                                       or restored[name].tobytes() != values.tobytes() for name, values in arrays.items())):
                            raise ValueError(f'Existing conversion differs: {key}')
                    else:
                        relative, checksum = write_site(output, key, arrays, excluded)
                    if not prior:
                        ledger.execute('INSERT INTO sites VALUES (?,?,?,?)', (key, str(relative), checksum, receipt))
                    count += 1
                    files += len(arrays)
                    if count % 128 == 0:
                        ledger.commit()
                    if count % 10000 == 0:
                        print(f'{count} sites, {files} Parquets verified', flush=True)
            ledger.commit()
            if ledger.execute('SELECT COUNT(*) FROM sites').fetchone()[0] != count:
                raise ValueError('Unexpected sites in conversion ledger')
        status = dict(stage='complete' if limit is None else 'sample', processed=count, total=count,
                      parquet_files=files, scientific_validation_complete=False)
        temporary = output / 'status.tmp'
        temporary.write_text(json.dumps(status))
        temporary.replace(output / 'status.json')
        return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--shards', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclusion-overlay', type=Path)
    parser.add_argument('--limit', type=int, help='sample only; use a separate output directory')
    parser.add_argument('--min-free-gib', type=int, default=0, help='stop before exhausting the destination filesystem')
    args = parser.parse_args()
    from reproducibility.table_s6.grouped_embeddings import export
    result = export(args.manifest, args.shards, args.output, args.exclusion_overlay, args.limit, args.min_free_gib)
    print(f"{result['stage']}: {result['sites']} sites, {len(result['parts'])} groups")
