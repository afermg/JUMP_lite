"""Repackage validated Target-2 cp_measure reruns at the original v1.0 keys."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from build_target2_artifacts import parse_profile_filename, _profile_record


CODECS = {'hq': 'hq', 'mq': 'mq', 'lq': 'lq', 'e3': 'effort_3', 'd10': 'd10', 'd2e8': 'd2_e8'}
EXPECTED = {'hq': 1536, 'mq': 1536, 'lq': 1532, 'e3': 1536, 'd10': 1535, 'd2e8': 1536}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def data(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def counts_for_well(entries):
    objects = {'cell': set(), 'nuclei': set()}
    for site, path, receipt in entries:
        payload = path.read_bytes()
        assert receipt['site'] == site and receipt['status'] == 'complete'
        assert hashlib.sha256(payload).hexdigest() == receipt['output_sha256']
        table = pq.ParquetFile(pa.BufferReader(payload)).read(columns=['Metadata_Site_Key', 'metadata_object', 'metadata_label'], use_threads=False)
        assert table.num_rows == receipt['rows'] and all(not col.null_count for col in table.columns)
        if len(table):
            assert table.column(0).unique().to_pylist() == [site]
        for obj, label in zip(table.column(1).to_pylist(), table.column(2).to_pylist(), strict=True):
            objects[obj].add(label)
    return tuple(len(values) for values in objects.values())


def build_one(args, code, old, sites):
    input_root = args.records / f'cp_minmax_{code}-v3'
    aggregate = input_root.with_name(input_root.name + '-aggregate-v5')
    review = args.audit / f'cp-{code}-v3-review-v1'
    validation = args.audit / f'cp-{code}-v3-aggregation-validation-v4/VALIDATED.json'
    result, check = data(aggregate / 'COMPLETE.json'), data(validation)
    input_hash = sha(aggregate / 'wells.parquet')
    assert result['review_sha256'] == sha(review / 'VALIDATED.json')
    assert check['passed'] and not check['independent_recompute_mismatched_wells']
    assert check['aggregate_sha256'] == input_hash == result['output_sha256']
    old_path = args.archive / old['source_relative_path']
    assert sha(old_path) == old['sha256']
    original, fixed = pq.read_table(old_path), pq.read_table(aggregate / 'wells.parquet')
    features = [name for name in original.column_names if not name.startswith('Metadata_')]
    assert len(features) == 2550 and set(fixed.column_names) == {'Metadata_id', 'Metadata_n_sites', *features}
    original_ids = original['Metadata_id'].to_pylist()
    ids = fixed['Metadata_id'].to_pylist()
    assert len(set(ids)) == len(ids) == check['wells'] == EXPECTED[code]
    assert len(set(original_ids)) == len(original_ids) == 1536
    assert set(original_ids) - set(ids) == set(result['exclusions']) == {site.rsplit('__', 1)[0] for site in check['excluded_sites']}
    assert set(ids).issubset(original_ids)
    ledger = {}
    for path in sorted(review.glob('shard-*-ledger.sqlite')):
        shard = path.name.removesuffix('-ledger.sqlite')
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
            for site, text in conn.execute('select site, receipt from sites'):
                assert site not in ledger
                ledger[site] = (site, input_root / shard / 'records' / (site + '.parquet'), json.loads(text))
    assert set(ledger) == {site for group in sites.values() for site in group}
    assert fixed['Metadata_n_sites'].to_pylist() == [len(sites[well]) for well in ids]
    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(counts_for_well, ([ledger[site] for site in sites[well]] for well in ids)))
    aligned = original.select([name for name in original.column_names if name.startswith('Metadata_')]).take(pc.index_in(fixed['Metadata_id'], value_set=original['Metadata_id']))
    arrays = {name: aligned[name] for name in aligned.column_names}
    for index, name in enumerate(('Metadata_n_cells', 'Metadata_n_nuclei')):
        arrays[name] = pa.array([row[index] for row in counts], type=original.schema.field(name).type)
    output = pa.Table.from_arrays([arrays[name] if name in arrays else fixed[name] for name in original.column_names], schema=original.schema)
    target = args.output / old['relative_key']
    target.parent.mkdir(parents=True)
    pq.write_table(output, target, compression='zstd')
    restored = pq.read_table(target)
    assert restored.schema.equals(original.schema, check_metadata=True)
    for name in restored.column_names:
        left, right = restored[name], output[name]
        if name in arrays:
            assert left.equals(right)
        else:
            assert left.is_null().equals(right.is_null()) and left.to_numpy().tobytes() == right.to_numpy().tobytes()
    identity = replace(parse_profile_filename(old_path.name), expected_rows=len(ids))
    row = _profile_record((target, args.output, 'corrected_cp_measure', identity))
    row.pop('_well_ids')
    assert row['relative_key'] == old['relative_key'] and row['schema_sha256'] == old['schema_sha256']
    print(f'{code}: {len(ids)} wells and 2550 features verified', flush=True)
    return row, dict(codec=row['codec'], original_sha256=old['sha256'], replacement_sha256=row['sha256'],
                     aggregate_sha256=input_hash, validation_sha256=sha(validation), review_sha256=result['review_sha256'],
                     worker_sha256=data(review / 'VALIDATED.json')['worker_sha256'], rows=len(ids),
                     mask_origins=data(review / 'VALIDATED.json')['mask_origin_counts'], excluded_sites=check['excluded_sites'], excluded_wells=sorted(result['exclusions']))


def main(args):
    if not __debug__:
        raise RuntimeError('Validation requires assertions enabled')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'manifests').mkdir()
    source = args.release / 'manifests/profiles.parquet'
    prov = data(args.release / 'manifests/provenance.json')
    assert sha(source) == prov['profile_inventory']['manifest_sha256']
    manifest = pq.read_table(source)
    rows = manifest.to_pylist()
    site_path = args.audit / 'inputs/target2-sites.parquet'
    assert sha(site_path) == 'd4160dbe782a6a28e8cbeb12b4970be1713447aa8c003b58f788977bdfd3d4a4'
    sites = defaultdict(list)
    for site in pq.read_table(site_path, columns=['Metadata_Site_Key']).column(0).to_pylist():
        sites[site.rsplit('__', 1)[0]].append(site)
    notes = []
    for code, suffix in CODECS.items():
        index, = [i for i, row in enumerate(rows) if row['family'] == 'cp_measure' and row['codec'] == 'jpegxl_lossy_' + suffix]
        rows[index], note = build_one(args, code, rows[index], sites)
        notes.append(note)
    target = args.output / 'manifests/profiles.parquet'
    pq.write_table(pa.Table.from_pylist(rows, schema=manifest.schema), target, compression='zstd')
    assert pq.read_table(target).to_pylist() == rows
    new_bytes = sum(row['size_bytes'] for row in rows)
    text = (args.release / 'README.md').read_text()
    text = text.replace('506,590,967 bytes:', f'{new_bytes:,} bytes:').replace('These compact, well-level Parquets are the canonical raw-feature inputs used by\nthe paper analyses.', 'The original compact tables were inputs to the paper analyses. Six `cp_measure`\nprofiles have since been corrected in place; the submitted paper is unchanged.')
    text += ('\n## December 20, 2026: corrected Target-2 cp_measure profiles\n\n'
             'HQ, MQ, LQ, effort 3, D10 and D2-E8 use corrected min–max preprocessing. '
             'LQ has 1,532 wells and D10 has 1,535 after whole-well exclusions. The other four have 1,536 each. '
             'D2-E8 uses 3,998 historical and 5,218 re-segmented sites. Counts in the corrected profiles '
             'follow the original distinct-label-per-compartment-per-well definition. The separate masks, '
             'object features and cell-count tables remain historical. Raw was not substituted for Zstd. '
             'See `manifests/provenance.json` for original and corrected checksums and exclusions.\n')
    (args.output / 'README.md').write_text(text)
    prov['profile_inventory'].update(bytes=new_bytes, manifest_sha256=sha(target))
    prov['package_metadata']['readme_sha256'] = sha(args.output / 'README.md')
    prov['source_roots']['corrected_cp_measure'] = str(args.output)
    prov['cp_measure_correction'] = dict(date='2026-12-20', builder_sha256=sha(Path(__file__)),
                                         scope='Six corrected compact profiles only; no change to the paper or object/mask archives.', profiles=notes)
    dump(args.output / 'manifests/provenance.json', prov)
    keys = [row['relative_key'] for row in rows if row['source_group'] == 'corrected_cp_measure']
    assert len(keys) == 6
    keys += ['README.md', 'manifests/profiles.parquet', 'manifests/provenance.json']
    old_hashes = {row['relative_key']: row['sha256'] for row in manifest.to_pylist()}
    dump(args.output / 'COMPLETE.json', {key: {'before': old_hashes[key] if key in old_hashes else sha(args.release / key), 'after': sha(args.output / key)} for key in keys})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('audit', 'archive', 'records', 'release', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
