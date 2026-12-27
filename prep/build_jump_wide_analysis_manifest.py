"""Derive the non-Lite analysis cohort without updating historical manifests."""

import argparse
import csv
import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
KEY = "Metadata_Site_Key"
IDENTITY = tuple(
    f"Metadata_{name}" for name in ("Source", "Batch", "Plate", "Well", "Site")
)
MISSING = "REQUIRED_ORIGINAL_CHANNEL_MISSING"
ZERO = "HISTORICAL_ALL_ZERO_INPUT_QC"


def require_digest(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256: {path}")


def filter_batches(source, reasons, writer):
    flagged = pa.array(list(reasons))
    seen = set()
    written = 0
    for batch in source.iter_batches(batch_size=65536):
        keys = pc.binary_join_element_wise(*(batch[name] for name in IDENTITY), "__")
        if keys.null_count:
            raise ValueError("Null site identity")
        mask = pc.is_in(keys, value_set=flagged)
        for key in keys.filter(mask).to_pylist():
            if reasons[key] != ZERO or key in seen:
                raise ValueError(f"Unexpected or duplicate exclusion: {key}")
            seen.add(key)
        kept = batch.filter(pc.invert(mask))
        writer.write_batch(kept)
        written += kept.num_rows
    if seen != {key for key, reason in reasons.items() if reason == ZERO}:
        raise ValueError("Input did not contain every confirmed all-zero site")
    return written


def build(source_path, destination):
    ledger = ROOT / "docs/site_qc.tsv"
    lite = ROOT / "metadata/jump_lite_v1_site_manifest.parquet"
    require_digest(
        source_path, "4b2aa51eaae4fe8fb9b2df980784e0962dea1118d3be1a31518304d19093dc3e"
    )
    require_digest(
        ledger, "dd1ccfe03ed9687b500fffc37ba2095fd8c53cc0cdfeda09ef2bbef416afb9c7"
    )
    require_digest(
        lite, "cad0edc0663af0281e8243301afbf80c43ae24885bf8cfbcaca2d5ec571b21fc"
    )
    with ledger.open(newline="") as stream:
        reasons = {
            row[KEY]: row["reason_code"]
            for row in csv.DictReader(stream, delimiter="\t")
        }
    lite_keys = pq.read_table(lite, columns=[KEY])[KEY]
    if (
        len(lite_keys) != 655101
        or pc.any(pc.is_in(lite_keys, value_set=pa.array(list(reasons)))).as_py()
    ):
        raise ValueError("Unexpected Lite cohort or QC overlap")
    source = pq.ParquetFile(source_path)
    destination.mkdir(exist_ok=False)
    partial = destination / "jump_wide_nonlite_analysis.partial.parquet"
    with pq.ParquetWriter(partial, source.schema_arrow, compression="zstd") as writer:
        written = filter_batches(source, reasons, writer)
    if written != 6888041 or pq.read_metadata(partial).num_rows != written:
        raise ValueError("Unexpected analysis manifest count")
    output = partial.rename(destination / "jump_wide_nonlite_analysis.parquet")
    print(
        f"{source.metadata.num_rows:,} -> {written:,} non-Lite sites; Lite unchanged: {len(lite_keys):,}; {output}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Pinned, cleaned full_jump_nonlite_manifest.parquet"
    )
    parser.add_argument(
        "destination", type=Path, help="New output directory (must not exist)"
    )
    arguments = parser.parse_args()
    build(arguments.source, arguments.destination)
