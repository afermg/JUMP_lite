"""Derive the current analysis cohort from the frozen JUMP-Lite v1.0 release."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import polars as pl


METADATA = Path(__file__).resolve().parents[1] / "metadata"
COORDINATES = ["Metadata_Source", "Metadata_Batch", "Metadata_Plate", "Metadata_Well"]
PARENT_FILES = {
    "site_manifest": "cad0edc0663af0281e8243301afbf80c43ae24885bf8cfbcaca2d5ec571b21fc",
    "well_manifest": "2171d337b3e04819138aa8b0a17f9927cc2bca4e29012e13bdf16959a0ab62c1",
    "perturbation_metadata": "bbedb37f12fdeb9a09e72abaa166159d286052dc1201166d811c5310db5cd7e1",
}


def build(metadata: Path = METADATA) -> dict[str, pl.DataFrame]:
    policy = json.loads(
        (metadata / "jump_lite_analysis_v1_exclusions.json").read_text()
    )
    well_key = policy["excluded_well"]
    coordinates = dict(zip(COORDINATES, well_key.split("__"), strict=True))
    sites = policy["excluded_sites"]
    if (
        policy["source_release"] != "JUMP-Lite v1.0"
        or sites != [0, 1, 2, 3]
        or policy["lossless_cells_per_site"] != [0] * len(sites)
        or policy["lossless_nuclei_per_site"] != [0] * len(sites)
    ):
        raise ValueError(
            "Expected one reviewed four-site well with no detected objects"
        )
    excluded = pl.all_horizontal(
        pl.col(column) == value for column, value in coordinates.items()
    )
    outputs = {}
    for kind, checksum in PARENT_FILES.items():
        source = (metadata / f"jump_lite_v1_{kind}.parquet").read_bytes()
        if hashlib.sha256(source).hexdigest() != checksum:
            raise ValueError(f"Unrecognized JUMP-Lite v1.0 {kind}")
        table = pl.read_parquet(io.BytesIO(source))
        matches = table.filter(excluded)
        if kind == "site_manifest":
            expected_keys = [f"{well_key}__{site}" for site in sites]
            if sorted(matches["Metadata_Site_Key"].to_list()) != expected_keys:
                raise ValueError(
                    "Excluded site identities differ from the reviewed sites"
                )
        elif matches.height != 1:
            raise ValueError(f"Expected one excluded well in {kind}")
        outputs[kind] = table.filter(~excluded.fill_null(False))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New directory for the three analysis manifest tables"
    )
    args = parser.parse_args()
    outputs = build()
    args.output.mkdir(parents=True, exist_ok=False)
    for kind, table in outputs.items():
        table.write_parquet(args.output / f"jump_lite_analysis_v1_{kind}.parquet")


if __name__ == "__main__":
    main()
