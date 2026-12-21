"""Build the compact JUMP-Lite compound lookup from JUMP v0.13 metadata."""
import argparse
from pathlib import Path

import polars as pl

from reproducibility.table_s6.aggregate import digest


def build(compounds, wells, output):
    if digest(compounds) != '8885960e92ebd99eb33699a79129f517e668d78dd94f0d7478d39c9825bd3c0a':
        raise ValueError('Expected the JUMP v0.13 compound.csv.gz')
    jcp, inchi = 'Metadata_JCP2022', 'Metadata_InChIKey'
    needed = (pl.read_parquet(wells, columns=[jcp, 'Metadata_Perturbation_Type'])
              .filter(pl.col('Metadata_Perturbation_Type') == 'compound').select(jcp).unique())
    mapping = needed.join(pl.read_csv(compounds, columns=[jcp, inchi]), on=jcp, how='left', validate='1:1')
    if (mapping[inchi].null_count() or mapping[inchi].n_unique() != mapping.height
            or not mapping[inchi].str.contains(r'^[A-Z]{14}-[A-Z]{10}-[A-Z]$').all()):
        raise ValueError('Missing, ambiguous or malformed full compound InChIKey')
    mapping.sort(jcp).write_csv(output, separator='\t')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compounds', type=Path)
    parser.add_argument('wells', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.compounds, args.wells, args.output)
