# JUMP-wide pooled embeddings

These private candidate tables use the four reference-image models from the frozen
JUMP-wide union, not the separate JUMP-lite compression variants. Read one level and
one model at a time, e.g. `site/dinov2/part-*.parquet`. File and row-group boundaries
are for storage and do not change the unit of observation.

| Level | One row per | Value of `X_i` | Coverage |
| --- | --- | --- | --- |
| `site` | Eligible site and model | Median of feature `i` over that site's tiles | Omit explicitly excluded sites for that model. `Metadata_N_Tiles` is the denominator. |
| `well` | Eligible well and model | Median of feature `i` over **all original tiles** in that well | Preserve the existing whole-well exclusions and Float32 vectors. `Metadata_N_Sites` counts contributing sites. |

No normalization or rounding is applied on export. Odd tile counts select the middle
value; even counts use the existing Float32 interpolation contract. The well table is
not a median of site medians; individual tiles, not sites, carry equal weight.
`Metadata_JCP2022` uses the v0.13 well annotation and remains null if there is no
match. `Metadata_InChIKey` is the full key for annotated compounds only. Physical
coordinates and embedding values are retained even when a well annotation is absent.

Run `pool_jump_wide.py` with `--bundle` pointing to the frozen November 29 union
aggregation bundle, `--annotations` to the v0.13 `datasets/metadata` directory,
`--level site` or `--level well`, and `--output` to a **new** private directory.
The plan refers to external, checksummed source artifacts and completed producer
locks; a standalone clone does not include them. Use `--pilot` for the fixed ten-well
test across both input origins. The pilot compares every pooled site feature with
DuckDB; well export checks each source part and preserves its vectors. Only a
`COMPLETE.json` after validation denotes a finished table. A partial directory is
not a release and the writer does not upload it.
