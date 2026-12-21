# Table S6 embedding storage

Full `reprocess` runs automatically finalize grouped Parquets after all codec shards complete.
Each `part-NNNNN/<model>.parquet` covers up to 256 consecutive manifest sites from one codec.
Use `(Metadata_Site_Key, tile)` to identify a row within a model and codec. The final
`manifest.json` lists parts, file checksums, row counts, site ranges and excluded models
with their reasons. Only `stage: complete` is a full export. The local `contract.json`
binds inputs for restarts and is not for publication.

The extractor uses one Parquet per model per site as an intermediate checkpoint.
For one shard the grouped directory defaults to `<output>-grouped`; for `shard-N`
siblings it defaults to `grouped/` beside the shards. Override with `--grouped-output`
(the same path on every shard); for custom shard names pass `--grouped-shards` in
index order. Limited inference runs only produce checkpoints.
Use a new output directory: an existing extraction ledger is bound to its original
producer and format. Previous NPZ and long-format Parquet runs remain readable by `aggregate`.

Each grouped row is one tile. `Metadata_Site_Key` is kept for joins and accompanied by
`Metadata_Source`, `Metadata_Batch`, `Metadata_Plate`, `Metadata_Well` (strings) and
`Metadata_Site` (integer), read from the site manifest and checked against the key.
`Metadata_JCP2022` identifies the annotated perturbation; `Metadata_InChIKey`
is the full compound key and is null for genetic perturbations. Sites outside
the JUMP-Lite well annotations retain their rows with both identifiers null.
Next come `tile`, `label`, `object`, `tp`, then one
float32 column per embedding dimension, in numeric order (`X_0`, `X_1`, …).
`X_7` holds the value previously identified by `branch = nahual` and `metric = X_7`.
Feature numbering is zero-based and local to the model; the extractor writes this
layout directly. No separate pivot or conversion is needed for a fresh run.
This is not the seven-column public v1.0 schema.
Each matrix retains its own tile count and order. Random DINO uses object label
`random`; the clipped SubCell rerun uses `clip01`. Optional dual-DINO products
have separate model names and are not substitutes for the public DINOv2 model.

To convert an existing completed codec on CPU, from the repository root:

```bash
python -m reproducibility.table_s6.convert_embeddings \
  --manifest "$SITE_MANIFEST" --shards "$MQ"/shard-{0,1,2,3} \
  --output "$NEW_ROOT/MQ" --min-free-gib 200
```

Use the manifest bound to the shards. For frozen runs that required an exclusion
overlay (including JUMP-Lite D20), pass the same `--exclusion-overlay` used for
the admitted aggregation. To test a few sites, add `--limit 3` and use a separate
output directory. A limited conversion is never marked complete.

The converter produces the same grouped output without running inference. It verifies
source checksums, writes a group to a temporary directory, reads back every coordinate
and every feature bit, and only then installs the group. A restart verifies completed
parts against their checksums and the original site receipts. Exclusions have no placeholder rows.
No masks, `cp_measure` tables, or CPG objects are modified.

Grouped schema v3 adds the two annotation columns without changing the v1.0
dataset release. Both fresh extraction and conversion use the lookup shipped
with the repository; no network access is needed. Export to a fresh grouped
directory rather than resuming a v2 grouped directory. To regenerate the lookup:

```bash
python -m reproducibility.table_s6.build_lite_compound_map \
  "$JUMP_V013/metadata/compound.csv.gz" metadata/jump_lite_v1_perturbation_metadata.parquet \
  metadata/jump_lite_v1_compound_inchikey.tsv
```

Fresh extraction checks every expected Zarr chunk before reading a site and
records each chunk's checksum. Resume rechecks every chunk, including in an
overlay. Ledgers from an older extractor are not reusable for continuing
inference; converting their completed embeddings does not revalidate source images.

For fresh inference, set `JUMP_S6_FROZEN_ROOT` to the frozen bundle containing
`runtime/model-env-v2`, and run with its interpreter and I/O dependencies.
`JUMP_S6_MODEL_REPOS` locates the local model checkouts (default: `models/` in
that bundle). `JUMP_S6_DINO_CHECKPOINT` and `JUMP_S6_OPENPHENOM_SNAPSHOT` can
override the default Torch and Hugging Face cache paths. Conversion of completed
shards does not require these model assets.
