# Find similar wells in a feature table

Given one well, which other perturbations have similar feature vectors? This CPU example reads one local **well-level** Parquet from one model. It ranks wells by cosine similarity and shows whether their annotated targets overlap the query's. It is an exploratory lookup, not a benchmark score.

From the repository root, start `duckdb` and run:

```sql
SET VARIABLE profiles = '/path/to/well/dinov2/part-00000.parquet';
SET VARIABLE annotations = 'metadata/jump_lite_v1_refchem_annotations.parquet';
SELECT Metadata_Well_Key, Metadata_JCP2022 FROM read_parquet(getvariable('profiles'))
WHERE Metadata_JCP2022 IS NOT NULL ORDER BY Metadata_Well_Key LIMIT 5;
```

Pick one returned well key, then run these two lines in the same session:

```sql
SET VARIABLE query_well = 'paste the well key here';
.read examples/well_neighbors.sql
```

- **Use your model:** point `profiles` at a Parquet with one row per `Metadata_Well_Key`, `Metadata_JCP2022`, and numeric columns `X_0`, `X_1`, … . Results rank only wells in the supplied file; do not mix models, codecs, or site-level rows. See the [JUMP-wide pooled table layout](../reproducibility/table_s6/POOLED_JUMP_WIDE.md) if you already have a local export.
- **Change annotations:** point `annotations` at another Parquet containing `Metadata_JCP2022` and `target`, then rerun `.read`. Multiple targets per perturbation are supported. Similarities and ranks stay fixed; `shares_target` is `NULL` if either perturbation has no target annotation, not `false`.
- **Interpret the output:** the query and candidates need a perturbation ID and a finite, nonzero vector. The ten nearest wells exclude the query perturbation; different wells can represent the same candidate perturbation. No normalization, control filtering, or cross-batch restriction is applied.
