# Table S6 data correction

On December 20, 2026, we staged six corrected Target-2 well-level `cp_measure`
tables at `target_2/v1.0/profiles/cp_measure/` and verified their checksums.
This upload did not change the public data or the analyses reported in the paper.

## Target-2 profiles

We applied min–max preprocessing to Raw and six codecs. For D2-E8, we generated
new masks for 5,218 sites and reused the original masks for 3,998. We recomputed
cell and nuclei counts from the corrected labels using the original count definition.

The six staged tables keep the original 2,561 columns. HQ, MQ, effort 3, and
D2-E8 each contain 1,536 wells. LQ (1,532 wells) and D10 (1,535 wells) omit
wells with excluded sites. The staging manifest and provenance record the
checksums and exclusions. Do not use the Raw profile to replace Zstd.

## JUMP-Lite embeddings

The rerun covers Raw, MQ, HQ, and D20. The December 20 upload contained no embeddings.

| Model | Correction |
| --- | --- |
| DINOv2 and its random-weight reference | Use DNA, AGP, Mito instead of AGP, DNA, ER. The reference uses a different saved checkpoint; do not mix old and new reference outputs. |
| SubCell | Use DNA, AGP, Mito, RNA instead of AGP, DNA, ER, Mito. |
| OpenPhenom | For compressed inputs, clip, convert to 8-bit, then z-score. |

## Reproduce the tables

- [JUMP-Lite tile embeddings: grouped Parquet](../reproducibility/table_s6/PARQUET.md)
- [JUMP-wide reference images: site and well medians](../reproducibility/table_s6/POOLED_JUMP_WIDE.md)
- **Target-2 profiles:** Run `python cpg_upload/correct_target2_cp_profiles.py --help` for required inputs. Check the output with `python cpg_upload/stage_corrected_target2_cp.py --root "$OUTPUT"`. This writes nothing unless you add `--upload`, which writes to staging only.
