# Table S6 data correction

The submitted camera-ready manuscript is unchanged. These reruns are a data
correction, not a retroactive replacement of the inputs to the paper's reported
analyses. The correction uses the existing v1.0 object paths, not a new release.

- **Embeddings:** The JUMP-Lite rerun covers Raw, MQ, HQ, and D20. DINOv2 and
  its random-weight reference use DNA, AGP, and Mito instead of the first three
  stored channels (AGP, DNA, ER). SubCell uses DNA, AGP, Mito, and RNA rather
  than AGP, DNA, ER, and Mito. Compressed OpenPhenom inputs use z-scoring after
  clipping and 8-bit conversion. The random-weight rerun uses a different,
  saved checkpoint; do not mix its outputs with the original collection.
- **Target-2 profiles:** The `cp_measure` rerun applies min–max preprocessing
  for Raw and six codecs; D2-E8 was re-segmented. These are corrected Target-2
  profiles, not a rerun of the paper's original CellProfiler baseline.

On December 20, 2026, six corrected **compact well-level** `cp_measure` tables
were staged and checksum-verified under `target_2/v1.0/profiles/cp_measure/`.
HQ, MQ, effort 3 and D2-E8 each contain 1,536 wells; LQ contains 1,532 and D10
contains 1,535. The latter two omit wells with excluded sites instead of mixing
corrected and historical measurements. The original 2,561-column schema is
unchanged. Cell and nuclei counts were recomputed from corrected object labels
using the original count definition. For D2-E8, 5,218 sites needed new masks
and 3,998 used historical masks.

The staged package manifest and provenance record the replacement checksums and
exclusions. This upload did not promote files to the public bucket, replace the
archived masks or per-site measurements, or stage the corrected JUMP-Lite
deep-learning embeddings.

The MQ119 missing-chunk repair is separate. Before replacing CPG objects,
validate the exported files against the public schema, map each affected key,
and record codec and checkpoint provenance and any site exclusions. Raw
embeddings have no v1.0 collection to overwrite. The corrected Target-2 Raw
profile is not interchangeable with the deposited Zstd profile.
