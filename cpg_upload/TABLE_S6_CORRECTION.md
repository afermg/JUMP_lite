# Table S6 data correction

The submitted camera-ready manuscript is unchanged. These reruns are a data
correction, not a retroactive replacement of the inputs to the paper's reported
analyses. The current public deposit is still v1.0; the replacements described
here have not been staged or promoted.

- **Embeddings:** The JUMP-Lite rerun covers Raw, MQ, HQ, and D20. DINOv2 and
  its random-weight reference use DNA, AGP, and Mito instead of the first three
  stored channels (AGP, DNA, ER). SubCell uses DNA, AGP, Mito, and RNA rather
  than AGP, DNA, ER, and Mito. Compressed OpenPhenom inputs use z-scoring after
  clipping and 8-bit conversion. The random-weight rerun uses a different,
  saved checkpoint; do not mix its outputs with the original collection.
- **Target-2 profiles:** The `cp_measure` rerun applies min–max preprocessing
  for Raw and six codecs; D2-E8 was re-segmented. These are corrected Target-2
  profiles, not a rerun of the paper's original CellProfiler baseline.

The MQ119 missing-chunk repair is separate. Before replacing CPG objects,
validate the exported files against the public schema, map each affected key,
and record codec and checkpoint provenance and any site exclusions. Raw
embeddings have no v1.0 collection to overwrite. The corrected Target-2 Raw
profile is not interchangeable with the deposited Zstd profile.
