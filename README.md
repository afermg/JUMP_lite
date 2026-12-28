# JUMP-Lite

**JUMP-Lite** is a compact, analysis-ready subset of the [JUMP Cell Painting dataset](https://registry.opendata.aws/cellpainting-gallery/). It combines compressed five-channel microscopy images with per-site deep-learning embeddings, Cellpose cell and nuclei instance masks, exact links to the original TIFFs, perturbation metadata, curated RefChemDB annotations, and publication artifacts for the four-plate Target-2 compression analysis.

> **Release status (2026-10-19):** JUMP-Lite v1.0 is publicly accessible in the Cell Painting Gallery.

> **Data correction:** A separate Table S6 rerun corrects model inputs and
> Target-2 `cp_measure` preprocessing. Six corrected compact Target-2 profiles
> were staged for the existing v1.0 paths on December 20, 2026. Staging does not
> change public downloads; see the [correction note](cpg_upload/TABLE_S6_CORRECTION.md).

## Dataset at a glance

|                             |                              v1.0 |
|-----------------------------|----------------------------------:|
| JUMP sources                |                                 6 |
| Batches                     |                                30 |
| Plates                      |                               551 |
| Wells                       |                           163,776 |
| Modality identities, including controls |                 24,356 |
| Image sites                 |                           655,101 |
| Mask-covered sites          |                           632,672 |
| Cell/nuclei mask arrays     |                         2,530,688 |
| Channels                    |        5: AGP, DNA, ER, Mito, RNA |
| Compressed image variants   |              4: Zstd, HQ, MQ, D20 |
| Lossless Zstd               |              4.8 TB (4.4 TiB) |
| JPEG XL HQ                  |          237.7 GB (221.4 GiB) |
| JPEG XL MQ                  |            92.0 GB (85.7 GiB) |
| JPEG XL D20                 |            16.2 GB (15.1 GiB) |
| Embedding variants          |                                16 |
| Per-site embedding Parquets |                        10,481,616 |
| Curated annotation rows     | 29,142 across 1,526 perturbations |

The release covers `source_2`, `source_4`, `source_6`, `source_7`, `source_8`, and `source_13`, with at most four sites per well. It contains **24,347 treatments and nine control identities**. ORF overexpression and CRISPR knockout of the same gene count separately. Reagent identifiers and overlapping compound groups produce different totals; the [data card](DATA_CARD.md#counts-and-coverage) explains them.

## Access

Have a well-level embedding Parquet? [Find similar wells with DuckDB](docs/well_profile_quickstart.md), using your own model or target annotations.

Start with the [public site index](https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/source_all/workspace/publication_data/2026_jump_lite/metadata/v1.0/jump_lite_site_index.parquet) or the [access guide](cpg_upload/PUBLIC_PATHS.md). The index identifies all 655,101 sites and their five source TIFF URLs.

Public root:

```text
s3://cellpainting-gallery/cpg0016-jump/source_all/
```

| Component | Path below the public root |
|---|---|
| Compressed images | `images/jump_lite_v1.0/images_compressed/<codec>.zarr/` |
| Metadata and annotations | `workspace/publication_data/2026_jump_lite/metadata/v1.0/` |
| Cell and nuclei instance masks | `workspace/publication_data/2026_jump_lite/segmentation/2026_jump_lite_v1.0/{cell_masks,nuclei_masks}/{zstd,jpegxl_lossy_mq}.zarr/` |
| Target-2 masks, object features, and compact profiles | `workspace/publication_data/2026_jump_lite/target_2/v1.0/` |
| Per-site embeddings | `workspace_dl/embeddings/<model>-<codec>/jump_lite/v1.0/` |

Start by downloading the small metadata bundle; AWS credentials are not required:

```bash
aws s3 cp --no-sign-request --recursive \
  s3://cellpainting-gallery/cpg0016-jump/source_all/workspace/publication_data/2026_jump_lite/metadata/v1.0/ \
  jump_lite_metadata/
```

The [Croissant 1.0 metadata](croissant.json) describe the five public release tables and metadata manifest, including exact URLs, sizes, and hashes. The [data card and responsible-use documentation](DATA_CARD.md) cover provenance, intended use, limitations, licensing, and maintenance. The [complete specification](cpg_upload/JUMP_LITE_README.md) documents image, embedding, and mask layouts.

## What is included

- **Images:** a 4.8 TB (4.4 TiB) lossless Zarr v3 store (`zstd`) plus Zarr v2 JPEG XL stores at high quality (`jpegxl_lossy_hq`, 237.7 GB), medium quality (`jpegxl_lossy_mq`, 92.0 GB), and high compression (`jpegxl_lossy_d20`, 16.2 GB). Each site is one unsigned 16-bit `(channel, y, x)` array. Reading JPEG XL arrays requires a compatible NumCodecs implementation such as `imagecodecs`.
- **Segmentation masks:** 2,530,688 losslessly encoded Zarr v3 arrays provide Cellpose cell and nuclei instance labels for 632,672 sites under both lossless Zstd and MQ inputs. Every mask is `uint16` with shape `(1, height, width)`. Cell and nuclei labels are independent: label IDs are not paired across object types, sites, or codecs.
- **Embeddings:** per-site long-form Parquets from DINOv2, randomly initialized DINOv2, MorphEm, OpenPhenom, and two SubCell input variants. These are site-level outputs (each site is an image and contians all five channels).
- **Metadata:** `jump_lite_site_index.parquet` is the primary index and links every compressed site to its five original JUMP TIFF URLs. The release also provides a channel-level image index, perturbation metadata, a plate manifest, and a machine-readable manifest.
- **Annotations:** `jump_lite_refchem_annotations.parquet` contains the release-relevant RefChemDB/JUMP confidence matches, including targets, genes, activity fields, confidence tiers, and direction-match indicators.
- **Target-2 artifacts:** 163,786 cell/nuclei instance-mask NPZ files (4.304 GB), 86,989 per-site object-level `cp_measure` Parquets (253.990 GB), and 66 canonical compact raw-feature Parquets (506.6 MB) from the four-plate compression subanalysis. Separate manifests record exact codec coverage, mask availability, shapes, empty files, schema and site-set digests, checksums, recorded mask scripts, and a release-time profile-producer code snapshot; partial variants are labeled rather than silently intersected.

Site identifiers have the form:

```text
<source>__<batch>__<plate>__<well>__<site>
```

The original TIFFs remain in their source-specific `cpg0016-jump/source_<n>/` locations and are not duplicated in JUMP-Lite.

## Provenance

The exact 655,101-site paper benchmark cohort is frozen across all four image variants. It contains 163,773 wells with four available sites and three wells with three available sites. The embedding collections share this same site set for the lossy image variants they cover. Masks cover a separate frozen subset of 632,672 sites in 158,168 wells; 22,429 released image sites have no masks. Object coverage does not by itself prove that every derived output used the intended pixels; the release audit records the remaining checks for the repaired MQ sites.

For new JUMP-Lite analyses, use the [current site manifest](metadata/jump_lite_analysis_v1_site_manifest.parquet),
[well manifest](metadata/jump_lite_analysis_v1_well_manifest.parquet), and
[perturbation metadata](metadata/jump_lite_analysis_v1_perturbation_metadata.parquet).
They contain **655,021 sites in 163,756 wells**. The [recorded exclusions](metadata/jump_lite_analysis_v1_exclusions.json)
remove 20 reviewed wells where a required compartment was empty across all four selected lossless sites.
Nineteen had no detected nuclei. The remaining well (`CP5-SC1-10 / O08`) had two nuclei but no detected cells.
An empty compartment at just one site is not grounds to remove a well. Examples:

- `source_13 / 20221017_Run3 / CP-CC9-R3-03 / E18` also had no detected cells. Its five unused fields
  (sites 4–8, fields F005–F009) had no detected nuclei on the original TIFFs and were not substituted.
- `source_2 / 20210823_Batch_10 / 1086292006 / D20` had 26 detected cells across sites 1–4, but no nuclei.

Use the frozen v1.0 manifests and deposited files
to reproduce the paper; this membership correction does not change them or the published scores.
To regenerate the analysis manifests locally, run

```bash
python prep/build_jump_lite_analysis_manifest.py data/generated/jump-lite-analysis-v1
```

## How JUMP-Lite was generated

```text
public JUMP TIFFs
  → plate filtering and deterministic site selection
  → lossless Zstd and JPEG XL site-major Zarr arrays
  → Cellpose cell/nuclei masks for lossless Zstd and MQ
  → model-specific tiling and per-site embeddings
  → frozen metadata and annotation tables
  → cross-variant validation and CPG deposit
```

The generation and analysis resources remain part of this repository:

- [Bootstrap and source-data preparation](prep/README.md), including the [deterministic site-selection query](prep/build_jl_index.sql)
- [Validated release image compressor](src/compress_tif_release.py) and [embedding driver](prep/aliby_featurize.py)
- [Release metadata, validation, and CPG layout](cpg_upload/README.md)
- [Complete dataset specification and model provenance](cpg_upload/JUMP_LITE_README.md)
- [Image preprocessing by model: stain order, tile or crop size, intensity transforms, and config code](docs/table_s6_input_audit.md)
- [Target-2 masks, object-feature, and compact-profile artifact specification](cpg_upload/TARGET2_ARTIFACTS_README.md)
- [Technical analysis pipeline](PIPELINE.md) and [paper reproduction guide](REPRODUCE.md)

## Reproducibility

Run `nix develop` followed by `just --list` to inspect the generation and
reproduction recipes. The bounded source-stratified dataset check validates the
complete 655,101-site release index and reproduces one five-channel site from
each of the six release sources under all four published image codecs:

```bash
just dataset-smoke jump_lite_metadata/jump_lite_site_index.parquet
```

It writes only below `data/generated/dataset-smoke/` and refuses existing or
symlinked output paths. Maintainers can use `just dataset-smoke-local` to compare
every generated Zarr metadata/chunk file with canonical release stores. The
2026-09-01 public-download and local-reference validations each reproduced
24/24 sampled arrays byte-for-byte and verified six lossless Zstd round trips;
their portable hashes and environment are retained
in [`reproducibility/validation/dataset-smoke-20260901.json`](reproducibility/validation/dataset-smoke-20260901.json).

For figures and tables, `just artifacts-list` inventories active-paper and
supporting bundles, `just artifacts-verify` performs non-mutating checksum and
provenance verification, and `just paper-artifacts-verify` checks the exact 39
figures and three generated tables in the final manuscript. Full commands,
inputs, safety rules, known external snapshots, and validation scope are in
[REPRODUCE.md](REPRODUCE.md).

## Citation

Please cite the JUMP-Lite manuscript:

> Muñoz AF, Fredin Haslum J, Shen R, Carpenter AE, Singh S. (2026). **JUMP-lite: Compact, reproducible benchmarking of cell representations.** [arXiv:2608.07632](https://arxiv.org/abs/2608.07632).

Release indices and related tables are archived at [Zenodo](https://doi.org/10.5281/zenodo.18705140).

## License

Repository code is available under the [MIT License](LICENSE). Data usage is governed by the terms of the Cell Painting Gallery and the original JUMP dataset.
