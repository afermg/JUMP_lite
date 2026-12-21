# Image preprocessing by model

Source: [JUMP-lite preprint, Table S6, PDF page 17](https://arxiv.org/pdf/2608.07632).
Audited PDF SHA-256: `aea8286e7ba836f569e0f9d7e3fd7300fa2fac3394de624a0d2c9a2fad356dee`.

This is **image preprocessing before feature extraction**, not the downstream
`src/norm_3/` profile-normalization pipeline.

## Channel identity

`src/compress_tif_release.py` writes channels in **AGP, DNA, ER, Mito, RNA**
order. The legacy compressor sorts the channel-named TIFFs into the same order.
The table's **Nuclei = DNA** on disk. Consequently, **DNA, AGP, Mito is
`[1, 0, 3]`, not `[0, 1, 2]`** (which includes ER and excludes Mito).
These indices assume that canonical storage order; other datasets must be
reordered before using these drivers.

## Explicit settings

`prep/model_inputs.py` supplies both `prep/aliby_featurize.py` and the local
exploratory `analysis/aliby_featurize.py` driver.

The [JUMP-Lite v1.0 provenance table](../cpg_upload/JUMP_LITE_README.md#image-and-site-lineage) uses the corrected inputs below. For files generated before the correction, check the extraction receipt rather than inferring the inputs from the version label alone.

| Model / variant | Tile | Stains in input order | Intensity transform before tiling | Config code |
|---|---|---|---|---|
| DINOv2 | 224 × 224 | DNA, AGP, Mito | Per-site, per-stain z-score | [DINO settings][dino] |
| ViT-random (`dinov2_random`) | 224 × 224 | DNA, AGP, Mito | Same as pretrained DINOv2; weights differ, not pixels | [Shared settings][dino] · [random model setup][random] |
| MorphEM (Table S6 client config) | 224 × 224 | AGP, DNA, ER, Mito, RNA | Per-site, per-stain z-score | [MorphEM settings][morphem] |
| OpenPhenom | 256 × 256 | AGP, DNA, ER, Mito, RNA | Per stain: clip to site percentiles 0.5–99.5, rescale to [0,1], convert to uint8, then z-score. The rerun appends a zero sixth plane at inference; it is not a measured stain. | [OpenPhenom settings][openphenom] · [model adapter][adapter] |
| SubCell (corrected `subcell_clip01`) | 448 × 448 | DNA, AGP, Mito, RNA | Per stain: clip to site percentiles 0.5–99.5 and rescale to [0,1]; no uint8 conversion or z-score | [SubCell settings][subcell] |
| DINOv2 second pass / dual (separate variant) | 224 × 224 | DNA, ER, RNA; dual also uses DNA, AGP, Mito first | Per-site, per-stain z-score; dual concatenates embeddings of the same tile, not the input pixels | [Passes and geometry][dual] |

[dino]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/prep/model_inputs.py#L23-L29
[random]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/prep/aliby_featurize.py#L74-L79
[morphem]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/prep/model_inputs.py#L30-L36
[openphenom]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/prep/model_inputs.py#L37-L43
[adapter]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/reproducibility/table_s6/reprocess.py#L181-L195
[subcell]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/prep/model_inputs.py#L44-L50
[dual]: https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/reproducibility/table_s6/dual_dino.py#L59-L84

The [rerun tiler](https://github.com/afermg/JUMP_lite/blob/6311358ec33b838014917b225263fc7422d2cf10/reproducibility/table_s6/reprocess.py#L52-L79) takes non-overlapping, complete tiles at native resolution after intensity preprocessing. A tile is not a whole site resized to the tile dimensions.

For the five-channel models, S6's “CP” denotes channel membership; the
existing on-disk order is retained. For SubCell, the explicit order follows
S6's listed channels. This is **not** an assertion that S6 specifies a mapping
onto the HPA checkpoint's `rybg` biological slots. That mapping and any remote
model-server preprocessing require separate verification.

Aliby `CropTiler` clips at the 0.5th/99.5th percentiles and rescales to [0, 1],
then optionally converts with `(pixels * 255).astype(uint8)`, then optionally
z-scores. Statistics are per image/channel, before cropping, over Z/Y/X.
The tests exercise the installed dependency on synthetic images, not just
configuration dictionaries. No additional ImageNet normalization is requested
by these drivers.

## Object measurements and reference models

These use separate extraction paths. Public configuration links are provided where available; a named local producer is not a published config. These settings do not establish whether an artifact is complete or public.

| Extractor / scope | Stains in input order | Spatial and intensity preprocessing | Config code |
|---|---|---|---|
| `cp_measure` — full MQ / lossless object tables | AGP, DNA, ER, Mito, RNA | Native decoded uint16 field, measured inside cell and nucleus masks. No whole-site min–max step in this loader. The DuckDB site/well export aggregates measurements and never rereads pixels. | Local frozen `bulk_extract.py` (not published) |
| `cp_measure` — corrected Target-2 | AGP, DNA, ER, Mito, RNA | Native field; float64 min–max to [0,1] per site and stain before object measurement. No percentile clipping or z-score; a constant stain makes the site ineligible. | Local `cp_stage1.py`; [correction and provenance](../cpg_upload/TABLE_S6_CORRECTION.md) |
| DeepProfiler — nucleus-centered reference | DNA, RNA, ER, AGP, Mito | Bilinear 128 × 128 crops centered on nuclei, zero extrapolation at boundaries; min–max per crop and stain. No field resize or multiplication by the mask. | [upstream example](https://github.com/broadinstitute/DeepProfilerExperiments/blob/bf5eaa05f9e772ca4abc7b4629b10c5bedc5dba1/resources/config/cell_painting_cnn_profiling_example.json) |
| PhenoProfiler — whole-field reference | DNA, ER, RNA, AGP, Mito | Anti-aliased resize of each full plane to 448 × 448; unsigned integers scaled by dtype range, or finite floats already in [0,1]. No percentile clipping, z-score, or tiling. | [PhenoProfiler input adapter][pheno] |
| PhenoProfiler — exploratory cell pilot only | DNA, ER, RNA, AGP, Mito | In-bounds 96 × 96 nucleus-centered crops, then the same 448 × 448 resize and intensity conversion. Uses field weights, not a validated single-cell checkpoint. | Local `matched.py` crop config · [input adapter][pheno] |

[pheno]: https://github.com/afermg/nahual/blob/0c104432ed9c55348332be5091472a4e0a7f5d2d/models/phenoprofiler/server.py#L17-L43

The original CellProfiler baseline is an imported profile table, not a `cp_measure` extraction; neither `cp_measure` row documents its image preprocessing.

## Corrections

- DINOv2 and ViT-random previously selected `[0, 1, 2]`: AGP, DNA, **ER**.
- The public OpenPhenom driver used `minmax_8bit`, which the installed Aliby
  `CropTiler` does not implement. Replaced with explicit clipping, uint8
  conversion, and standard scaling.
- The public SubCell driver selected `[0, 1, 2, 3]` and inherited z-scoring;
  the local analysis driver selected `[3, 2, 1, 0]`. Both included ER and
  omitted RNA. Both now use the S6 channel set and clipping/min-max settings.
- MorphEM retains all five channels and now explicitly requests z-scoring.
- ViT-random still uses `pretrained=False`; input settings match DINOv2.

## Existing results and limits

**These edits do not retroactively validate or correct existing profiles,
figures, or preprint results.** Historical run configurations must be checked
to establish which channels actually produced those results. Changed inputs
require a new extraction and downstream analysis before results can be
attributed to the corrected protocol.

Use a **fresh `ALIBY_OUTPUT` root** for corrected runs. Both drivers write
`table_s6_inputs.json` per model/dataset/codec before launching workers, and
reject nonempty historical output directories without that receipt or with a
mismatched receipt. This prevents `overwrite=False` from silently retaining
old profiles while adding corrected ones. Do not add receipts to old outputs
or delete old outputs to bypass the guard. A receipt records requested client
settings; it does not attest to remote weights or server-side transforms.

The public prep driver contains no `cp_measure` extraction branch. The local
pilot uses an external Aliby `build_pipeline_steps` implementation; this audit
has **not established** S6 min-max normalization for that separate path.
Do not treat DL checks as verification of the cp_measure row. No running jobs,
remote services, external package checkouts, or existing result files were
modified, and no full model-inference rerun was performed.

## Validation

```sh
.venv/bin/python -m pytest -q tests/test_model_inputs.py
```

Contract/receipt tests do not need a model server. Driver-wiring and numerical
integration tests require Aliby and skip if it is unavailable. They verify
channel identity/order, crop sizes, both clipping tails, uint8 conversion,
z-scoring, SubCell's [0, 1] scaling, and rejection of stale output contracts.
