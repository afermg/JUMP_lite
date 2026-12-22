# Image checks and corrected profiles for JUMP and JUMP-Lite

December 22, 2026. This note records changes since the camera-ready paper. **JUMP-Lite still contains the same 655,101 imaging sites.** For new analyses of the wider JUMP dataset, leave out 54 additional sites: every pixel in all five images at each site was zero. The original images, earlier releases, and published paper are unchanged.

## What is going to the Cell Painting Gallery

Status checked December 22, 2026. **Verified in staging** means the files were checked in the Gallery’s staging bucket. It does not mean they are available for public download.

### JUMP-wide embeddings for public release

We applied the JUMP-Lite image-processing steps to the original reference images across JUMP, not just to the Lite subset. Each model produces a numerical profile, or *embedding*. These are the four models verified in staging:

| Model | What distinguishes it | Tables prepared for release |
|---|---|---|
| DINOv2 | Trained model using the DNA, AGP, and Mito stains | By imaging site and by well |
| DINOv2 with random weights | Same input stains, but without learned weights; a comparison for trained DINOv2 | By imaging site and by well |
| OpenPhenom | Uses all five stains | By imaging site and by well |
| SubCell | Uses the DNA, AGP, Mito, and RNA stains | By imaging site and by well |

That makes **eight tables**. Each model covers **7,543,142 sites and 1,033,100 wells**. These are original-image profiles, not runs at every JUMP-Lite compression setting. Separate JUMP-wide results from per-channel DINOv2, MorphEm, and profiles calculated from image compression itself are not part of these eight staged tables.

**Also intended for JUMP-wide release, but not yet staged:**

- **DeepProfiler** measures cells around their nuclei. JUMP-wide processing is underway but incomplete.
- **PhenoProfiler** measures whole images. A partial run has verified 23,296 sites outside JUMP-Lite. The active run is processing JUMP-Lite; the remaining wider run is on hold.

### JUMP-Lite files in the same release effort

| Files | Staging status on December 22 |
|---|---|
| Six corrected Target-2 tables of measurements per well | **Verified in staging.** The December 20 upload also included the records describing these tables; it did not include embeddings. |
| Corrected cell and nucleus outlines for the medium-quality images | **Verified in staging:** 226 changed pieces of the masks and both file lists. |
| Cell and nucleus measurements (`cp_measure`) for medium-quality and lossless images | **Verified in staging:** 632,672 site files for each version. Each file contains measurements for individual objects, not one average for the site. The separate site and well summaries (158,168 wells per version) await completion and review. |
| Corrected embeddings for the four models above, using original images and the HQ, MQ, and D20 versions; additional per-channel DINOv2 and MorphEm profiles | **Prepared or being packaged locally.** The JUMP-Lite outputs include profiles for image tiles and summaries; the JUMP-wide staging check does not cover these files. The release uses corrected stain selections rather than offering the wrong-stain versions as alternatives. |
| Repairs to existing embedding files for 119 medium-quality sites | **Waiting for replacement:** 595 destination files still held the old data when checked; none was overwritten. Three full random-weight DINOv2 replacement collections (HQ, MQ, D20) are optional and were not part of that transfer. Old and new random weights should not be mixed. |
| Supplementary PhenoProfiler and DeepProfiler profiles | **JUMP-Lite is the first planned delivery:** site and well tables once complete and verified. Pilot and per-cell outputs are not included in that delivery. JUMP-wide profiles are a separate goal, not part of the current staging handoff. |

## Which images to use

A site is one microscope field within a well. Each site should have five images, one per stain. The [list of excluded sites and reasons](site_qc.tsv) distinguishes missing images from images that exist but are blank:

| What we found | What changed outside JUMP-Lite |
|---|---|
| **1,221 sites with missing images.** Only 33 of the 6,105 required images were available. No site had all five, and we found no valid replacements in the archive we checked. | Already excluded: 6,889,316 → 6,888,095 sites. Do not subtract them again. |
| **54 sites with blank images.** We read all 270 original images and confirmed that every pixel was zero. | Newly excluded from the list for analysis: 6,888,095 → **6,888,041**. The earlier list still includes them. |

The 54 blank sites span 14 wells. Exclude individual sites **before** combining measurements by well. Five wells have no usable sites left; the other nine still have sites to use. Report how many sites contributed to each well.

## Which image-model profiles changed

**JUMP-Lite.** We reran four models on the original images and three compressed versions (HQ, MQ, and D20). DINOv2 and its random-weight comparison now use the DNA, AGP, and Mito stains; the random-weight model also uses different saved weights. SubCell now uses DNA, AGP, Mito, and RNA. For compressed images, OpenPhenom now clips the intensities and converts them to 8-bit values before standardizing them. These changes affect the numbers in the profiles (also called *embeddings*), not which sites belong to JUMP-Lite. See the [old and corrected inputs side by side](../cpg_upload/TABLE_S6_CORRECTION.md#jump-lite-embeddings).

**JUMP-wide.** The [site and well tables](../reproducibility/table_s6/POOLED_JUMP_WIDE.md) already omit the same 54 blank sites. The well tables omit all 14 affected wells under their original rule; the new site list does not require other analyses to discard usable sites in those wells. Neither public file list was available when checked on December 22.

## Which measurements and figures changed

- **Medium-quality images.** Of 119 affected JUMP-Lite sites, 113 were in the set approved for measurement repair. All 113 passed checks on file contents, row counts, and the 20 added measurements of how stains overlap (Costes). The other six were outside the repair set, not dropped from JUMP-Lite. We also verified 226 corrected pieces of the cell and nucleus outlines and two file lists. These checks do not establish that public downloads have been replaced; see the [release correction note](../cpg_upload/TABLE_S6_CORRECTION.md).
- **New measurements.** Processing finished for 282,437 sites from medium-quality images and 302,549 from losslessly compressed images. We kept 415,275 lossless sites measured with older software on a list for possible reprocessing. In a check of 343 objects at **one** site, only 30 of 482 measurements differed beyond the comparison threshold; all 30 describe shape (Zernike features). That check does not show that all other sites agree.
- **Target-2 compression figures.** Updating measurement names alone changed none of the 4,104 plotted correlations. Some columns measured the same shape once per stain. Counting each identical measurement only once left 3,816 correlations across six compression settings. The median correlations fell by 0.024–0.053, but **the six settings kept the same ranking**. This comparison used matched wells; it does not replace the paper’s site-level figure. The updated analysis follows `cp_measure` version `a5b89dfaf180de90646841116ed7dd1be22d1bf6`: it keeps ordinary shape Zernike measurements and leaves out radial Zernikes and advanced `SizeShape` measurements by default.
- **December 20 upload.** We placed six corrected Target-2 tables of measurements per well in the Cell Painting Gallery’s staging area. This particular upload contained measurement tables, not embeddings, and did not replace any public files. The model reruns above were separate. See the [list of corrected tables](../cpg_upload/TABLE_S6_CORRECTION.md#target-2-profiles).
- **Repeating the paper’s analysis.** The [optional CPU example](https://github.com/afermg/JUMP-lite-repro/blob/061fbce/docs/uv_jump_benchmark.md) now handles tied values the same way as the paper’s ranking code. By default, it also compares controls within each plate rather than across plates in a batch. These fixes changed the example, not the released measurements or scores.

## Rebuild the site list for analysis

From the repository root, run the [script](../prep/build_jump_wide_analysis_manifest.py) with Python and PyArrow. Give it the 6,888,095-site input file and a **new** output directory. The script verifies the file against the SHA-256 recorded in the [verification results](../reproducibility/validation/jump-wide-site-qc-v1.json).

```bash
python prep/build_jump_wide_analysis_manifest.py /path/to/full_jump_nonlite_manifest.parquet analysis-site-qc-v1
```

Use `analysis-site-qc-v1/jump_wide_nonlite_analysis.parquet` for sites outside JUMP-Lite. All columns are preserved. The retained rows stay in order, but row numbers shift. To match earlier results, use the full `Metadata_Site_Key` (`source__batch__plate__well__site`), not the row number or well name alone.

We compared the old and new lists by site: exactly the 54 blank sites were removed and none were added. The 1,221 sites with missing images were absent from both. Including the unchanged [JUMP-Lite site list](../metadata/jump_lite_v1_site_manifest.parquet), the total goes from **7,543,196 to 7,543,142**.

To check that none of the exclusions is in JUMP-Lite, run this DuckDB query from the repository root. It should return `0`:

```sql
SELECT count(*) AS flagged_lite_sites
FROM read_parquet('metadata/jump_lite_v1_site_manifest.parquet')
JOIN read_csv('docs/site_qc.tsv', delim = '\t', header = true)
USING (Metadata_Site_Key);
```
- **Embedding inputs:** The [Table S6 input audit](table_s6_input_audit.md) records channel order and preprocessing by model. This is distinct from both site eligibility and downstream normalization; use extraction receipts to identify which recipe generated an existing profile.
