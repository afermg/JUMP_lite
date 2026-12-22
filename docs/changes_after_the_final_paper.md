# What changed after the final paper

December 22, 2026. This note records changes since the camera-ready paper. **JUMP-Lite still contains the same 655,101 imaging sites.** For new analyses of the wider JUMP dataset, leave out 54 additional sites: every pixel in all five images at each site was zero. The original images, earlier releases, and published paper are unchanged.

## Which images to use

A site is one microscope field within a well. Each site should have five images, one per stain. The [list of excluded sites and reasons](site_qc.tsv) distinguishes missing images from images that exist but are blank:

| What we found | What changed outside JUMP-Lite |
|---|---|
| **1,221 sites with missing images.** Only 33 of the 6,105 required images were available. No site had all five, and we found no valid replacements in the archive we checked. | Already excluded: 6,889,316 → 6,888,095 sites. Do not subtract them again. |
| **54 sites with blank images.** We read all 270 original images and confirmed that every pixel was zero. | Newly excluded from the list for analysis: 6,888,095 → **6,888,041**. The earlier list still includes them. |

The 54 blank sites span 14 wells. Exclude individual sites **before** combining measurements by well. Five wells have no usable sites left; the other nine still have sites to use. Report how many sites contributed to each well.

## Which measurements and figures changed

- **Medium-quality images.** Of 119 affected JUMP-Lite sites, 113 were in the set approved for measurement repair. All 113 passed checks on file contents, row counts, and the 20 added measurements of how stains overlap (Costes). The other six were outside the repair set, not dropped from JUMP-Lite. We also verified 226 corrected pieces of the cell and nucleus outlines and two file lists. These checks do not establish that public downloads have been replaced; see the [release correction note](../cpg_upload/TABLE_S6_CORRECTION.md).
- **New measurements.** Processing finished for 282,437 sites from medium-quality images and 302,549 from losslessly compressed images. We kept 415,275 lossless sites measured with older software on a list for possible reprocessing. In a check of 343 objects at **one** site, only 30 of 482 measurements differed beyond the comparison threshold; all 30 describe shape (Zernike features). That check does not show that all other sites agree.
- **Target-2 compression figures.** Updating measurement names alone changed none of the 4,104 plotted correlations. Some columns measured the same shape once per stain. Counting each identical measurement only once left 3,816 correlations across six compression settings. The median correlations fell by 0.024–0.053, but **the six settings kept the same ranking**. This comparison used matched wells; it does not replace the paper’s site-level figure. The updated analysis follows `cp_measure` version `a5b89dfaf180de90646841116ed7dd1be22d1bf6`: it keeps ordinary shape Zernike measurements and leaves out radial Zernikes and advanced `SizeShape` measurements by default.
- **Corrected tables and model inputs.** On December 20, six corrected Target-2 tables of measurements per well were staged for release. That step did not change public downloads or include new model outputs. The [release correction note](../cpg_upload/TABLE_S6_CORRECTION.md) lists the affected tables; the [Table S6 input note](table_s6_input_audit.md) explains which stains each model uses and how its images are prepared.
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
