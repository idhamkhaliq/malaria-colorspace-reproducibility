# Malaria color-representation study — v2.1.0 companion

**Associated manuscript:** *When Color Matters Less: Representation Sensitivity Across Frozen and Fine-Tuned MobileNetV2 Models for Malaria Cell Classification* (working manuscript v29.0).

**Authors of this companion and associated manuscript:** Idham Khaliq; Uturestantix; Ari Warokka. See [attribution](docs/AUTHOR_ATTRIBUTION.md). This attribution does not retrospectively change the two-creator historical release or assert that all three wrote the historical software.

**Version 2.1.0 — release candidate pending publication and DOI verification.** The original [v2.0.0 tag](https://github.com/idhamkhaliq/malaria-colorspace-reproducibility/tree/v2.0.0) and [Zenodo DOI 10.5281/zenodo.22801688](https://doi.org/10.5281/zenodo.22801688) remain unchanged (commit `335583889a34e87e22add95c177cd587172c97ee`). This companion is not a replacement for the historical archive. Use branch `release/v2.1.0` for the aggregate-only source snapshot. The main branch retains older files for continuity; those historical files and their old checksum manifest are not part of the new release snapshot.

## What's new
- Three-author current attribution and explicit distinction from historical software authorship.
- Correct source dataset URL; qualified split-integrity claims.
- Fifty archived run-level aggregate records, including 40 primary CNN runs and 10 controls; no image-level records. Three missing accuracy SDs in the old aggregate table are filled from the exact historical run table; all other published table values are retained.
- Phase 8A: 40 archived prediction runs, 80 full-test and literal mapping-disjoint test aggregate records, coverage totals and descriptive contrasts. Overlap-only results are provided as cross-split summaries; per-class counts, per-run overlap metrics and raw identifiers are not redistributed.
- Recompute descriptive summaries from the included aggregates using Python 3 (standard library only):

```sh
python code/reproduce_v2_1_0_aggregates.py
```

The separate adapted read-only procedure `code/phase8a_readonly.py` requires the authorized private historical archive and original NLM mapping files. It cannot run from this public package alone. It is derived from the user-executed Phase 8A script; the adapted public variant was not independently rerun across all 40 archives. See [reproducibility scope](docs/REPRODUCIBILITY_SCOPE.md).

## Key findings and limits
Mean direct accuracy attenuation (RGB frozen gap minus RGB fine-tuned gap), in percentage points, is 2.0907 / 2.4067 on full tests and 2.1695 / 2.5715 after literal mapping-label exclusion ([0,1] / canonical). ROC-AUC attenuation is 0.7185 / 1.0066 full and 0.8056 / 1.1233 after exclusion. Both metrics are positive in all five repeated splits under both preprocessing regimes. Overlap affects 8.49–18.16% of the test images per partition. Original inferred-group and filepath disjointness checks passed, but literal official mapping labels overlap across subsets. Aliases remain unresolved; no patient-level independence, causal effect, independent cohorts, or external clinical validity is established. Absolute accuracy decreases after exclusion; overlap-only AUC is unstable and not estimable in one split. These are post hoc descriptive results.

## Source data and licensing
Dataset: https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip. Raw images, official mapping rows, source-derived filenames/group IDs, original split manifests, raw predictions, model weights and private logs are not redistributed in this companion. Source and third-party rights remain with their providers. Original software code: MIT; original documentation and derived research outputs: CC BY 4.0, subject to the existing notices. See LICENSE. The old v2.0.0 tag remains available for historical inspection; new publication does not relicense those files.

New release DOI: not yet assigned/verified. Use the historical DOI only for historical material until a new DOI is confirmed.
