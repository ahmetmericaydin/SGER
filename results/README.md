# Result scope and provenance

`test_metrics.csv` contains the primary-dataset results for seeds 0, 42, and 2026.
The seed-42 detector comparison and all three-seed ablation rows are retained without
changing their numerical values. Rows for seeds 17 and 25 are outside this manuscript
cohort and are not included in this sharing package.

`primary_three_seed_summary.csv` is calculated from the six D-FINE-S/SGER rows by
`scripts/seed_statistics.py`. Standard deviations use the sample convention (n−1).
Gains are calculated before formatting/rounding; subtracting displayed rounded
means can differ by 0.001 percentage points.

`paired_localization.csv` is unchanged and contains seeds 0, 42, and 2026.

`zero_shot_summary.csv` records the aggregate values supplied by the author for
Table 8: Zagreb test (214 images) and KIOS UAV test (383 images), totaling 597 images.
Relative gains are calculated from the displayed aggregate means. Per-seed external
metrics, prediction files, and model checkpoints are not included, so the aggregate
external means and SD cannot be recomputed from this package. No per-seed external
results have been inferred or generated.
