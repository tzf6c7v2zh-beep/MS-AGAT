# Experimental supplementary records

The fixed original-image lists are in ../splits/ (nine train/validation/test files). Do not regenerate the fixed partitions. The main-model execution configuration is ../configs/msagat_main_train.yaml; see ../docs/TRAINING_CONFIG.md.

| File | Scope |
|---|---|
| baseline_protocol.json | CLIP/Swin protocol, selected settings and epochs; baseline runners are not included |
| reported_runs.json | Reported CLIP/Swin and LS153 per-run metrics and confirmed counts |
| recomputed_summaries.json | Arithmetic means and sample SDs for those per-run values |
| metric_aggregation_check.json | Equal-weight Macro-F1 aggregation and rounding check for Table 1 and Table A1 |
| crop_selection.json | Stage-specific training crop counts |
| per_class_display_values.json | Current Table A1, with three-decimal F1 values |
| final_f1_values.json | Reported final class F1 means before display rounding and their aggregate |
| verified_integer_counts.json | Reported subway/corridor counts and LS concept-removal correct counts |
| robustness_author_summaries.json | Perturbation summaries and single-evaluation counts |
| object_vocabulary_153.csv / object_vocabulary_163.csv | Manuscript vocabulary tables; runtime vocabulary files are in ../configs/ |

The 2026-12-02 F1 update supersedes the earlier appendix F1 display values. The class means average to 94.64379075074627%, displayed as 94.64% Macro-F1. The previously reported sample SD 0.33 percentage points is retained, not recomputed: class means do not determine across-training-run SD. These tables are reported experimental records, not newly generated predictions. Complete image-level predictions, trained checkpoints and per-crop review decisions are not bundled.
