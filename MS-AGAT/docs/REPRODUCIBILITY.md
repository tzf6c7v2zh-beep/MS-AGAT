# Reproducibility resource index

- Main model: `msagat/model.py`; training: `scripts/train.py`.
- Standalone configuration: `configs/msagat_main_train.yaml`; launcher: `scripts/train_from_config.py`.
- Fixed split files: `splits/{MIT67,SUN397,LS15}/{train,val,test}.txt`; check with `python scripts/audit_release_splits.py`.
- Quality screening: `configs/quality_screening.json`, `scripts/screen_crops.py`; human review is required before `scripts/augment_filter.py`.
- Detector vocabularies: `configs/vocabulary_153.json` and `configs/vocabulary_163.json`.
- Library specifications: `requirements.txt` and README environment commands. The baseline environment is recorded separately in `supplementary/baseline_protocol.json`.
- Evaluation: `scripts/evaluate.py` reads `best.pt`, test CSV and matching detection cache. It validates class mappings and vocabulary. Outputs include `metrics.json`, `test_per_class.csv` (including support) and `test_predictions.csv` (image ID, true and predicted labels/classes).
- Five-run training outputs: each seed's checkpoint, history, per-class metrics and predictions, plus `all_seed_summary.json`. Config-based launches also record `resolved_training_config.yaml`.
- Reported experimental summaries: `supplementary/README.md`.

## Evaluation example

After training with the YAML default paths:

```bash
python scripts/evaluate.py --checkpoint runs/mit67_main/seed_42/best.pt --data work/mit67/filtered --cache work/mit67/detections_153 --out runs/mit67_main/recheck_seed42 --device cuda
```

Use the corresponding checkpoint for each of the five seeds. Compute metrics from each run's unrounded predictions, then calculate the arithmetic mean and sample SD (ddof=1). Do not average rounded table entries or pool five runs as if they were one prediction set.

## Release scope and limitations

This is a main-model implementation and preprocessing package. It does not supply dataset images, trained MS-AGAT checkpoints, per-crop manual review decisions, complete image-level prediction records, CLIP/Swin training runners, or ablation/perturbation runners. Baseline configurations and result summaries are provided separately from runnable implementations. Aggregate counts do not specify crop membership. New preprocessing runs require manual review and produce their own selection manifests. Release validation consists of software checks and does not include full benchmark training.
