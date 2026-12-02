# MS-AGAT

Multi-Sparsity Adaptive Graph Attention Network for Indoor Scene Classification.

[中文指南](README.zh-CN.md) · [Configuration](CONFIGURATION.md) · [Resources](docs/REPRODUCIBILITY.md) · [Verification](VERIFICATION.md)

This repository provides the MS-AGAT implementation and a crop-quality screening and review workflow. It includes model training/evaluation/inference, exact original-image split lists, 153/163 detector vocabularies, and offline tests. It does not include images, pretrained MS-AGAT checkpoints, CLIP/Swin baselines, ablation or robustness runners. Release validation covers offline software tests; it does not include a full benchmark training run.

## Environment

Python 3.10 is the target. Install in a separate environment:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

The commands above specify the recommended main-model environment. Crop screening uses CleanVision 0.3.7 and Pillow 10.2.0. First detector/encoder use may download pretrained weights. The new CLIP/Swin experiments are a separate workflow.

## Standalone training configuration

The repository includes [configs/msagat_main_train.yaml](configs/msagat_main_train.yaml) and [its adapter](scripts/train_from_config.py). They configure and launch the main-model implementation in this repository. After preparing the data and detector caches below, run:

```bash
python scripts/train_from_config.py --dry-run
python scripts/train_from_config.py --experiment mit67_153
```

Other experiment keys are `sun397_153`, `ls15_153`, and `ls15_163`. The configuration-based default output is `runs/mit67_main`; the direct CLI example below uses `runs/mit67`. See [training configuration instructions](docs/TRAINING_CONFIG.md) and the [resource index](docs/REPRODUCIBILITY.md).

[Supplementary records](supplementary/README.md) include baseline protocols and the updated per-class F1 summaries. They are not training checkpoints or new benchmark measurements.

## Fixed splits

| Dataset | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| MIT67 | 10934 | 1562 | 3124 | 15620 |
| SUN397 | 76127 | 10875 | 21752 | 108754 |
| LS15 | 3139 | 448 | 898 | 4485 |

Acquire images separately. Every list entry is relative to the image root. SUN397 uses full parent-directory class names. Use the included manifests; do not regenerate partitions for comparisons using the fixed evaluation protocol.

```bash
python scripts/audit_release_splits.py
python scripts/prepare_splits.py --root /data/MIT67/Images --out work/mit67/splits --existing-list-dir splits/MIT67
```

## Preprocessing with explicit human review

```bash
python scripts/screen_crops.py --splits work/mit67/splits --out work/mit67/quality --jobs 1
```

This produces four 0.7-width/height corner crops per training original. It checks decoding with Pillow and enables only CleanVision `low_information`. Automatic flags are NOT deletion decisions. Open `work/mit67/quality/review.csv`, inspect each `pending` image, set `decision` to `keep` or `drop`, and supply a reason for every drop. Unflagged crops default to keep. No test or validation image is screened.

The release stores crops as lossless PNG. CleanVision's 0.3.7 default threshold is used unless `--low-information-threshold` is supplied. Per-crop manual review records from the reported experiments are not included. New preprocessing runs produce their own review manifests; aggregate crop counts alone do not specify the retained images. Do not adjust thresholds or delete images merely to force a reported count.

```bash
python scripts/augment_filter.py --splits work/mit67/splits --quality-review work/mit67/quality/review.csv --out work/mit67/filtered --device cuda
```

All review entries must be resolved. The filter verifies crop hashes, applies ResNet-152 semantic filtering only to quality-approved crops and retains every training original. It records initial, quality-rejected, semantic-candidate and final crop counts. The reference features use original training images only. An undecodable original raises an error rather than silently changing the split.

## Detector, training and evaluation

```bash
python scripts/cache_detections.py --data work/mit67/filtered --out work/mit67/detections_153 --vocab 153 --weights yolov8s-worldv2.pt --device 0
python scripts/train.py --data work/mit67/filtered --cache work/mit67/detections_153 --out runs/mit67 --vocab 153 --seeds 42,123,456,789,2021 --epochs 40 --batch-size 16 --pool-profile near_paper --device cuda
python scripts/evaluate.py --checkpoint runs/mit67/seed_42/best.pt --data work/mit67/filtered --cache work/mit67/detections_153 --out runs/mit67/evaluation --device cuda
python scripts/predict.py --checkpoint runs/mit67/seed_42/best.pt --image /data/example.jpg --device cuda
```

Checkpoint selection uses validation Top-1, then lower unsmoothed main-classification CE. Validation cross-entropy is aggregated by sample count. Existing seed output directories are protected from overwrite. Use fresh cache/output directories when changing images or weights: detector caches are keyed by sample ID and are not fully content-addressed. `last.pt` is not an optimizer-state resume checkpoint.

For SUN397 or LS15, change roots and `splits/<dataset>`; class counts are inferred. LS15 standard uses 153; its separate extended setting uses 163 consistently in caching and training.

## Validation

```bash
python -m unittest discover -s tests -v
python -m compileall -q msagat scripts tests
python scripts/count_parameters.py --json
```

The default MIT67/153 classification network has 29,462,832 parameters, excluding the frozen detector. The default `near_paper` profile has pooling widths 512→1024→880→1. See the resource index for package contents and availability.

## Publication

This 2026-12-02 upload package integrates the standalone training configuration and updated supplementary records. See [release validation](docs/RELEASE_20261202.md).

Upload this directory's contents so README.md is at the repository root. See [upload instructions](docs/GITHUB_UPLOAD.md). License and citation information should be added by the repository owner when available.
