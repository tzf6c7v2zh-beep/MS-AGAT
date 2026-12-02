# MS-AGAT standalone main-model training configuration

This repository provides a standalone YAML configuration and a launcher for the
main-model training entry point. The configuration specifies training parameters,
dataset paths and fixed implementation settings.

## Files and installation

The following files are included in this repository:

- `configs/msagat_main_train.yaml`
- `scripts/train_from_config.py`
- `docs/TRAINING_CONFIG.md`

The original model and training files remain the training implementation. The
adapter reads YAML and invokes `scripts/train.py` with its supported arguments.
The repository's `requirements.txt` already lists `PyYAML==6.0.1`.

## Default experiment and editable fields

The default is `mit67_153`: MIT Indoor-67, 153 detector vocabulary entries,
ImageNet-pretrained ResNet-50, and the default `near_paper` pooling profile.
Training uses seeds `42, 123, 456, 789, 2021`, batch size 16, a maximum of 40
epochs, AdamW learning rate 0.0002, weight decay 0.0001, and early-stopping
patience 20.

The `model`, `training`, and selected `experiments` fields determine the command
passed to the original trainer. Relative paths are always resolved from the
MS-AGAT repository root, including a relative `--config` path. The
`implementation_fixed` section documents and validates settings that the original
trainer does not expose as CLI arguments. Editing such a fixed value without a
corresponding implementation change is rejected rather than silently ignored.
`metadata` stores descriptive configuration information and is not a source of training arguments.

Set `device: cpu` for CPU execution or `device: cuda:0` for a particular GPU.
On Windows, `workers: 0` may be useful when starting DataLoader workers is
problematic. The default `deterministic: false` follows the trainer;
setting it to true uses that trainer's best-effort deterministic mode
(`warn_only=True`). `pretrained_backbone: false` selects the original trainer's
random-initialization option, which is intended for smoke tests; the default
main-model experiment keeps pretraining enabled.

## Required prepared inputs

The training configuration starts after the preprocessing and detector-cache
steps described in the existing repository README. For each selected experiment,
`data_dir` must contain:

```text
class_to_idx.json
train_filtered.csv
val.csv
test.csv
```

`cache_dir` must contain `cache_meta.json` and one `<sample_id>.json` detector
record for every sample in those CSV files. The cache must match the selected
vocabulary and use confidence 0.10, NMS IoU 0.50, and detector image size 640.
The original training implementation verifies per-sample cache availability and
sample/source separation. `num_classes` is checked against `class_to_idx.json`;
the original trainer infers its classifier size from that mapping.

`split_dir` identifies the fixed original-image partitions used by the preceding
preprocessing step. Its `train.txt`, `val.txt`, and `test.txt` do not replace the
prepared CSV inputs and are not used to generate a new split by this adapter.
The 153- and 163-vocabulary LS-15 experiments use separate cache and output
directories.

## Commands

Run from the MS-AGAT repository root. First inspect the resolved configuration
and generated command without loading Torch, accessing prepared data, creating
training outputs, or starting training:

```bash
python scripts/train_from_config.py --config configs/msagat_main_train.yaml --dry-run
```

Start the default MIT-67 experiment:

```bash
python scripts/train_from_config.py --config configs/msagat_main_train.yaml
```

Select another main-model experiment from the same configuration:

```bash
python scripts/train_from_config.py --config configs/msagat_main_train.yaml --experiment sun397_153
python scripts/train_from_config.py --config configs/msagat_main_train.yaml --experiment ls15_153
python scripts/train_from_config.py --config configs/msagat_main_train.yaml --experiment ls15_163
```

When invoking the adapter from another directory, pass `--project-root` with the
path to the existing MS-AGAT repository. Update the paths in the YAML before a
real run if the prepared data or caches are stored elsewhere. Use a fresh output
directory for each new run group; existing run outputs are protected.
An existing `resolved_training_config.yaml` also prevents reuse of that output
directory, including after a failed invocation. Choose a fresh output directory
for a new attempt; this adapter does not add optimizer-state resume support.

## Outputs and checkpoint selection

The selected output directory receives `resolved_training_config.yaml`, recording
the configuration used for the new invocation. The original trainer creates
`seed_<seed>/best.pt`, `last.pt`, `history.csv`, `summary.json`,
`test_per_class.csv`, and `test_predictions.csv`, plus `all_seed_summary.json`
at the output root. Its best checkpoint maximizes validation Top-1 and breaks
ties by lower unsmoothed main-classification validation cross-entropy. Each seed's
best checkpoint is used for test evaluation; the reported run standard deviation
uses the sample definition with denominator `n-1`.

The existing `scripts/evaluate.py` can evaluate a saved checkpoint again. For the
default output paths:

```bash
python scripts/evaluate.py --checkpoint runs/mit67_main/seed_42/best.pt --data work/mit67/filtered --cache work/mit67/detections_153 --out runs/mit67_main/recheck_seed42 --device cuda
```

The configuration and launcher support new training runs. Trained checkpoints
and per-crop manual review records from the reported experiments are not included.
Reported experimental summaries are available in the supplementary directory.
