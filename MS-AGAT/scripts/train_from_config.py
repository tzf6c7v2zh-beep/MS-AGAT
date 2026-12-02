#!/usr/bin/env python3
"""Validate a main-model YAML configuration and call the existing train.py.

Python 3.10+ and PyYAML are sufficient for --dry-run; Torch is never imported
by this adapter. Relative configuration/data paths use --project-root.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML is required; install the repository requirements first.")


# Supported behavior of the main-model training implementation.
# Sources: scripts/train.py, msagat/{model,engine,common,dataset}.py.
IMPLEMENTATION_FIXED = {
    "optimizer": "AdamW",
    "scheduler": {
        "name": "CosineAnnealingWarmRestarts", "T_0": 10, "T_mult": 2,
        "eta_min": 0.000001, "step_unit": "mini_batch_fractional_epoch",
    },
    "gradient_clip_norm": 1.0,
    "loss": {
        "main_label_smoothing": 0.1, "auxiliary_label_smoothing": 0.0,
        "auxiliary_weight": 0.4, "contrastive_weight": 0.05,
        "contrastive_temperature": 0.1, "contrastive_direction": "CNN_to_GNN",
        "contrastive_anchor_reduction": "sum",
        "contrastive_positive_rule": "same_class_including_same_image",
    },
    "input": {
        "size": [224, 224], "interpolation": "bilinear",
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "online_random_augmentation": False,
    },
    "backbone": {"name": "ResNet50", "pretrained_weights_when_enabled": "IMAGENET1K_V1"},
    "graph": {
        "category_embedding_dim": 64, "node_feature_dim": 71, "hidden_dim": 512,
        "max_non_self_edges": 150, "sparsity_factors": [1, 2, 4],
        "attention_heads": 8, "channels_per_head": 64,
        "directed": True, "self_loops": True,
        "pooling_readouts": ["attention", "mean", "max"],
        "pooling_fusion": "equal_mean",
        "pool_profiles": {"near_paper": [512, 1024, 880, 1], "minimal": [512, 128, 1]},
    },
    "selection": {
        "primary_metric": "validation_top1", "primary_mode": "max",
        "tie_breaker": "validation_unsmoothed_main_cross_entropy",
        "tie_breaker_mode": "min", "comparison_tolerance": 0.0000000001,
    },
    "dataloader": {
        "train_shuffle": True, "evaluation_shuffle": False,
        "drop_last_rule": "train_only_when_remainder_equals_one",
        "pin_memory_rule": "torch_cuda_is_available",
    },
    "evaluation": {
        "checkpoint": "best.pt", "metrics": ["top1", "top5", "macro_recall", "macro_f1"],
        "macro_class_weighting": "uniform", "run_mean": "arithmetic", "sample_std_ddof": 1,
    },
    "cache": {"conf": 0.1, "nms_iou": 0.5, "imgsz": 640},
}
DATASET_CLASSES = {"MIT67": 67, "SUN397": 397, "LS15": 15}
PATH_FIELDS = ("split_dir", "data_dir", "cache_dir", "output_dir")


class StrictLoader(yaml.SafeLoader):
    """Reject duplicate or non-string keys instead of accepting silent overrides."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError(f"YAML mapping keys must be strings ({key_node.start_mark})")
            if key in result:
                raise ValueError(f"Duplicate YAML key {key!r} ({key_node.start_mark})")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def mapping(value, name, keys=None):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    if keys is not None:
        missing, unknown = set(keys) - value.keys(), value.keys() - set(keys)
        if missing or unknown:
            raise ValueError(f"{name}: missing fields {sorted(missing)}; unknown fields {sorted(unknown)}")
    return value


def string(value, name):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be a non-empty string without NUL characters")
    return value


def integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be an integer {bounds}; booleans are not integers here")
    return value


def number(value, name, positive=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be a finite {'positive' if positive else 'non-negative'} number")
    return value


def boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a YAML boolean (true or false)")


def check_fixed(value, expected, name="implementation_fixed"):
    if isinstance(expected, dict):
        mapping(value, name, expected)
        for key, item in expected.items():
            check_fixed(value[key], item, f"{name}.{key}")
    elif isinstance(expected, list):
        if not isinstance(value, list) or len(value) != len(expected):
            raise ValueError(f"{name} is fixed in the implementation; expected {expected!r}")
        for index, item in enumerate(expected):
            check_fixed(value[index], item, f"{name}[{index}]")
    else:
        same_type = type(value) is type(expected)
        if type(expected) is float:
            same_type = type(value) in (int, float)
        if not same_type or value != expected:
            raise ValueError(
                f"{name} is fixed in the implementation; expected {expected!r}. "
                "Changing YAML alone cannot change this behavior."
            )


def validate_config(config):
    mapping(config, "config", {
        "schema_version", "default_experiment", "metadata", "model", "training",
        "experiments", "implementation_fixed",
    })
    integer(config["schema_version"], "schema_version", 1, 1)
    mapping(config["metadata"], "metadata")  # Descriptive only; never mapped to CLI.
    model = mapping(config["model"], "model", {"pool_profile", "pretrained_backbone"})
    profile = string(model["pool_profile"], "model.pool_profile")
    if profile not in IMPLEMENTATION_FIXED["graph"]["pool_profiles"]:
        raise ValueError("model.pool_profile must be near_paper or minimal")
    boolean(model["pretrained_backbone"], "model.pretrained_backbone")
    training = mapping(config["training"], "training", {
        "seeds", "epochs", "batch_size", "lr", "weight_decay", "patience",
        "workers", "device", "deterministic",
    })
    seeds = training["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("training.seeds must be a non-empty list of integers")
    for index, seed in enumerate(seeds):
        integer(seed, f"training.seeds[{index}]", 0, 2**32 - 1)
    if len(set(seeds)) != len(seeds):
        raise ValueError("training.seeds must not contain duplicates")
    for key, minimum in (("epochs", 1), ("batch_size", 2), ("patience", 1), ("workers", 0)):
        integer(training[key], f"training.{key}", minimum)
    number(training["lr"], "training.lr", positive=True)
    number(training["weight_decay"], "training.weight_decay")
    boolean(training["deterministic"], "training.deterministic")
    device = string(training["device"], "training.device")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?|mps", device):
        raise ValueError("training.device must be cpu, cuda, cuda:<index>, or mps; auto is unsupported")
    experiments = mapping(config["experiments"], "experiments")
    if not experiments:
        raise ValueError("experiments must not be empty")
    for name, experiment in experiments.items():
        string(name, "experiment name")
        label = f"experiments.{name}"
        mapping(experiment, label, {"dataset", "num_classes", "vocab", *PATH_FIELDS})
        dataset = string(experiment["dataset"], f"{label}.dataset")
        integer(experiment["num_classes"], f"{label}.num_classes", 1)
        if dataset not in DATASET_CLASSES or experiment["num_classes"] != DATASET_CLASSES[dataset]:
            raise ValueError(f"{label}: supported dataset/class counts are {DATASET_CLASSES}")
        integer(experiment["vocab"], f"{label}.vocab", 153, 163)
        if experiment["vocab"] not in (153, 163):
            raise ValueError(f"{label}.vocab must be the integer 153 or 163")
        for key in PATH_FIELDS:
            string(experiment[key], f"{label}.{key}")
    default = string(config["default_experiment"], "default_experiment")
    if default not in experiments:
        raise ValueError(f"default_experiment {default!r} is absent from experiments")
    check_fixed(config["implementation_fixed"], IMPLEMENTATION_FIXED)


def resolve_path(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def make_command(root, config, experiment):
    training = config["training"]
    command = [sys.executable, str(root / "scripts" / "train.py")]
    for option, key in (("data", "data_dir"), ("cache", "cache_dir"), ("out", "output_dir")):
        command.extend([f"--{option}", experiment[key]])
    command.extend(["--vocab", str(experiment["vocab"]),
                    "--pool-profile", config["model"]["pool_profile"],
                    "--seeds", ",".join(map(str, training["seeds"]))])
    for key in ("epochs", "batch_size", "workers", "lr", "weight_decay", "patience", "device"):
        command.extend(["--" + key.replace("_", "-"), str(training[key])])
    if training["deterministic"]:
        command.append("--deterministic")
    if not config["model"]["pretrained_backbone"]:
        command.append("--no-pretrained")
    return command


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def preflight(root, config, experiment):
    trainer = root / "scripts" / "train.py"
    data, cache, output = (Path(experiment[key]) for key in ("data_dir", "cache_dir", "output_dir"))
    for path in [trainer, *(data / name for name in (
        "train_filtered.csv", "val.csv", "test.csv", "class_to_idx.json")), cache / "cache_meta.json"]:
        if not path.is_file():
            raise ValueError(f"Required file is missing: {path}")
    if not cache.is_dir():
        raise ValueError(f"Cache directory is missing: {cache}")
    classes = mapping(read_json(data / "class_to_idx.json"), "class_to_idx.json")
    if len(classes) != experiment["num_classes"]:
        raise ValueError("class_to_idx.json class count does not match the selected experiment")
    if any(type(value) is not int for value in classes.values()) or sorted(classes.values()) != list(range(len(classes))):
        raise ValueError("class_to_idx.json indices must be unique integers from 0 to num_classes - 1")
    vocab_path = root / "configs" / f"vocabulary_{experiment['vocab']}.json"
    rows = read_json(vocab_path)
    if not isinstance(rows, list) or len(rows) != experiment["vocab"]:
        raise ValueError(f"Vocabulary size is invalid: {vocab_path}")
    prompts = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("embedding_index")) is not int or row["embedding_index"] != index:
            raise ValueError(f"Vocabulary embedding_index must be ordered 0..N-1: {vocab_path}")
        prompts.append(string(row.get("yolo_prompt"), f"vocabulary[{index}].yolo_prompt"))
    # Exactly matches msagat.common.sha_vocabulary without importing Torch.
    digest = hashlib.sha256(json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    meta = mapping(read_json(cache / "cache_meta.json"), "cache_meta.json")
    if type(meta.get("vocabulary_size")) is not int or meta["vocabulary_size"] != len(rows) or meta.get("vocabulary_sha256") != digest:
        raise ValueError("Cache vocabulary size/hash does not match the selected vocabulary")
    for key, expected in IMPLEMENTATION_FIXED["cache"].items():
        check_fixed(meta.get(key), expected, f"cache_meta.json.{key}")
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path is not a directory: {output}")
    for seed in config["training"]["seeds"]:
        run = output / f"seed_{seed}"
        if run.exists() and (not run.is_dir() or any(run.iterdir())):
            raise ValueError(f"Refusing to overwrite existing seed output: {run}")
    for name in ("resolved_training_config.yaml", "all_seed_summary.json"):
        if (output / name).exists():
            raise ValueError(f"Refusing to overwrite {output / name}; use a fresh output directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/msagat_main_train.yaml"))
    parser.add_argument("--experiment", help="Experiment key; overrides default_experiment")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the command; do not inspect data or train")
    args = parser.parse_args()
    try:
        root = args.project_root.expanduser().resolve()
        config_path = resolve_path(root, args.config)
        with config_path.open(encoding="utf-8-sig") as stream:
            config = yaml.load(stream, Loader=StrictLoader)
        validate_config(config)
        selected = args.experiment if args.experiment is not None else config["default_experiment"]
        if selected not in config["experiments"]:
            raise ValueError(f"Unknown experiment {selected!r}; choose from {list(config['experiments'])}")
        experiment = copy.deepcopy(config["experiments"][selected])
        for key in PATH_FIELDS:
            experiment[key] = str(resolve_path(root, experiment[key]))
        command = make_command(root, config, experiment)
        print(f"Configuration: {config_path}\nExperiment: {selected}\nWorking directory: {root}")
        print("Command: " + shlex.join(command), flush=True)
        if args.dry_run:
            print("Dry run: configuration validated; no data checks, output creation, or training performed.")
            return 0
        preflight(root, config, experiment)
        resolved = copy.deepcopy(config)
        resolved["default_experiment"] = selected
        resolved["experiments"] = {selected: experiment}
        resolved["metadata"]["resolved_invocation"] = {
            "scope": "configuration_for_this_invocation",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_config": str(config_path), "project_root": str(root), "command_argv": command,
        }
        output = Path(experiment["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        # Exclusive creation preserves a previous invocation even if training failed.
        with (output / "resolved_training_config.yaml").open("x", encoding="utf-8") as stream:
            stream.write("# Resolved configuration for this training invocation.\n")
            yaml.safe_dump(resolved, stream, sort_keys=False, allow_unicode=True)
        subprocess.run(command, cwd=root, check=True)
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"Training process failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 1
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
