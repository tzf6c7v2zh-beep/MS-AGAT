"""Reproducible file manifests, image loading, metrics and cache conventions."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
FIELDS = ['sample_id', 'source_id', 'relative_path', 'path', 'class_name', 'label', 'split', 'variant']


def sha_id(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:20]


def read_csv(path: str | Path) -> list[dict]:
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['label'] = int(row['label'])
    return rows


def write_csv(path: str | Path, rows: list[dict], fields=FIELDS):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def save_json(path: str | Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str | Path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def seed_everything(seed: int, deterministic: bool = False):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        # EXIF orientation ensures crop coordinates and detector pixels align.
        return ImageOps.exif_transpose(im).convert('RGB')


def to_input_tensor(im: Image.Image):
    # RGB classifier preprocessing: resize to 224×224 and ImageNet normalization.
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])(im)


def visual_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def filter_transform():
    # ResNet-152 semantic filtering preprocessing.
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def vocabulary(root: str | Path, mode: str) -> list[dict]:
    rows = read_json(Path(root) / 'configs' / f'vocabulary_{mode}.json')
    assert [x['embedding_index'] for x in rows] == list(range(len(rows)))
    assert len(rows) in (153, 163)
    return rows


def sha_vocabulary(vocab: list[dict]) -> str:
    data = json.dumps([x['yolo_prompt'] for x in vocab], ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def metrics_from_predictions(y_true, logits, num_classes: int):
    from sklearn.metrics import precision_recall_fscore_support
    yt = np.asarray(y_true, dtype=np.int64)
    lg = np.asarray(logits, dtype=np.float32)
    if len(yt) == 0:
        raise ValueError('Empty evaluation dataset')
    pred = lg.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        yt, pred, labels=np.arange(num_classes), average=None, zero_division=0)
    top = np.argsort(-lg, axis=1)[:, :min(5, num_classes)]
    return {
        'top1': float((pred == yt).mean() * 100),
        'top5': float((top == yt[:, None]).any(axis=1).mean() * 100),
        'macro_recall': float(recall.mean() * 100),
        'macro_f1': float(f1.mean() * 100),
        'per_class': [dict(label=i, precision=float(precision[i]), recall=float(recall[i]),
                           f1=float(f1[i]), support=int(support[i])) for i in range(num_classes)],
        'predicted': pred.tolist(),
    }


def check_unique_records(*splits: list[dict]):
    all_rows = [r for part in splits for r in part]
    ids = [r['sample_id'] for r in all_rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Sample IDs overlap across splits or contain duplicates')
    sources = {}
    for r in all_rows:
        key = r['source_id']
        old = sources.setdefault(key, r['split'])
        if old != r['split']:
            raise ValueError(f'Data leakage: source image {key} in {old} and {r["split"]}')
