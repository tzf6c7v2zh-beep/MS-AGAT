#!/usr/bin/env python3
"""ResNet152 semantic filter, Equations 22-25; original training images all retained."""
from __future__ import annotations

import argparse
import json
import hashlib
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import (check_unique_records, filter_transform, load_rgb,
                           read_csv, save_json, seed_everything, sha_id, write_csv)

CORNERS = ('tl', 'tr', 'bl', 'br')


def crop_box(width: int, height: int, corner: str):
    cw, ch = max(1, int(round(width * 0.7))), max(1, int(round(height * 0.7)))
    x0 = 0 if corner in ('tl', 'bl') else width - cw
    y0 = 0 if corner in ('tl', 'tr') else height - ch
    return x0, y0, x0 + cw, y0 + ch


class OriginalFeatures(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = filter_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.transform(load_rgb(self.rows[i]['path'])), i


class CandidateCrops(Dataset):
    def __init__(self, rows, reviewed=None):
        self.rows = rows
        self.reviewed = reviewed
        self.indices = list(range(len(rows) * 4)) if reviewed is None else sorted(reviewed)
        self.transform = filter_transform()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        i = self.indices[i]
        if self.reviewed is not None:
            return self.transform(load_rgb(self.reviewed[i])), i
        r, corner = self.rows[i // 4], CORNERS[i % 4]
        im = load_rgb(r['path'])
        cr = im.crop(crop_box(*im.size, corner))
        return self.transform(cr), i


def loader(dataset, args):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available())


def make_encoder(device):
    from torchvision.models import resnet152, ResNet152_Weights
    net = resnet152(weights=ResNet152_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    return net.to(device).eval()


@torch.inference_mode()
def get_class_reference(train, net, args, device):
    sums = defaultdict(lambda: np.zeros(2048, dtype=np.float64))
    counts = defaultdict(int)
    dataloader = loader(OriginalFeatures(train), args)
    for batch, ix in tqdm(dataloader, desc='ResNet152 pass 1/3 (class means)'):
        z = net(batch.to(device)).float().cpu().numpy()
        for vec, i in zip(z, ix.tolist()):
            lbl = train[i]['label']
            sums[lbl] += vec.astype(np.float64)
            counts[lbl] += 1
    means = {lbl: sums[lbl] / counts[lbl] for lbl in counts}
    norm_means = {lbl: vec / max(1e-12, np.linalg.norm(vec)) for lbl, vec in means.items()}
    sums_similarity = defaultdict(float)
    for batch, ix in tqdm(dataloader, desc='ResNet152 pass 2/3 (class thresholds)'):
        z = net(batch.to(device)).float().cpu().numpy().astype(np.float64)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        for vec, i in zip(z, ix.tolist()):
            lbl = train[i]['label']
            sums_similarity[lbl] += float(vec @ norm_means[lbl])
    thresholds = {lbl: sums_similarity[lbl] / counts[lbl] for lbl in counts}
    return norm_means, thresholds, counts


@torch.inference_mode()
def run_filter(train, means, thresholds, net, args, device):
    results = []
    accepted = defaultdict(int)
    rejected = defaultdict(int)
    for batch, ixs in tqdm(loader(CandidateCrops(train, getattr(args, 'reviewed', None)), args), desc='ResNet152 pass 3/3 (filter crops)'):
        z = net(batch.to(device)).float().cpu().numpy().astype(np.float64)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        for vec, ix in zip(z, ixs.tolist()):
            r, corner = train[ix // 4], CORNERS[ix % 4]
            lbl = r['label']
            cosine = float(vec @ means[lbl])
            if not (cosine > thresholds[lbl]):  # Eq.25 strict positive margin
                rejected[lbl] += 1
                continue
            accepted[lbl] += 1
            reviewed = getattr(args, 'reviewed', None)
            suffix = '.png' if reviewed is not None else '.jpg'
            dst = args.out / 'accepted_crops' / r['class_name'] / f"{r['source_id']}_{corner}{suffix}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                if reviewed is not None:
                    shutil.copyfile(reviewed[ix], dst)
                else:
                    im = load_rgb(r['path'])
                    im.crop(crop_box(*im.size, corner)).save(dst, quality=95, subsampling=0)
            item = dict(r)
            item.update(sample_id=sha_id(r['source_id'] + ':' + corner), path=str(dst.resolve()),
                        relative_path=r['relative_path'] + f'::{corner}', variant=corner, split='train')
            results.append(item)
    return results, dict(accepted), dict(rejected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--splits', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--quality-review', type=Path, required=True, help='Completed screen_crops.py review.csv')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Use a new/empty filtered output directory')
    seed_everything(args.seed)
    train = read_csv(args.splits / 'train.csv')
    val = read_csv(args.splits / 'val.csv')
    test = read_csv(args.splits / 'test.csv')
    check_unique_records(train, val, test)
    from msagat.quality import read_review
    args.reviewed = read_review(args.quality_review, train)
    net = make_encoder(torch.device(args.device))
    means, thresholds, counts = get_class_reference(train, net, args, torch.device(args.device))
    crops, accepted, rejected = run_filter(train, means, thresholds, net, args, torch.device(args.device))
    combined = sorted(train + crops, key=lambda r: (r['label'], r['relative_path']))
    check_unique_records(combined, val, test)
    write_csv(args.out / 'train_filtered.csv', combined)
    write_csv(args.out / 'val.csv', val)
    write_csv(args.out / 'test.csv', test)
    save_json(args.out / 'class_to_idx.json', json.loads((args.splits / 'class_to_idx.json').read_text(encoding='utf-8')))
    save_json(args.out / 'filter_report.json', {
        'paper_formulas': 'Eq. 22-25: f=ResNet152; mu=mean(original class features); '
                          't=mean cosine(original, mu); keep crop iff cosine(crop,mu)>t',
        'pretrained_weights': 'torchvision ResNet152 IMAGENET1K_V1',
        'resize': 'shortest side 256 -> center crop 224; ImageNet mean/std',
        'crop': 'four 0.7Wx0.7H corner crops',
        'originals_retained': len(train), 'candidates': len(train) * 4,
        'quality_removed': len(train) * 4 - len(args.reviewed),
        'semantic_candidates': len(args.reviewed),
        'quality_review_sha256': hashlib.sha256(args.quality_review.read_bytes()).hexdigest(),
        'retained_crops': len(crops), 'filtered_train_total': len(combined),
        'per_class': {str(c): {'originals': n, 'threshold': thresholds[c],
                               'kept': accepted.get(c, 0), 'rejected': rejected.get(c, 0)}
                      for c, n in counts.items()},
    })
    print(f'Original train={len(train)}, filtered crops={len(crops)}, final train={len(combined)}')
    print(f'Val unchanged={len(val)}, Test unchanged={len(test)}')


if __name__ == '__main__':
    main()
