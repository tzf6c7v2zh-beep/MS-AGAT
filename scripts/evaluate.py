#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the held-out test set (frozen cache)."""
import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import read_json, sha_vocabulary
from msagat.dataset import SceneDataset
from msagat.engine import evaluate_model, export_metrics, make_loader
from msagat.model import MSAGAT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if read_json(args.data / 'class_to_idx.json') != ckpt['class_to_idx']:
        raise ValueError('Checkpoint classification label mapping differs from data')
    if read_json(args.cache / 'cache_meta.json')['vocabulary_sha256'] != sha_vocabulary(ckpt['vocab']):
        raise ValueError('Wrong vocabulary for detection cache')
    net = MSAGAT(ckpt['num_classes'], ckpt['vocab_size'], pretrained=False,
                  pool_profile=ckpt.get('model_config', {}).get('pool_profile', 'minimal')).to(args.device)
    net.load_state_dict(ckpt['model_state'])
    dataset = SceneDataset(args.data / 'test.csv', args.cache)
    loader = make_loader(dataset, args.batch_size, False, args.workers)
    result = evaluate_model(net, loader, torch.device(args.device), ckpt['num_classes'])
    inv = {v: k for k, v in ckpt['class_to_idx'].items()}
    export_metrics(args.out, result, inv)
    simple = {k: result[k] for k in ('loss', 'top1', 'top5', 'macro_recall', 'macro_f1')}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'metrics.json').write_text(json.dumps(simple, indent=2), encoding='utf-8')
    print(json.dumps(simple, indent=2))


if __name__ == '__main__':
    main()
