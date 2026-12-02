#!/usr/bin/env python3
"""Train complete MS-AGAT only (no ablations or robustness experiments)."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import (check_unique_records, read_csv, read_json, save_json,
                           seed_everything, sha_vocabulary, vocabulary)
from msagat.dataset import SceneDataset
from msagat.engine import evaluate_model, export_metrics, make_loader, run_train_epoch
from msagat.model import MSAGAT


def checkpoint_payload(model, args, seed, epoch, classes, vocab_rows, val_metrics):
    # Checkpoint includes the class index mapping.
    return dict(model_state=model.state_dict(), num_classes=len(classes),
                vocab_size=len(vocab_rows), vocab=vocab_rows, class_to_idx=classes,
                training_seed=seed, epoch=epoch,
                model_config=dict(pool_profile=args.pool_profile, kmax=150,
                                  parameter_count=sum(p.numel() for p in model.parameters())),
                training_config=dict(batch_size=args.batch_size, epochs=args.epochs,
                                     pool_profile=args.pool_profile,
                                     lr=args.lr, weight_decay=args.weight_decay,
                                     patience=args.patience, label_smoothing=.1, validation_loss='main_unsmoothed_cross_entropy',
                                     scheduler='CosineAnnealingWarmRestarts T_0=10 T_mult=2 eta_min=1e-6',
                                     pretrained_resnet50='random_init (smoke test)' if args.no_pretrained else 'IMAGENET1K_V1',
                                     image_transform='Resize(224,224) ImageNet Normalize',
                                     data=str(args.data.resolve()), cache=str(args.cache.resolve())),
                val_metrics={k: v for k, v in val_metrics.items()
                             if k in ('loss', 'top1', 'top5', 'macro_recall', 'macro_f1')})


def train_seed(args, seed, classes, vocab_rows, datasets, device):
    seed_everything(seed, deterministic=args.deterministic)
    run_dir = args.out / f'seed_{seed}'
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite an existing run: {run_dir}')
    run_dir.mkdir(parents=True, exist_ok=True)
    model = MSAGAT(num_classes=len(classes), vocab_size=len(vocab_rows),
                   pretrained=not args.no_pretrained, pool_profile=args.pool_profile).to(device)
    print(f'[{seed}] model profile={args.pool_profile}; parameters={sum(p.numel() for p in model.parameters()):,}')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2, eta_min=1e-6)
    train_loader = make_loader(datasets['train'], args.batch_size, True, args.workers, seed)
    val_loader = make_loader(datasets['val'], args.batch_size, False, args.workers, seed)
    best_acc, best_loss, wait = float('-inf'), float('inf'), 0
    best_epoch = None
    history = []
    for epoch in range(args.epochs):
        tr = run_train_epoch(model, train_loader, opt, scheduler, epoch, device)
        va = evaluate_model(model, val_loader, device, len(classes))
        record = dict(epoch=epoch + 1, train_loss=tr['loss'], train_main_ce=tr['main_ce'],
                      train_aux_ce=tr['aux_ce'], train_contrast=tr['contrast'],
                      val_loss=va['loss'], val_top1=va['top1'], val_top5=va['top5'],
                      val_macro_recall=va['macro_recall'], val_macro_f1=va['macro_f1'],
                      lr=opt.param_groups[0]['lr'])
        history.append(record)
        # Paper does not specify selection monitor: use highest validation Top-1,
        # tie-breaking by lower validation loss, never by test performance.
        improved = (va['top1'] > best_acc + 1e-10 or
                    (abs(va['top1'] - best_acc) <= 1e-10 and va['loss'] < best_loss - 1e-10))
        if improved:
            best_acc, best_loss = va['top1'], va['loss']
            wait, best_epoch = 0, epoch + 1
            torch.save(checkpoint_payload(model, args, seed, epoch + 1, classes, vocab_rows, va),
                       run_dir / 'best.pt')
        else:
            wait += 1
        print(f'[{seed}] epoch {epoch+1}/{args.epochs}, '
              f'train_loss={tr["loss"]:.4f}, val_top1={va["top1"]:.2f}%, '
              f'best={best_acc:.2f}% (epoch {best_epoch}), patience={wait}/{args.patience}')
        with (run_dir / 'history.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        # Train stage is fully resumable at checkpoint granularity only in principle;
        # this 'last.pt' is model-only, NOT a full optimizer resume snapshot.
        torch.save(checkpoint_payload(model, args, seed, epoch + 1, classes, vocab_rows, va),
                   run_dir / 'last.pt')
        if wait >= args.patience:
            print(f'[{seed}] Early stopping at epoch {epoch+1}')
            break
    del model, opt, scheduler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    model = MSAGAT(num_classes=len(classes), vocab_size=len(vocab_rows),
                   pretrained=False, pool_profile=ckpt.get('model_config', {}).get('pool_profile', 'minimal')).to(device)
    model.load_state_dict(ckpt['model_state'])
    test_loader = make_loader(datasets['test'], args.batch_size, False, args.workers, seed)
    result = evaluate_model(model, test_loader, device, len(classes))
    i2c = {v: k for k, v in classes.items()}
    export_metrics(run_dir, result, i2c)
    meta = dict(seed=seed, best_epoch=best_epoch, val_top1=best_acc,
                test_metrics={k: result[k] for k in ('loss','top1','top5','macro_recall','macro_f1')})
    save_json(run_dir / 'summary.json', meta)
    print(f'[{seed}] TEST Top-1={result["top1"]:.2f}% Top-5={result["top5"]:.2f}% '
          f'Macro-Recall={result["macro_recall"]:.2f}% Macro-F1={result["macro_f1"]:.2f}%')
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True, help='Filtered train/val/test manifests')
    ap.add_argument('--cache', type=Path, required=True, help='Frozen detector cache directory')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--vocab', choices=['153', '163'], default='153')
    ap.add_argument('--pool-profile', choices=['near_paper', 'minimal'], default='near_paper',
                    help='near_paper: ~29.463M for MIT-67; minimal: original 28.100M')
    ap.add_argument('--seeds', default='42,123,456,789,2021')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--deterministic', action='store_true', help='May slow GPU training')
    ap.add_argument('--no-pretrained', action='store_true',
                    help='For smoke tests only; paper uses ImageNet pretraining')
    args = ap.parse_args()
    if args.batch_size < 2:
        raise ValueError('batch_size must be >=2 because CNN projection has BatchNorm1d')
    args.out.mkdir(parents=True, exist_ok=True)
    classes = read_json(args.data / 'class_to_idx.json')
    vocab_rows = vocabulary(PROJECT, args.vocab)
    meta = read_json(args.cache / 'cache_meta.json')
    if meta['vocabulary_sha256'] != sha_vocabulary(vocab_rows) or meta['vocabulary_size'] != len(vocab_rows):
        raise ValueError('Cache vocabulary does not match classifier embedding indices')
    if meta['conf'] != .10 or meta['nms_iou'] != .50 or meta['imgsz'] != 640:
        raise ValueError('This is the core paper training setup: cache must use conf=.10, IoU=.50, imgsz=640')
    all_rows = [read_csv(args.data / f'{part}.csv') for part in ('train_filtered', 'val', 'test')]
    check_unique_records(*all_rows)
    if any(int(r['label']) not in set(classes.values()) for rs in all_rows for r in rs):
        raise ValueError('A manifest label is absent from class_to_idx.json')
    datasets = {key: SceneDataset(args.data / f'{part}.csv', args.cache)
                for key, part in (('train','train_filtered'),('val','val'),('test','test'))}
    device = torch.device(args.device)
    all_seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError('Duplicate training seeds')
    entries = [train_seed(args, seed, classes, vocab_rows, datasets, device) for seed in all_seeds]
    summary = dict(seeds=all_seeds, results=entries, five_seed_summary={})
    for field in ('top1', 'top5', 'macro_recall', 'macro_f1'):
        xs = [e['test_metrics'][field] for e in entries]
        summary['five_seed_summary'][field] = dict(mean=statistics.mean(xs),
                                                    std_sample=statistics.stdev(xs) if len(xs) > 1 else None)
    save_json(args.out / 'all_seed_summary.json', summary)
    print(json.dumps(summary['five_seed_summary'], indent=2))
    print('NOTE: these are newly measured values; the paper numbers are not hard-coded.')


if __name__ == '__main__':
    main()
