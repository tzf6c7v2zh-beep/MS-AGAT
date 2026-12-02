"""Training and evaluation operations shared by train/evaluate scripts."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import metrics_from_predictions
from .dataset import scene_collate
from .model import full_loss


def make_loader(dataset, batch_size=16, shuffle=False, workers=4, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      collate_fn=scene_collate, generator=generator,
                      drop_last=(shuffle and len(dataset) % batch_size == 1))


def run_train_epoch(model, loader, optimizer, scheduler, epoch, device):
    model.train()
    aggregate = dict(loss=0., main_ce=0., aux_ce=0., contrast=0.)
    count = 0
    for step, batch in enumerate(tqdm(loader, desc=f'Train epoch {epoch+1}', leave=False)):
        x = batch['images'].to(device, non_blocking=True)
        y = batch['labels'].to(device, non_blocking=True)
        if len(y) == 1:
            # BatchNorm1d requires >1 samples in training mode.
            raise RuntimeError('A singleton training batch is unsupported; increase dataset or reduce batch size')
        optimizer.zero_grad(set_to_none=True)
        out = model(x, batch['detections'])
        loss, pieces = full_loss(out, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite training loss at epoch={epoch} step={step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step(epoch + (step + 1) / len(loader))  # fractional SGDR stepping
        aggregate['loss'] += loss.item()
        for key in pieces:
            aggregate[key] += pieces[key].item()
        count += 1
    if not count:
        raise RuntimeError('No usable training batches')
    return {k: v / count for k, v in aggregate.items()}


@torch.inference_mode()
def evaluate_model(model, loader, device, num_classes):
    model.eval()
    y_true, logits, sample_ids = [], [], []
    loss_sum = 0.0
    for batch in tqdm(loader, desc='Evaluate', leave=False):
        x = batch['images'].to(device, non_blocking=True)
        y = batch['labels'].to(device, non_blocking=True)
        out = model(x, batch['detections'])
        # Unsmoothed main classification CE, independent of batch composition.
        loss_sum += torch.nn.functional.cross_entropy(out['logits'], y, reduction='sum').item()
        y_true.extend(y.detach().cpu().tolist())
        logits.extend(out['logits'].detach().cpu().float().tolist())
        sample_ids.extend(batch['sample_ids'])
    result = metrics_from_predictions(y_true, logits, num_classes)
    result['loss'] = loss_sum / len(y_true)
    result['sample_ids'] = sample_ids
    result['actual'] = y_true
    result['logits'] = logits
    return result


def export_metrics(out_dir, metrics, index_to_class, prefix='test'):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in metrics['per_class']:
        v = dict(entry)
        v['class_name'] = index_to_class[v['label']]
        rows.append(v)
    with (out_dir / f'{prefix}_per_class.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['label', 'class_name', 'precision', 'recall', 'f1', 'support'])
        w.writeheader()
        w.writerows(rows)
    with (out_dir / f'{prefix}_predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'actual_label', 'actual_class', 'predicted_label', 'predicted_class'])
        for sid, y, pred in zip(metrics['sample_ids'], metrics['actual'], metrics['predicted']):
            w.writerow([sid, y, index_to_class[y], pred, index_to_class[pred]])
