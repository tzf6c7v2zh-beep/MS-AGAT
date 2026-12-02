#!/usr/bin/env python3
"""Run frozen detector once on the EXACT filtered-train + val + test image set."""
import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import check_unique_records, read_csv, read_json, save_json, vocabulary
from msagat.detection import build_detector, detector_settings, infer_boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True, help='Directory containing train_filtered/val/test CSV')
    ap.add_argument('--out', type=Path, required=True, help='A separate directory for each vocabulary/settings')
    ap.add_argument('--vocab', choices=['153', '163'], default='153')
    ap.add_argument('--weights', default='yolov8s-worldv2.pt')
    ap.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--conf', type=float, default=.10)
    ap.add_argument('--iou', type=float, default=.50)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--max-det', type=int, default=300)
    args = ap.parse_args()

    v = vocabulary(PROJECT, args.vocab)
    meta = detector_settings(v, args.weights, args.conf, args.iou, args.imgsz, args.max_det)
    args.out.mkdir(parents=True, exist_ok=True)
    meta_file = args.out / 'cache_meta.json'
    if meta_file.exists():
        old = read_json(meta_file)
        if meta != old:
            raise ValueError('Detection cache settings mismatch. Use a NEW --out directory. '
                             f'Existing: {old}, requested: {meta}')
    else:
        if list(args.out.glob('*.json')):
            raise RuntimeError('Cache dir contains JSON files but no valid cache_meta.json')
        save_json(meta_file, meta)

    parts = [read_csv(args.data / f'{name}.csv') for name in ('train_filtered', 'val', 'test')]
    check_unique_records(*parts)
    rows = [r for part in parts for r in part]
    missing = [r for r in rows if not (args.out / f"{r['sample_id']}.json").exists()]
    print(f'Vocabulary={len(v)}; total={len(rows)}; uncached={len(missing)}')
    if not missing:
        return
    detector = build_detector(args.weights, [x['yolo_prompt'] for x in v])
    for r in tqdm(missing, desc='Frozen YOLO-World detections'):
        det = infer_boxes(detector, r['path'], device=args.device, conf=args.conf,
                          iou=args.iou, imgsz=args.imgsz, max_det=args.max_det)
        if any(x['class_id'] not in range(len(v)) for x in det['boxes']):
            raise ValueError('YOLO-World output class outside vocabulary; prompt mapping corrupted')
        det.update(sample_id=r['sample_id'], image_path=r['path'])
        save_json(args.out / f"{r['sample_id']}.json", det)


if __name__ == '__main__':
    main()
