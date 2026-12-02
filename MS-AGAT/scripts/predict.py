#!/usr/bin/env python3
"""Predict scene class from ONE new RGB image with live frozen YOLO-World detection."""
import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import load_rgb, visual_transform
from msagat.detection import build_detector, infer_boxes
from msagat.model import MSAGAT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--weights', default='yolov8s-worldv2.pt')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--topk', type=int, default=5)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = MSAGAT(ckpt['num_classes'], ckpt['vocab_size'], pretrained=False,
                  pool_profile=ckpt.get('model_config', {}).get('pool_profile', 'minimal')).to(args.device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    detector = build_detector(args.weights, [x['yolo_prompt'] for x in ckpt['vocab']])
    ul_device = '0' if args.device.startswith('cuda') else 'cpu'
    det = infer_boxes(detector, args.image, device=ul_device, conf=.10, iou=.50, imgsz=640)
    inp = visual_transform()(load_rgb(args.image)).unsqueeze(0).to(args.device)
    with torch.inference_mode():
        prob = torch.softmax(model(inp, [det])['logits'], dim=-1).squeeze(0)
        scores, ids = torch.topk(prob, min(args.topk, ckpt['num_classes']))
    class_by_id = {i: s for s, i in ckpt['class_to_idx'].items()}
    result = dict(image=str(args.image), detections=len(det['boxes']),
                  predictions=[{'scene_label': class_by_id[int(i)], 'probability': float(score)}
                               for i, score in zip(ids, scores)])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
