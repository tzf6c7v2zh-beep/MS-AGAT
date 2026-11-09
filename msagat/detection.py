"""Frozen YOLO-World-v2-S detector; class IDs are original vocabulary positions."""
from pathlib import Path

import torch

from .common import sha_vocabulary


def build_detector(weight_path: str, names: list[str]):
    try:
        from ultralytics import YOLOWorld
    except ImportError as exc:
        raise ImportError('Install ultralytics==8.1.20 with YOLOWorld support') from exc
    detector = YOLOWorld(weight_path)
    detector.set_classes(names)
    return detector


def detector_settings(vocab: list[dict], weights='yolov8s-worldv2.pt',
                      conf=.10, iou=.50, imgsz=640, max_det=300):
    return dict(weight_name=Path(weights).name, vocabulary_size=len(vocab),
                vocabulary_sha256=sha_vocabulary(vocab),
                conf=float(conf), nms_iou=float(iou), imgsz=int(imgsz), max_det=int(max_det),
                classwise_nms=True, prompt_template='raw category name (no prefix/suffix)')


def infer_boxes(detector, image: str | Path, device='0', conf=.10, iou=.50,
                imgsz=640, max_det=300):
    """Returns original-image pixel xyxy detections with 0-based prompt IDs."""
    with torch.inference_mode():
        results = detector.predict(source=str(image), device=device, conf=conf,
                                   iou=iou, imgsz=imgsz, max_det=max_det,
                                   agnostic_nms=False, verbose=False)
    if len(results) != 1:
        raise RuntimeError(f'Expected exactly one inference result, got {len(results)}')
    res = results[0]
    h, w = [int(a) for a in res.orig_shape]
    boxes = []
    if res.boxes is not None:
        xyxy = res.boxes.xyxy.detach().cpu().tolist()
        cls = res.boxes.cls.detach().cpu().int().tolist()
        scores = res.boxes.conf.detach().cpu().tolist()
        boxes = [dict(class_id=int(c), confidence=float(s), xyxy=[float(z) for z in b])
                 for c, s, b in zip(cls, scores, xyxy)]
    return dict(image_width=w, image_height=h, boxes=boxes)
