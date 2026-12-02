"""Image and cached detection data loading; graphs rebuilt online by the model."""
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .common import load_rgb, read_csv, read_json, visual_transform


class SceneDataset(Dataset):
    def __init__(self, csv_file: str | Path, cache_dir: str | Path):
        self.rows = read_csv(csv_file)
        self.cache_dir = Path(cache_dir)
        self.transform = visual_transform()
        missing = [r['sample_id'] for r in self.rows
                   if not (self.cache_dir / f"{r['sample_id']}.json").is_file()]
        if missing:
            raise FileNotFoundError(f'Missing {len(missing)} frozen detector caches, '
                                    f'first={missing[0]}. Run cache_detections.py first.')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        img = self.transform(load_rgb(r['path']))
        det = read_json(self.cache_dir / f"{r['sample_id']}.json")
        if det.get('sample_id') != r['sample_id']:
            raise ValueError(f'Detection cache does not match sample {r["sample_id"]}')
        return img, int(r['label']), det, r['sample_id']


def scene_collate(samples):
    images, labels, dets, ids = zip(*samples)
    return dict(images=torch.stack(images), labels=torch.tensor(labels, dtype=torch.long),
                detections=list(dets), sample_ids=list(ids))
