import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
import sys
import torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from msagat.quality import read_review, decode_error, CORNERS
from msagat.engine import evaluate_model
from augment_filter import CandidateCrops


class ReleaseTests(unittest.TestCase):
    def test_quality_review_enforced_and_used(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train = [dict(source_id='src', path='unused')]
            rows = []
            for corner in CORNERS:
                p = root / (corner + '.png')
                Image.new('RGB', (32, 32), 'red').save(p)
                rows.append(dict(source_id='src', corner=corner, crop_path=p.name,
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(), decision='keep', reason=''))
            review = root / 'review.csv'
            def write():
                with review.open('w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
            rows[0]['decision'] = 'pending'; write()
            with self.assertRaisesRegex(ValueError, 'Unreviewed'): read_review(review, train)
            rows[0]['decision'] = 'drop'; write()
            with self.assertRaisesRegex(ValueError, 'reason'): read_review(review, train)
            rows[0]['reason'] = 'confirmed empty content'; write()
            kept = read_review(review, train)
            self.assertEqual(set(kept), {1, 2, 3})
            ds = CandidateCrops(train, kept)
            self.assertEqual(len(ds), 3)
            self.assertEqual(ds[0][1], 1)
            Image.new('RGB', (32, 32), 'blue').save(root / 'tr.png')
            with self.assertRaisesRegex(ValueError, 'changed'): read_review(review, train)

    def test_corrupt_crop_detected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'broken.png'; p.write_bytes(b'not an image')
            self.assertTrue(decode_error(p))

    def test_validation_ce_independent_of_batching(self):
        class Net(torch.nn.Module):
            def forward(self, x, detections): return {'logits': x}
        x = torch.tensor([[3., 0.], [0., 2.], [1., 2.]])
        y = torch.tensor([0, 1, 0])
        def batches(sizes):
            start = 0
            for n in sizes:
                yield dict(images=x[start:start+n], labels=y[start:start+n],
                    detections=[{}]*n, sample_ids=list(range(start,start+n)))
                start += n
        a = evaluate_model(Net(), batches([3]), torch.device('cpu'), 2)
        b = evaluate_model(Net(), batches([2,1]), torch.device('cpu'), 2)
        self.assertAlmostEqual(a['loss'], b['loss'], places=6)
        self.assertAlmostEqual(a['loss'], torch.nn.functional.cross_entropy(x,y).item(), places=6)
