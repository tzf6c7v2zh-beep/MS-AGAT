"""Offline small tests. No datasets, CUDA, pretrained downloads or YOLO required."""
import sys
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'scripts'))

from msagat.common import check_unique_records, vocabulary
from msagat.model import (AdaptiveMultiSparsityGraph, MSAGAT,
                          cnn_to_gnn_supervised_loss, full_loss)
from prepare_splits import split_originals
from augment_filter import get_class_reference, run_filter


class CoreTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(min(torch.get_num_threads(), 2))

    def test_vocab_exact_indices(self):
        for size in (153, 163):
            vocab = vocabulary(PROJECT, str(size))
            self.assertEqual(len(vocab), size)
            self.assertEqual([v['object_id'] for v in vocab], list(range(size)))
        self.assertEqual(vocabulary(PROJECT, '153')[34]['yolo_prompt'], 'office chair')

    def test_parameter_aligned_profile(self):
        # Counts include the 153x64 trainable category table but exclude YOLO-World.
        aligned = MSAGAT(num_classes=67, vocab_size=153, pretrained=False)
        minimal = MSAGAT(num_classes=67, vocab_size=153,
                        pretrained=False, pool_profile='minimal')
        self.assertEqual(sum(p.numel() for p in minimal.parameters()), 28_100_432)
        self.assertEqual(sum(p.numel() for p in aligned.parameters()), 29_462_832)
        self.assertLess(abs(29_463_000 - 29_462_832), 1000)
        self.assertEqual([x.out_features for x in aligned.graph.pool_mlp
                          if isinstance(x, torch.nn.Linear)], [1024, 880, 1])
        self.assertEqual([x.out_features for x in minimal.graph.pool_mlp
                          if isinstance(x, torch.nn.Linear)], [128, 1])
        # Both profiles implement an active scalar score per node, not unused padding.
        scores = aligned.graph.pool_mlp(torch.randn(5, 512))
        self.assertEqual(tuple(scores.shape), (5, 1))
        scores.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in aligned.graph.pool_mlp.parameters()))

    def test_fixed_splits_no_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for cls in ('kitchen', 'bedroom', 'library'):
                (root / cls).mkdir()
                for i in range(10):
                    Image.new('RGB', (8, 8), (i, i, i)).save(root / cls / f'{i:03}.png')
            mapping, rows = split_originals(root, 42, None)
            _, again = split_originals(root, 42, None)
            self.assertEqual(mapping, {'bedroom': 0, 'kitchen': 1, 'library': 2})
            self.assertEqual([r['sample_id'] for r in rows['train']],
                             [r['sample_id'] for r in again['train']])
            self.assertEqual([len(rows[s]) for s in ('train','val','test')], [21,3,6])
            check_unique_records(rows['train'], rows['val'], rows['test'])

    def test_directed_topk_and_loop_counts(self):
        graph = AdaptiveMultiSparsityGraph(vocab_size=153)
        n = 33
        x = torch.randn(n, 71)
        rel = torch.randn(n, n, 4)
        edge_w, masks = graph.build_graph(x, rel)
        self.assertEqual([int(m.sum().item()) for m in masks], [183, 108, 70])
        self.assertTrue(all(torch.diagonal(m).all() for m in masks))
        self.assertEqual(edge_w.shape, (33,33))
        self.assertTrue(masks[2].logical_and(~masks[1]).sum() == 0)

    def test_contrast_diagonal_and_sum(self):
        # For zero vectors: every contrast probability is 1/B. For B=3,
        # the paper SUM loss is 3*log(3), not log(3).
        cnn = torch.zeros(3,512)
        graph = torch.zeros(3,512)
        labels = torch.tensor([0,1,0])
        self.assertAlmostEqual(cnn_to_gnn_supervised_loss(cnn, graph, labels).item(),
                               3 * torch.log(torch.tensor(3.)).item(), places=5)

    def test_filter_offline_mock_encoder(self):
        class Mock2048(torch.nn.Module):
            def forward(self, x):
                # Features change with image and crop without loading pretrained weights.
                pooled = torch.cat([x.mean(dim=(2,3)),
                                    x.std(dim=(2,3)),
                                    x[:, :, :112, :112].mean(dim=(2,3))], dim=-1)
                return F.pad(pooled, (0, 2048 - pooled.shape[1]))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows=[]
            for i in range(3):
                px = torch.randint(0,255,(64,64,3), dtype=torch.uint8).numpy()
                p = root / f'src_{i}.png'
                Image.fromarray(px).save(p)
                rows.append(dict(sample_id=f'a{i}',source_id=f'a{i}',relative_path=f'room/{i}.png',
                                 path=str(p),class_name='room',label=0,split='train',variant='original'))
            args = SimpleNamespace(batch_size=2,workers=0,out=root/'filtered')
            net = Mock2048().eval()
            means, thresholds, counts = get_class_reference(rows, net, args, torch.device('cpu'))
            crops, accepted, rejected = run_filter(rows, means, thresholds, net, args, torch.device('cpu'))
            self.assertEqual(counts[0],3)
            self.assertEqual(accepted.get(0,0)+rejected.get(0,0),12)
            self.assertEqual(len(crops),accepted.get(0,0))
            for c in crops:
                self.assertTrue(Path(c['path']).is_file())

    def test_model_forward_and_backward(self):
        net = MSAGAT(num_classes=3, vocab_size=153, pretrained=False)
        net.train()
        empty = dict(image_width=64, image_height=64, boxes=[])
        populated = dict(image_width=64, image_height=64, boxes=[
            dict(class_id=3, confidence=.8, xyxy=[2,2,30,30]),
            dict(class_id=7, confidence=.6, xyxy=[24,15,55,60]),
            dict(class_id=17, confidence=.5, xyxy=[5,15,30,40]),
        ])
        output = net(torch.rand(2,3,64,64), [empty, populated])
        self.assertEqual(output['logits'].shape, (2,3))
        self.assertEqual(output['graph_features'].shape, (2,512))
        self.assertTrue(torch.all(output['graph_features'][0] == 0))
        loss, parts = full_loss(output, torch.tensor([0,1]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(net.graph.category_emb.weight.grad)
        self.assertTrue(net.graph.edge_mlp[0].weight.grad.abs().sum().item() > 0)
        self.assertTrue(net.graph.node_score.weight.grad.abs().sum().item() > 0)


if __name__ == '__main__':
    unittest.main()
