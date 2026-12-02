"""MS-AGAT classification model implementing the manuscript Eq. 1-21.

No torch-geometric dependency; directed multi-head dense attention is defined
explicitly to preserve Eq.11: softmax_j(exp(e_ij) * learned_weight_ij).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


# Selectable pooling score networks; default configuration is near_paper.
POOL_PROFILES = {
    'minimal': (128,),
    'near_paper': (1024, 880),
}


def make_pool_mlp(channels: int, profile: str) -> nn.Sequential:
    if profile not in POOL_PROFILES:
        raise ValueError(f'Unknown pool profile {profile!r}; choose from {tuple(POOL_PROFILES)}')
    widths = (channels,) + POOL_PROFILES[profile] + (1,)
    layers = []
    for i, (in_size, out_size) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(in_size, out_size))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class WeightedDirectedGAT(nn.Module):
    """One GAT layer, 8 heads * 64 channels = 512 node channels."""

    def __init__(self, channels=512, heads=8, negative_slope=0.2):
        super().__init__()
        assert channels % heads == 0
        self.channels, self.heads = channels, heads
        self.out_channels = channels // heads
        self.negative_slope = negative_slope
        self.proj = nn.Linear(channels, channels, bias=False)
        self.att_recv = nn.Parameter(torch.empty(heads, self.out_channels))
        self.att_send = nn.Parameter(torch.empty(heads, self.out_channels))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.xavier_normal_(self.att_recv)
        nn.init.xavier_normal_(self.att_send)

    def forward(self, node_feats: torch.Tensor, adjacency: torch.Tensor,
                edge_weight: torch.Tensor):
        # Receiver i aggregates source j; scores and topology are DIRECTED.
        n = node_feats.shape[0]
        h = self.proj(node_feats).view(n, self.heads, self.out_channels)
        receive = (h * self.att_recv).sum(dim=-1)  # [N, heads]
        send = (h * self.att_send).sum(dim=-1)
        e = F.leaky_relu(receive[:, None, :] + send[None, :, :],
                         negative_slope=self.negative_slope)  # [i,j,head]
        # Eq.11: log(exp(e)*w) = e + log(w); self-loops get weight one.
        logits = e + edge_weight.clamp_min(1e-12).log()[..., None]
        logits = logits.masked_fill(~adjacency[..., None], torch.finfo(e.dtype).min)
        alpha = torch.softmax(logits, dim=1)  # normalize over j for each receiver i
        out = torch.einsum('ijh,jhd->ihd', alpha, h).reshape(n, self.channels)
        return F.elu(out)  # sigma not specified in paper; standard GAT convention


class AdaptiveMultiSparsityGraph(nn.Module):
    """Build all N(N-1) ordered pairs, apply global Top-150, then Top K/S."""

    def __init__(self, vocab_size: int, emb_dim=64, hidden=512, kmax=150,
                 pool_profile: str = 'near_paper'):
        super().__init__()
        assert hidden == 512 and emb_dim == 64
        self.vocab_size, self.kmax = vocab_size, kmax
        self.category_emb = nn.Embedding(vocab_size, emb_dim)
        self.node_project = nn.Sequential(nn.Linear(71, hidden), nn.ReLU())
        self.edge_mlp = nn.Sequential(nn.Linear(146, 128), nn.ReLU(),
                                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.node_score = nn.Linear(71, 1)
        self.branches = nn.ModuleList([WeightedDirectedGAT(hidden) for _ in range(3)])
        self.branch_vectors = nn.Parameter(torch.empty(3, hidden))
        nn.init.xavier_normal_(self.branch_vectors)
        # Node attention score before attention/mean/max aggregation.
        self.pool_profile = pool_profile
        self.pool_mlp = make_pool_mlp(hidden, pool_profile)

    @staticmethod
    def _nodes_and_relations(boxes, width, height):
        """Normalized xyxy, center, area, and four directed pairwise geometric cues.

        Manuscript leaves overlap/area-ratio conventions open. Here
        overlap_ij=intersection / area_i and ratio_ij=area_i/area_j.
        """
        if width <= 0 or height <= 0:
            raise ValueError('Invalid detector image size')
        scale = boxes.new_tensor([width, height, width, height])
        b = (boxes / scale).clamp(0, 1)
        xy0 = torch.minimum(b[:, :2], b[:, 2:])
        xy1 = torch.maximum(b[:, :2], b[:, 2:])
        b = torch.cat([xy0, xy1], dim=-1)
        wh = (b[:, 2:] - b[:, :2]).clamp_min(0)
        center = (b[:, :2] + b[:, 2:]) * 0.5
        area = wh.prod(dim=-1)
        geometry = torch.cat([b, center, area[:, None]], dim=-1)  # [N,7]
        n = b.shape[0]
        diff = center[:, None, :] - center[None, :, :]
        dist = diff.square().sum(dim=-1).sqrt() / (2.0 ** 0.5)
        lt = torch.maximum(b[:, None, :2], b[None, :, :2])
        rb = torch.minimum(b[:, None, 2:], b[None, :, 2:])
        inter = (rb - lt).clamp_min(0).prod(dim=-1)
        union = area[:, None] + area[None, :] - inter
        iou = inter / union.clamp_min(1e-8)
        overlap = inter / area[:, None].clamp_min(1e-8)
        ratio = area[:, None] / area[None, :].clamp_min(1e-8)
        relations = torch.stack((dist, iou, overlap, ratio), dim=-1)
        assert relations.shape == (n, n, 4)
        return geometry, relations

    def _graph_features(self, det: dict, device):
        entries = det.get('boxes', [])
        if not entries:
            return None, None
        c = torch.tensor([int(b['class_id']) for b in entries],
                         dtype=torch.long, device=device)
        if c.min() < 0 or c.max() >= self.vocab_size:
            raise ValueError(f'Detected class ID outside 0..{self.vocab_size-1}')
        bb = torch.tensor([b['xyxy'] for b in entries], dtype=torch.float32, device=device)
        geo, rel = self._nodes_and_relations(bb, float(det['image_width']),
                                              float(det['image_height']))
        x = torch.cat([self.category_emb(c), geo], dim=-1)  # Eq.3 -> 71
        return x, rel

    def build_graph(self, x, relations):
        """For tests/visual checks returns edge weights and three Boolean adjacencies."""
        n = x.shape[0]
        xi = x[:, None, :].expand(n, n, 71)
        xj = x[None, :, :].expand(n, n, 71)
        edge_inputs = torch.cat([xi, xj, relations], dim=-1)  # 146
        wij = torch.sigmoid(self.edge_mlp(edge_inputs).squeeze(-1))
        a = torch.sigmoid(self.node_score(x).squeeze(-1))
        weights = wij * (a[:, None] + a[None, :]) / 2.0  # Eq.5-7
        self_mask = torch.eye(n, dtype=torch.bool, device=x.device)
        k = min(self.kmax, n * (n - 1))
        # Select GLOBAL Top-K non-self directed edges, rather than per-node kNN.
        eligible = weights.detach().masked_fill(self_mask, float('-inf')).flatten()
        ranked = torch.topk(eligible, k=k).indices if k else eligible.new_empty((0,), dtype=torch.long)
        masks = []
        for sparsity in (1, 2, 4):
            take = k // sparsity
            adj = self_mask.clone().flatten()
            if take:
                adj[ranked[:take]] = True
            masks.append(adj.view(n, n))
        # Self loops are retained with unit message weight.
        weights = torch.where(self_mask, torch.ones_like(weights), weights)
        return weights, masks

    def forward(self, det: dict, device):
        x, relations = self._graph_features(det, device)
        if x is None:
            return torch.zeros(512, device=device, dtype=self.branch_vectors.dtype)
        node = self.node_project(x)
        weights, masks = self.build_graph(x, relations)
        hs = [branch(node, mask, weights) for branch, mask in zip(self.branches, masks)]
        summaries = torch.stack([h.mean(dim=0) for h in hs], dim=0)
        beta = torch.softmax((summaries * self.branch_vectors).sum(dim=-1), dim=0)  # Eq.13
        fused = torch.stack(hs, dim=0)
        fused = (fused * beta[:, None, None]).sum(dim=0)  # Eq.14
        pi = torch.softmax(self.pool_mlp(fused).squeeze(-1), dim=0)
        att = (fused * pi[:, None]).sum(dim=0)
        avg = fused.mean(dim=0)
        mx = fused.max(dim=0).values
        return (att + avg + mx) / 3.0  # Eq.17


class MSAGAT(nn.Module):
    def __init__(self, num_classes: int, vocab_size: int = 153,
                 pretrained: bool = True, kmax=150, pool_profile='near_paper'):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.cnn = resnet50(weights=weights)
        self.cnn.fc = nn.Identity()  # 2048-dimensional GAP output
        self.cnn_project = nn.Sequential(
            nn.Linear(2048, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(.3),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(.3))
        self.graph = AdaptiveMultiSparsityGraph(vocab_size=vocab_size, kmax=kmax,
                                                 pool_profile=pool_profile)
        self.fusion = nn.Sequential(nn.Linear(1024, 512), nn.LayerNorm(512),
                                    nn.ReLU(), nn.Dropout(.3))
        self.main = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(.3),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, num_classes))
        self.aux = nn.Sequential(nn.Linear(512, 128), nn.ReLU(),
                                 nn.Linear(128, num_classes))
        self.num_classes, self.vocab_size = num_classes, vocab_size
        self.pool_profile = pool_profile

    def forward(self, images: torch.Tensor, detections: list[dict]):
        if len(detections) != images.shape[0]:
            raise ValueError('Number of detections must match image batch size')
        cnn_repr = self.cnn_project(self.cnn(images))
        graph_repr = torch.stack([self.graph(det, images.device) for det in detections], dim=0)
        fused = self.fusion(torch.cat((cnn_repr, graph_repr), dim=-1))
        return dict(logits=self.main(fused), aux_logits=self.aux(fused),
                    cnn_features=cnn_repr, graph_features=graph_repr)


def cnn_to_gnn_supervised_loss(cnn_features, graph_features, labels, temperature=.10):
    """Eq.18-20: SUM over image anchors, not mean; same-image diagonal is positive."""
    a = F.normalize(cnn_features, p=2, dim=-1)
    b = F.normalize(graph_features, p=2, dim=-1)
    logits = (a @ b.T) / temperature
    positives = labels[:, None].eq(labels[None, :])  # BxB; retains diagonal
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    per_anchor = -(log_probs * positives).sum(dim=1) / positives.sum(dim=1)
    return per_anchor.sum()  # DO NOT divide by B or add reverse direction


def full_loss(outputs, labels, label_smoothing=.10):
    main_ce = F.cross_entropy(outputs['logits'], labels, label_smoothing=label_smoothing)
    aux_ce = F.cross_entropy(outputs['aux_logits'], labels)
    con = cnn_to_gnn_supervised_loss(outputs['cnn_features'], outputs['graph_features'], labels)
    total = main_ce + 0.4 * aux_ce + 0.05 * con  # Eq.21
    return total, dict(main_ce=main_ce.detach(), aux_ce=aux_ce.detach(),
                       contrast=con.detach())
