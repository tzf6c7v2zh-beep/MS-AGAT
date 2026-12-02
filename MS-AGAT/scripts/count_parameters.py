#!/usr/bin/env python3
"""Module parameter counts for MS-AGAT (frozen detector excluded)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.model import MSAGAT, POOL_PROFILES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--num-classes', type=int, default=67)
    ap.add_argument('--vocab-size', type=int, choices=[153, 163], default=153)
    ap.add_argument('--pool-profile', choices=tuple(POOL_PROFILES), default='near_paper')
    ap.add_argument('--target', type=int, default=29_463_000,
                    help='Nominal 29.463M from paper, a rounded reported count')
    ap.add_argument('--json', action='store_true', help='Emit machine-readable JSON')
    args = ap.parse_args()
    model = MSAGAT(num_classes=args.num_classes, vocab_size=args.vocab_size,
                   pretrained=False, pool_profile=args.pool_profile)
    sections = {name: sum(p.numel() for p in mod.parameters()) for name, mod in (
        ('resnet50_gap', model.cnn), ('cnn_projection', model.cnn_project),
        ('graph', model.graph), ('fusion', model.fusion),
        ('main_classifier', model.main), ('aux_classifier', model.aux))}
    total = sum(sections.values())
    assert total == sum(p.numel() for p in model.parameters())
    report = {
        'scene_classes': args.num_classes,
        'vocabulary_size': args.vocab_size,
        'pool_profile': args.pool_profile,
        'pool_score_mlp_hidden': list(POOL_PROFILES[args.pool_profile]),
        'module_parameters': sections,
        'pool_score_mlp_parameters_included_in_graph': sum(p.numel() for p in model.graph.pool_mlp.parameters()),
        'total_parameters_excluding_frozen_detector': total,
        'nominal_paper_target_parameters': args.target,
        'gap_to_rounded_target': total - args.target,
        'relative_absolute_gap_pct': round(abs(total - args.target) * 100 / args.target, 8),
        'note': 'The reference manuscript reports 29.463M (rounded to three decimal places).'
    }
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Profile {args.pool_profile} | scenes={args.num_classes} | detection vocabulary={args.vocab_size}")
        print('-' * 56)
        for name, n in sections.items():
            print(f'{name:<28} {n:>14,}')
        print('-' * 56)
        print(f'{"total":<28} {total:>14,}')
        print(f'Rounded-paper count: {args.target:,}; gap: {total - args.target:+,}')


if __name__ == '__main__':
    main()
