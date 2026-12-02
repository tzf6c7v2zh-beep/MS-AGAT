#!/usr/bin/env python3
"""Freeze original-image stratified splits before any augmentation.

Important: --existing-list-dir preserves the user's actual original split instead of
generating a new split from only the random seed.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import (IMAGE_EXTS, check_unique_records, read_json, save_json,
                           sha_id, write_csv)


def original_record(root: Path, relative: str, class_to_idx: dict[str, int]):
    relative = relative.replace('\\', '/').lstrip('./')
    p = root / relative
    if not p.is_file():
        raise FileNotFoundError(f'Missing image referenced by list: {p}')
    cls = Path(relative).parent.as_posix()
    if cls not in class_to_idx:
        raise ValueError(f'Class directory {cls!r} not in class index')
    sid = sha_id(relative)
    return dict(sample_id=sid, source_id=sid, relative_path=relative,
                path=str(p.resolve()), class_name=cls, label=class_to_idx[cls],
                split='', variant='original')


def read_split_list(path: Path, root: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip().strip('"').strip("'")
        if not line or line.startswith('#'):
            continue
        # Some preserved manifests contain one of: path, split,path, or path,label.
        if '\t' in line:
            line = line.split('\t')[0].strip()
        if ',' in line and not (root / line).exists():
            first = line.split(',')[0].strip()
            if (root / first).is_file():
                line = first
        candidate = Path(line)
        if candidate.is_absolute():
            try:
                line = candidate.resolve().relative_to(root).as_posix()
            except ValueError:
                raise ValueError(f'Absolute list path is outside --root: {candidate}')
        out.append(line.replace('\\', '/'))
    if len(out) != len(set(out)):
        raise ValueError(f'Duplicate paths in {path}')
    return out


def split_originals(root: Path, split_seed: int, lists: Path | None):
    all_files = sorted(p.relative_to(root).as_posix() for p in root.rglob('*')
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not all_files:
        raise RuntimeError(f'No supported images found in {root}')
    all_classes = sorted({Path(rel).parent.as_posix() for rel in all_files})
    if '.' in all_classes:
        raise RuntimeError('Images must be arranged in class subfolders; point --root to the class parent')
    class_to_idx = {name: i for i, name in enumerate(all_classes)}
    by_cls = defaultdict(list)
    for rel in all_files:
        by_cls[Path(rel).parent.as_posix()].append(rel)

    if lists:
        chosen = {}
        for split in ('train', 'val', 'test'):
            f = lists / f'{split}.txt'
            if not f.is_file():
                raise FileNotFoundError(f)
            chosen[split] = read_split_list(f, root)
        provided = [x for part in chosen.values() for x in part]
        if len(provided) != len(set(provided)):
            raise ValueError('Original image overlaps among imported train/val/test lists')
        unknown = set(provided) - set(all_files)
        if unknown:
            raise ValueError(f'Split lists have files not in dataset root: {list(sorted(unknown))[:4]}')
        missing = set(all_files) - set(provided)
        if missing:
            raise ValueError(f'Split lists omit {len(missing)} images. Example: {list(sorted(missing))[:4]}')
    else:
        rng = random.Random(split_seed)
        chosen = {'train': [], 'val': [], 'test': []}
        for cls in all_classes:
            cls_files = sorted(by_cls[cls])
            n = len(cls_files)
            if n < 3:
                raise ValueError(f'Class {cls!r} has only {n} images; 70/10/20 cannot give each split data')
            rng.shuffle(cls_files)
            ntrain = max(1, min(n - 2, int(round(n * .70))))
            nval = max(1, min(n - ntrain - 1, int(round(n * .10))))
            chosen['train'] += cls_files[:ntrain]
            chosen['val'] += cls_files[ntrain:ntrain + nval]
            chosen['test'] += cls_files[ntrain + nval:]
    rows = {}
    for split in ('train', 'val', 'test'):
        rows[split] = [original_record(root, rel, class_to_idx) for rel in chosen[split]]
        for row in rows[split]:
            row['split'] = split
        rows[split].sort(key=lambda r: (r['label'], r['relative_path']))
    check_unique_records(rows['train'], rows['val'], rows['test'])
    for cls in all_classes:
        if any(not any(row['class_name'] == cls for row in rows[s]) for s in rows):
            raise ValueError(f'Class {cls!r} empty in a split; check imported lists')
    return class_to_idx, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True, help='Dataset class-folder parent')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--existing-list-dir', type=Path, default=None,
                    help='Use existing train.txt/val.txt/test.txt; do NOT resplit')
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    mapping, rows = split_originals(root, args.seed, args.existing_list_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / 'class_to_idx.json', mapping)
    for split, subrows in rows.items():
        write_csv(args.out / f'{split}.csv', subrows)
        (args.out / f'{split}.txt').write_text(
            ''.join(r['relative_path'] + '\n' for r in subrows), encoding='utf-8')
    summary = dict(dataset_root=str(root), seed=None if args.existing_list_dir else args.seed,
                   source='imported_lists' if args.existing_list_dir else 'new_classwise_seeded_permutation',
                   method=('existing manifests imported without resplitting' if args.existing_list_dir else
                           'classwise shuffle; round(0.7N), round(0.1N), remainder test'),
                   num_classes=len(mapping),
                   counts={split: len(subrows) for split, subrows in rows.items()},
                   class_counts={s: dict(Counter(r['class_name'] for r in rr)) for s, rr in rows.items()})
    save_json(args.out / 'split_metadata.json', summary)
    print(json.dumps({k: summary[k] for k in ('source', 'seed', 'num_classes', 'counts')}, indent=2))


if __name__ == '__main__':
    main()
