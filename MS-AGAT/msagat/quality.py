"""Reviewed crop manifests. Automatic flags never authorize deletion."""
import csv
import hashlib
from pathlib import Path
from PIL import Image

CORNERS = ('tl', 'tr', 'bl', 'br')


def decode_error(path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
    except (OSError, ValueError, SyntaxError) as exc:
        return str(exc)
    return ''


def read_review(path, train):
    path = Path(path)
    expected = {(r['source_id'], corner): i * 4 + j
                for i, r in enumerate(train) for j, corner in enumerate(CORNERS)}
    selected, seen = {}, set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = (row['source_id'], row['corner'])
            if key not in expected or key in seen:
                raise ValueError(f'Unknown or repeated crop: {key}')
            seen.add(key)
            decision = row['decision'].strip().lower()
            if decision not in ('keep', 'drop'):
                raise ValueError(f'Unreviewed crop: {key}; enter keep or drop')
            if decision == 'drop':
                if not row.get('reason', '').strip():
                    raise ValueError(f'Dropped crop requires a review reason: {key}')
                continue
            crop_path = Path(row['crop_path'])
            if not crop_path.is_absolute():
                crop_path = path.parent / crop_path
            error = decode_error(crop_path)
            if error:
                raise ValueError(f'Kept crop cannot be decoded: {crop_path}: {error}')
            digest = hashlib.sha256(crop_path.read_bytes()).hexdigest()
            if digest != row['sha256']:
                raise ValueError(f'Crop changed since screening: {crop_path}')
            selected[expected[key]] = crop_path
    if seen != set(expected):
        raise ValueError('Review must contain all four crops for every training original')
    return selected
