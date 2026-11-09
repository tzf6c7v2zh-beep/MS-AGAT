"""Generate crops and flag quality issues for human review; no automatic deletion."""
import argparse
import csv
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from msagat.common import read_csv, load_rgb, save_json, check_unique_records
from msagat.quality import CORNERS, decode_error
from augment_filter import crop_box


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--splits', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--low-information-threshold', type=float, default=None,
                    help='Optional explicit CleanVision threshold; omitted uses its 0.3.7 default')
    args = ap.parse_args()
    if version('cleanvision') != '0.3.7':
        raise RuntimeError('Install cleanvision==0.3.7 for this workflow')
    from cleanvision import Imagelab
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Use a new/empty output directory to protect review decisions')
    train, val, test = [read_csv(args.splits / (s + '.csv')) for s in ('train', 'val', 'test')]
    check_unique_records(train, val, test)
    args.out.mkdir(parents=True, exist_ok=True)
    crops_dir = args.out / 'crops'
    crops_dir.mkdir()
    records, readable = [], []
    for r in train:
        error = decode_error(r['path'])
        if error:
            raise ValueError(f'Original cannot be decoded; originals must remain valid: {r["path"]}: {error}')
        im = load_rgb(r['path'])
        for corner in CORNERS:
            dst = crops_dir / f'{r["source_id"]}_{corner}.png'
            im.crop(crop_box(*im.size, corner)).save(dst)
            error = decode_error(dst)
            records.append(dict(source_id=r['source_id'], source_relative_path=r['relative_path'],
                                corner=corner, crop_path=dst.relative_to(args.out).as_posix(),
                                sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
                                decode_error=error, low_information='', score='',
                                decision='pending' if error else 'keep', reason=''))
            if not error:
                readable.append(str(dst.resolve()))
    settings = {} if args.low_information_threshold is None else {'threshold': args.low_information_threshold}
    if readable:
        lab = Imagelab(filepaths=readable)
        lab.find_issues(issue_types={'low_information': settings}, n_jobs=args.jobs)
        issues = {str(Path(str(k)).resolve()): row for k, row in lab.issues.iterrows()}
        for row in records:
            if row['decode_error']:
                continue
            info = issues[str((args.out / row['crop_path']).resolve())]
            flagged = bool(info['is_low_information_issue'])
            row.update(low_information=str(flagged).lower(), score=float(info['low_information_score']),
                       decision='pending' if flagged else 'keep')
        lab.issues.to_csv(args.out / 'automatic_flags.csv', index_label='crop_path')
    with (args.out / 'review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['source_id', 'source_relative_path', 'corner', 'crop_path', 'sha256',
                  'decode_error', 'low_information', 'score', 'decision', 'reason']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    save_json(args.out / 'screening_metadata.json', dict(
        cleanvision=version('cleanvision'), pillow=version('Pillow'),
        issue_types={'low_information': settings}, candidate_count=len(records),
        flagged_count=sum(r['decision'] == 'pending' for r in records),
        encoding='lossless PNG (release implementation choice)',
        train_manifest_sha256=hashlib.sha256((args.splits / 'train.csv').read_bytes()).hexdigest()))
    print('Review pending rows in', args.out / 'review.csv', '; choose keep/drop and explain drops.')


if __name__ == '__main__':
    main()
