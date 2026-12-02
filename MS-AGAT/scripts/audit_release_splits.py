"""Audit published manifests using only the Python standard library."""
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"MIT67": (67, (10934, 1562, 3124)), "SUN397": (397, (76127, 10875, 21752)), "LS15": (15, (3139, 448, 898))}


def audit():
    report = {}
    for dataset, (nclasses, counts) in EXPECTED.items():
        seen, class_sets, parts = set(), [], {}
        for split, expected in zip(("train", "val", "test"), counts):
            path = ROOT / "splits" / dataset / (split + ".txt")
            entries = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
            if len(entries) != expected or len(set(entries)) != expected:
                raise ValueError(f"{dataset}/{split}: count or duplicate mismatch")
            classes = Counter()
            for entry in entries:
                p = PurePosixPath(entry)
                if p.is_absolute() or ".." in p.parts or len(p.parts) < 2 or ":" in entry or "\\" in entry:
                    raise ValueError(f"Unsafe relative path: {entry}")
                classes[str(p.parent)] += 1
            if len(classes) != nclasses or seen.intersection(entries):
                raise ValueError(f"{dataset}/{split}: classes or overlap mismatch")
            seen.update(entries)
            class_sets.append(set(classes))
            parts[split] = {"count": len(entries), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "class_counts": dict(sorted(classes.items()))}
        if not all(c == class_sets[0] for c in class_sets):
            raise ValueError(f"{dataset}: differing class sets")
        report[dataset] = {"total": len(seen), "classes": nclasses, "splits": parts}
    return report


if __name__ == "__main__":
    result = audit()
    expected = json.loads((ROOT / "splits" / "manifest_metadata.json").read_text(encoding="utf-8"))
    if result != expected:
        raise ValueError("Manifests differ from published metadata/checksums")
    for dataset, info in result.items():
        print(dataset, {s: v["count"] for s, v in info["splits"].items()}, "OK")
