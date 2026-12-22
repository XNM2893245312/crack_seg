"""Group crops by source image and identical files. Only write a manifest."""

import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from crack_data import DEFAULT_DATA, ROOT, image_paths

# Number of trailing crop identifiers in each local file-name convention.
CROP_FIELDS = {
    "CRACK500": 2,
    "Rissbilder": 4,
    "Volker": 4,
    "GAPS384": 2,
    "noncrack": 1,
    "a": 1,
    "b": 1,
    "c": 1,
    "d": 1,
    "h": 1,
}


def source_id(path: Path) -> str:
    prefix = path.stem.split("_")[0]
    return path.stem.rsplit("_", CROP_FIELDS.get(prefix, 0))[0]


def collect_groups(root: Path) -> dict[str, list[Path]]:
    paths = image_paths(root, "train") + image_paths(root, "val")
    sizes = Counter((root / p).stat().st_size for p in paths)
    parent = {source_id(p): source_id(p) for p in paths}
    seen = {}

    def find(key):
        while key != parent[key]:
            key = parent[key]
        return key

    # Exact duplicates can connect two otherwise distinct source groups.
    for p in paths:
        file = root / p
        if sizes[file.stat().st_size] > 1:
            digest = hashlib.sha256(file.read_bytes()).digest()
            key = source_id(p)
            parent[find(key)] = find(seen.setdefault(digest, key))
    groups = defaultdict(list)
    for p in paths:
        groups[find(source_id(p))].append(p)
    return groups


def assign(groups: dict[str, list[Path]], seed: int):
    rng = random.Random(seed)
    by_dataset = defaultdict(list)
    for key in groups:
        by_dataset[key.split("_")[0]].append(key)
    for keys in by_dataset.values():
        rng.shuffle(keys)
        total = sum(len(groups[k]) for k in keys)
        remaining = {"train": 0.70 * total, "val": 0.15 * total, "test": 0.15 * total}
        for key in sorted(keys, key=lambda k: -len(groups[k])):
            split = max(remaining, key=remaining.get)
            remaining[split] -= len(groups[key])
            for path in groups[key]:
                yield split, path.as_posix(), key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "grouped.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = list(assign(collect_groups(args.data), args.seed))
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image", "group"])
        writer.writerows(rows)
    print(args.output, Counter(row[0] for row in rows))


if __name__ == "__main__":
    main()
