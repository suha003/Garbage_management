"""Lean YOLO dataset prep: validate labels, drop near-duplicates, stratified 70/15/15 split.

Usage:
    python prepare_dataset.py --input-root GarbageDataset --output-root garbage_yolo

Requires: pip install pillow numpy pyyaml imagehash scikit-learn
"""
import argparse
import math
import shutil
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_items(root: Path):
    """Validate images and labels; drop zero-area boxes. Returns (items, n_zero_area)."""
    image_dir, label_dir = root / "images", root / "labels"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    labels = {p.stem: p for p in label_dir.glob("*.txt")}
    if {p.stem for p in images} != set(labels):
        raise ValueError("Images and labels do not match one-to-one.")

    items, zero_area = [], 0
    for image in images:
        with Image.open(image) as im:
            im.verify()
        lines, classes = [], set()
        label = labels[image.stem]
        for n, line in enumerate(label.read_text().splitlines(), 1):
            if not line.strip():
                continue
            f = line.split()
            if len(f) != 5:
                raise ValueError(f"{label.name}:{n} expected 5 fields")
            cls = int(float(f[0]))
            cx, cy, w, h = map(float, f[1:])
            if cls not in range(len(CLASSES)) or not all(map(math.isfinite, (cx, cy, w, h))):
                raise ValueError(f"{label.name}:{n} invalid class or value")
            if w <= 0 or h <= 0:
                zero_area += 1
                continue
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and w <= 1 and h <= 1):
                raise ValueError(f"{label.name}:{n} box not normalised")
            lines.append(line.strip())
            classes.add(cls)
        items.append({"image": image, "lines": lines, "classes": classes})
    return items, zero_area


def drop_near_duplicates(items, threshold=2):
    """Keep the first image of each near-duplicate pair (pHash Hamming <= threshold)."""
    bits = np.stack([imagehash.phash(Image.open(i["image"])).hash.flatten() for i in items])
    signs = (2 * bits.astype(np.float32) - 1)  # +/-1 so Hamming = (64 - dot) / 2
    n_bits, drop = signs.shape[1], set()
    for start in range(0, len(items), 1024):
        dist = (n_bits - signs[start:start + 1024] @ signs.T) / 2
        for off, row in enumerate(dist):
            i = start + off
            drop.update(int(j) for j in np.flatnonzero(row <= threshold) if j > i)
    kept = [it for k, it in enumerate(items) if k not in drop]
    return kept, len(drop)


def split(items, seed):
    """70/15/15 split, stratified on each image's rarest class. Returns (train, val, test)."""
    freq = Counter(c for it in items for c in it["classes"])
    # one stratum per image: its rarest class (-1 for background-only images)
    strata = [min(it["classes"], key=freq.get) if it["classes"] else -1 for it in items]
    try:
        train, rest, _, rest_strata = train_test_split(
            items, strata, test_size=0.30, stratify=strata, random_state=seed)
        val, test = train_test_split(
            rest, test_size=0.50, stratify=rest_strata, random_state=seed)
    except ValueError:  # a stratum has fewer than 2 images
        print("Stratification failed (stratum too small); falling back to random split.")
        train, rest = train_test_split(items, test_size=0.30, random_state=seed)
        val, test = train_test_split(rest, test_size=0.50, random_state=seed)
    return train, val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, required=True, default=Path("GarbageDataset"))
    ap.add_argument("--output-root", type=Path, required=True, default=Path("garbage_yolo"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phash-threshold", type=int, default=2)
    args = ap.parse_args()

    items, zero_area = load_items(args.input_root)
    items, n_dup = drop_near_duplicates(items, args.phash_threshold)
    print(f"{len(items)} images kept | {zero_area} zero-area boxes removed | {n_dup} near-duplicates dropped")

    out = args.output_root.resolve()
    if out.exists():
        shutil.rmtree(out)
    for name, subset in zip(("train", "val", "test"), split(items, args.seed)):
        (out / "images" / name).mkdir(parents=True)
        (out / "labels" / name).mkdir(parents=True)
        for it in subset:
            shutil.copy2(it["image"], out / "images" / name / it["image"].name)
            (out / "labels" / name / f"{it['image'].stem}.txt").write_text(
                "\n".join(it["lines"]) + ("\n" if it["lines"] else ""))
        boxes = Counter(int(l.split()[0]) for it in subset for l in it["lines"])
        print(f"{name}: {len(subset)} images | boxes per class: "
              + ", ".join(f"{CLASSES[c]}={boxes[c]}" for c in range(len(CLASSES))))

    cfg = {"path": str(out), "train": "images/train", "val": "images/val",
           "test": "images/test", "nc": len(CLASSES), "names": CLASSES}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()