"""
Waste detection pipeline (YOLOv5 via Ultralytics) for Computer Vision Portfolio 1, Assignment 1.

Expected dataset: YOLO format. Images and matching .txt label files anywhere under --data
(GarbageDataset/images + GarbageDataset/labels). Class names come from a data.yaml if present,
otherwise from DEFAULT_NAMES below.

Usage (run in this order):
    pip install ultralytics opencv-python matplotlib pyyaml
    python waste_detection.py analyze  --data GARBAGE_DIR
    python waste_detection.py split    --data GARBAGE_DIR --out dataset_split
    python waste_detection.py train    --yaml dataset_split/dataset.yaml
    python waste_detection.py evaluate --yaml dataset_split/dataset.yaml --weights runs/waste/weights/best.pt
    python waste_detection.py visualize --yaml dataset_split/dataset.yaml --weights runs/waste/weights/best.pt
"""
import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

SEED = 42
# GarbageDataset has no data.yaml; ids verified against the file-name prefixes (e.g. glass123.jpg -> 2)
DEFAULT_NAMES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------------------------------------------------------- helpers
def find_pairs(data_dir: Path):
    """Return list of (image_path, label_path) for all labelled images under data_dir."""
    pairs = []
    for img in sorted(data_dir.rglob("*")):
        if img.suffix.lower() not in IMG_EXT:
            continue
        parts = list(img.parts)
        lbl = None
        if "images" in parts:  # .../images/x.jpg -> .../labels/x.txt
            i = len(parts) - 1 - parts[::-1].index("images")
            lbl = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        if lbl is None or not lbl.exists():
            lbl = img.with_suffix(".txt")
        if lbl.exists():
            pairs.append((img, lbl))
    return pairs


def read_labels(lbl_path: Path):
    """Return list of (cls, xc, yc, w, h) normalised."""
    rows = []
    for line in lbl_path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append((int(p[0]), *map(float, p[1:5])))
    return rows


def load_names(data_dir: Path):
    for f in data_dir.rglob("*.yaml"):
        cfg = yaml.safe_load(f.read_text())
        if isinstance(cfg, dict) and "names" in cfg:
            n = cfg["names"]
            return n if isinstance(n, list) else [n[k] for k in sorted(n)]
    return DEFAULT_NAMES


# ----------------------------------------------------------------------------- Task 1: analysis
def analyze(args):
    data = Path(args.data)
    pairs = find_pairs(data)
    names = load_names(data)
    out = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)

    cls_count, areas, widths, heights, per_img, sizes = Counter(), defaultdict(list), [], [], [], []
    for img, lbl in pairs:
        rows = read_labels(lbl)
        per_img.append(len(rows))
        im = cv2.imread(str(img))
        if im is not None:
            sizes.append(im.shape[:2])
        for c, _, _, w, h in rows:
            cls_count[c] += 1
            areas[c].append(w * h)
            widths.append(w)
            heights.append(h)

    label = (lambda c: names[c] if names and c < len(names) else str(c))
    print(f"Images with labels: {len(pairs)} | Instances: {sum(cls_count.values())}")
    print(f"Images without objects: {sum(1 for n in per_img if n == 0)} | "
          f"Objects/image mean={np.mean(per_img):.1f}, max={max(per_img)}")
    print(f"Image sizes (unique): {Counter(sizes).most_common(5)}")
    print("\nClass distribution:")
    for c, n in sorted(cls_count.items(), key=lambda x: -x[1]):
        print(f"  {label(c):20s} {n:6d}  median rel. area={np.median(areas[c]):.4f}")
    mx, mn = max(cls_count.values()), min(cls_count.values())
    print(f"\nImbalance ratio (max/min class): {mx / mn:.1f}")
    small = np.mean([w * h < 0.01 for w, h in zip(widths, heights)]) * 100
    print(f"Boxes smaller than 1% of image area: {small:.1f}%")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ks = sorted(cls_count, key=lambda c: -cls_count[c])
    ax[0].bar([label(c) for c in ks], [cls_count[c] for c in ks])
    ax[0].set_title("Instances per class"); ax[0].tick_params(axis="x", rotation=70)
    ax[1].hist(np.array(widths) * np.array(heights), bins=50)
    ax[1].set_title("Relative box area"); ax[1].set_yscale("log")
    ax[2].hist(per_img, bins=range(0, max(per_img) + 2))
    ax[2].set_title("Objects per image")
    plt.tight_layout(); plt.savefig(out / "dataset_analysis.png", dpi=150)
    print(f"Saved plot to {out / 'dataset_analysis.png'}")


# ----------------------------------------------------------------------------- Task 1: split
def split(args):
    random.seed(SEED)
    data, out = Path(args.data), Path(args.out)
    pairs = find_pairs(data)
    names = load_names(data)
    freq = Counter(c for _, l in pairs for c, *_ in read_labels(l))

    # stratify by the rarest class present in each image so rare classes reach every split
    groups = defaultdict(list)
    for img, lbl in pairs:
        cs = [c for c, *_ in read_labels(lbl)]
        key = min(cs, key=lambda c: freq[c]) if cs else -1
        groups[key].append((img, lbl))

    splits = {"train": [], "val": [], "test": []}
    for items in groups.values():
        random.shuffle(items)
        n = len(items)
        n_val, n_test = int(round(n * args.val)), int(round(n * args.test))
        if n < 5:
            n_val = n_test = 0
        splits["test"] += items[:n_test]
        splits["val"] += items[n_test:n_test + n_val]
        splits["train"] += items[n_test + n_val:]

    for name, items in splits.items():
        (out / name / "images").mkdir(parents=True, exist_ok=True)
        (out / name / "labels").mkdir(parents=True, exist_ok=True)
        for img, lbl in items:
            shutil.copy(img, out / name / "images" / img.name)
            shutil.copy(lbl, out / name / "labels" / lbl.name)
        print(f"{name}: {len(items)} images")

    cfg = {"path": str(out.resolve()), "train": "train/images", "val": "val/images",
           "test": "test/images", "names": {i: n for i, n in enumerate(names)}}
    (out / "dataset.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {out / 'dataset.yaml'}")


# ----------------------------------------------------------------------------- Task 2: train / evaluate
def train(args):
    from ultralytics import YOLO
    model = YOLO(args.model)  # COCO-pretrained -> faster convergence, needs less data
    model.train(
        data=args.yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=20,                       # early stopping on validation fitness
        optimizer="AdamW", lr0=1e-3, cos_lr=True, weight_decay=5e-4,
        # augmentation (justify each in the report)
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,  # lighting / colour variation
        fliplr=0.5, flipud=0.0,             # set flipud>0 if images are top-down
        degrees=10, translate=0.1, scale=0.5, mosaic=1.0, close_mosaic=10,
        seed=SEED, project="runs", name="waste", exist_ok=True,
        device=args.device, workers=args.workers,
    )


def evaluate(args):
    from ultralytics import YOLO
    model = YOLO(args.weights)
    m = model.val(data=args.yaml, split="test", imgsz=args.imgsz, plots=True, max_det=400, device=args.device,
                  project="runs", name="waste_test", exist_ok=True)
    b = m.box
    print(f"\nOverall  P={b.mp:.3f}  R={b.mr:.3f}  mAP@0.5={b.map50:.3f}  mAP@0.5:0.95={b.map:.3f}")
    rows = []
    for i, c in enumerate(b.ap_class_index):
        rows.append([model.names[int(c)], round(b.p[i], 3), round(b.r[i], 3),
                     round(b.ap50[i], 3), round(b.ap[i], 3)])
    rows.sort(key=lambda r: r[4])
    print(f"{'class':20s} {'P':>6} {'R':>6} {'AP50':>6} {'AP50-95':>8}")
    for r in rows:
        print(f"{r[0]:20s} {r[1]:6} {r[2]:6} {r[3]:6} {r[4]:8}")
    with open("per_class_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["class", "precision", "recall", "AP50", "AP50-95"]); w.writerows(rows)
    print("Saved per_class_metrics.csv (confusion matrix and PR curves are in runs/waste_test/)")


# ----------------------------------------------------------------------------- Task 3: error analysis
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def visualize(args):
    from ultralytics import YOLO
    model = YOLO(args.weights)
    cfg = yaml.safe_load(Path(args.yaml).read_text())
    root = Path(cfg["path"])
    out = Path(args.out)
    for k in ("correct", "missed", "wrong"):
        (out / k).mkdir(parents=True, exist_ok=True)
    saved = Counter()

    for img_path in sorted((root / cfg["test"]).glob("*")):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        im = cv2.imread(str(img_path)); H, W = im.shape[:2]
        gts = [(c, [(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
               for c, xc, yc, w, h in read_labels(root / "test/labels" / (img_path.stem + ".txt"))]
        r = model.predict(str(img_path), conf=args.conf, max_det=400, device=args.device, verbose=False)[0]
        preds = [(int(c), box.tolist()) for c, box in zip(r.boxes.cls, r.boxes.xyxy)]

        used, missed, wrong = set(), 0, 0
        for gc, gb in gts:
            best, bi = 0.0, -1
            for j, (pc, pb) in enumerate(preds):
                v = iou(gb, pb)
                if j not in used and v > best:
                    best, bi = v, j
            if best < 0.5:
                missed += 1
            else:
                used.add(bi)
                wrong += preds[bi][0] != gc
        wrong += len(preds) - len(used)  # false positives (box on background)

        case = "missed" if missed else "wrong" if wrong else "correct"
        if saved[case] >= args.per_case or not gts:
            continue
        for gc, b in gts:  # green = ground truth
            cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), 2)
            cv2.putText(im, "GT:" + model.names[gc], (int(b[0]), int(b[1]) - 4), 0, 0.5, (0, 200, 0), 1)
        for pc, b in preds:  # red = prediction
            cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 2)
            cv2.putText(im, "P:" + model.names[pc], (int(b[0]), int(b[3]) + 14), 0, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(out / case / img_path.name), im)
        saved[case] += 1
        if all(saved[k] >= args.per_case for k in ("correct", "missed", "wrong")):
            break
    print("Saved examples:", dict(saved), "->", out)


# ----------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)

    a = sp.add_parser("analyze"); a.add_argument("--data", required=True)
    a.add_argument("--report_dir", default="report"); a.set_defaults(f=analyze)

    s = sp.add_parser("split"); s.add_argument("--data", required=True)
    s.add_argument("--out", default="dataset_split")
    s.add_argument("--val", type=float, default=0.15); s.add_argument("--test", type=float, default=0.15)
    s.set_defaults(f=split)

    t = sp.add_parser("train"); t.add_argument("--yaml", required=True)
    t.add_argument("--model", default="yolov5su.pt"); t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--imgsz", type=int, default=640); t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default="mps"); t.add_argument("--workers", type=int, default=0)
    t.set_defaults(f=train)

    e = sp.add_parser("evaluate"); e.add_argument("--yaml", required=True)
    e.add_argument("--weights", required=True); e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--device", default="mps")
    e.set_defaults(f=evaluate)

    v = sp.add_parser("visualize"); v.add_argument("--yaml", required=True)
    v.add_argument("--weights", required=True); v.add_argument("--out", default="report/examples")
    v.add_argument("--conf", type=float, default=0.25); v.add_argument("--per_case", type=int, default=3)
    v.add_argument("--device", default="mps")
    v.set_defaults(f=visualize)

    args = p.parse_args(); args.f(args)


if __name__ == "__main__":
    main()