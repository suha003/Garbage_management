# Object Detection for Automated Waste Sorting

Object detection for waste sorting. This repository contains the dataset preparation pipeline and training setup for detecting six waste categories in images using YOLO.

## Classes

| ID | Class |
|----|-------|
| 0 | biodegradable |
| 1 | cardboard |
| 2 | glass |
| 3 | metal |
| 4 | paper |
| 5 | plastic |

> Verify the ID order matches your `data.yaml`.

## Dataset

- **Name:** GarbageDataset
- **Size:** 10,464 images with YOLO-format labels
- **Layout (raw):** flat folders, `GarbageDataset/images/` and `GarbageDataset/labels/`
- **Source:** [add source / license / link]

## Data Preparation Pipeline

The prep script turns the raw flat dataset into a clean, split dataset ready for training:

1. **Validate labels**: check that every image has a matching label file and that each line is a valid YOLO annotation (valid class ID, coordinates normalized to [0, 1]).
2. **Remove near-duplicates**: perceptual hashing (pHash) with a Hamming distance threshold of ≤ 2. This flagged 27 near-duplicate pairs, one image from each pair is dropped.
3. **Stratified split (70 / 15 / 15)**: train/val/test split using scikit-learn's `train_test_split`, stratified on each image's rarest class so minority classes are represented in every split.
4. **Generate `data.yaml`**: dataset config with paths and class names for YOLO training.

### Output structure

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

### Run

```bash
python prepare_dataset.py --src GarbageDataset --dst dataset --seed 42
```

> Replace the script name and arguments with your actual ones.

## Installation

```bash
git clone [repo-url]
cd [repo-name]
pip install -r requirements.txt
```

Main dependencies: `ultralytics`, `scikit-learn`, `imagehash`, `Pillow`, `numpy`.

## Training

```bash
yolo detect train data=dataset/data.yaml model=[yolo-model].pt epochs=[N] imgsz=[640]
```

## Results

| Model | mAP@50 | mAP@50-95 | Precision | Recall |
|-------|--------|-----------|-----------|--------|
| [model] | – | – | – | – |

[Add training curves, confusion matrix, and a few sample predictions here.]

## Notes and Design Decisions

- Grouped splitting was skipped in favor of a leaner pipeline; near-duplicates are removed before the split to limit train/test leakage.
- Stratification uses scikit-learn on each image's rarest class instead of an iterative-stratification package, to keep dependencies minimal.

## Author

Rahul Kasaragod Vishal, M.Sc. Artificial Intelligence, THWS Würzburg-Schweinfurt

## License

[Add license. Check the dataset license too.]
