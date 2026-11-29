from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "custom_exam_detector_v5"
EXPECTED_CLASSES = {0: "mobile_phone", 1: "smartwatch"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def stop(message: str) -> None:
    raise RuntimeError(message)


def parse_names(raw_names):
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        try:
            return {int(k): str(v) for k, v in raw_names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid class mapping in data.yaml: {raw_names!r}") from exc
    raise ValueError("data.yaml 'names' must be a list or dictionary")


def parse_label_file(path: Path):
    counts = Counter()
    nonempty_rows = 0
    errors = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        nonempty_rows += 1
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path}:{line_no}: expected exactly 5 YOLO fields, got {len(parts)}")
            continue
        try:
            class_value = float(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"{path}:{line_no}: non-numeric label value")
            continue
        if not math.isfinite(class_value) or not class_value.is_integer():
            errors.append(f"{path}:{line_no}: class ID must be a finite integer")
            continue
        class_id = int(class_value)
        if class_id not in EXPECTED_CLASSES:
            errors.append(f"{path}:{line_no}: unexpected class ID {class_id}; V5 allows only 0 and 1")
            continue
        if not all(math.isfinite(value) for value in coords):
            errors.append(f"{path}:{line_no}: non-finite bounding-box value")
            continue
        cx, cy, width, height = coords
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            errors.append(f"{path}:{line_no}: coordinates outside normalized YOLO range")
            continue
        tolerance = 1e-4
        if (cx - width / 2 < -tolerance or cx + width / 2 > 1 + tolerance or
                cy - height / 2 < -tolerance or cy + height / 2 > 1 + tolerance):
            errors.append(f"{path}:{line_no}: bounding box extends outside image")
            continue
        counts[class_id] += 1
    return counts, nonempty_rows, errors


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only integrity audit for Campus Sentinel V5 dataset")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="V5 dataset folder")
    args = parser.parse_args()
    dataset = args.dataset.resolve()

    print("=" * 68)
    print("CAMPUS SENTINEL AI - DATASET V5 INTEGRITY AUDIT")
    print("=" * 68)
    print(f"Dataset: {dataset}")

    if not dataset.is_dir():
        stop(f"V5 dataset folder does not exist: {dataset}")

    yaml_path = dataset / "data.yaml"
    summary_path = dataset / "reports" / "build_summary.json"
    excluded_path = dataset / "reports" / "excluded_images.csv"
    for required in (yaml_path, summary_path, excluded_path):
        if not required.is_file():
            stop(f"Required build output is missing: {required}")

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        stop("data.yaml must contain a YAML mapping")
    names = parse_names(config.get("names"))
    if names != EXPECTED_CLASSES:
        stop(f"Class mapping mismatch. Found {names}; expected {EXPECTED_CLASSES}")
    if int(config.get("nc", -1)) != 2:
        stop(f"Expected nc=2, found {config.get('nc')!r}")

    data_root_raw = config.get("path")
    if not data_root_raw:
        stop("data.yaml is missing the dataset 'path'")
    data_root = Path(str(data_root_raw))
    if not data_root.is_absolute():
        data_root = (dataset / data_root).resolve()
    if data_root != dataset:
        stop(f"YAML dataset root does not point to this V5 folder: {data_root}")

    split_paths = {
        "train": config.get("train"),
        "valid": config.get("val"),
        "test": config.get("test"),
    }
    if any(not value for value in split_paths.values()):
        stop("data.yaml must define train, val and test image paths")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("version") != "V5":
        stop(f"Build summary version should be V5; found {summary.get('version')!r}")
    expected_images = summary.get("images_copied_by_split", {})
    expected_boxes = summary.get("output_boxes_by_split", {})

    # Check excluded report count against JSON summary.
    with excluded_path.open("r", encoding="utf-8-sig", newline="") as handle:
        import csv
        excluded_rows = list(csv.DictReader(handle))
    summary_excluded = int(summary.get("images_excluded", -1))
    if len(excluded_rows) != summary_excluded:
        stop(f"Excluded report has {len(excluded_rows)} rows but build summary says {summary_excluded}")

    total_images = 0
    total_boxes = Counter()
    total_empty_labels = 0
    split_report = {}
    errors = []
    hashes = defaultdict(list)

    for split in SPLITS:
        image_dir = (data_root / str(split_paths[split])).resolve()
        label_dir = dataset / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            stop(f"Missing {split} folders: {image_dir} or {label_dir}")

        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        labels = sorted(p for p in label_dir.glob("*.txt") if p.is_file())
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        missing = sorted(image_stems - label_stems)
        orphan = sorted(label_stems - image_stems)
        if missing:
            errors.append(f"{split}: {len(missing)} images missing labels; examples: {missing[:5]}")
        if orphan:
            errors.append(f"{split}: {len(orphan)} orphan label files; examples: {orphan[:5]}")

        split_boxes = Counter()
        empty_labels = 0
        for image_path in images:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:
                errors.append(f"Unreadable image {image_path}: {exc}")

            try:
                hashes[file_sha256(image_path)].append((split, image_path.name))
            except OSError as exc:
                errors.append(f"Cannot read image bytes {image_path}: {exc}")

            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                continue
            counts, rows, label_errors = parse_label_file(label_path)
            split_boxes.update(counts)
            errors.extend(label_errors)
            if rows == 0:
                empty_labels += 1

        expected_count = expected_images.get(split)
        if expected_count is None or len(images) != int(expected_count):
            errors.append(f"{split}: found {len(images)} images; build summary expects {expected_count!r}")

        expected_split_boxes = expected_boxes.get(split, {})
        for class_id, class_name in EXPECTED_CLASSES.items():
            expected_value = expected_split_boxes.get(class_name)
            if expected_value is None or split_boxes[class_id] != int(expected_value):
                errors.append(
                    f"{split}: {class_name} count {split_boxes[class_id]} does not match summary {expected_value!r}"
                )

        split_report[split] = (len(images), len(labels), empty_labels, split_boxes)
        total_images += len(images)
        total_boxes.update(split_boxes)
        total_empty_labels += empty_labels

    duplicate_groups = [entries for entries in hashes.values() if len({s for s, _ in entries}) > 1]

    print("\nDATASET SUMMARY")
    print("-" * 68)
    for split in SPLITS:
        image_count, label_count, empty_count, counts = split_report[split]
        print(f"{split}: {image_count} images | {label_count} label files | {empty_count} empty labels")
        for class_id, class_name in EXPECTED_CLASSES.items():
            print(f"  {class_id} {class_name}: {counts[class_id]} boxes")
    print(f"TOTAL: {total_images} images | {sum(total_boxes.values())} boxes | {total_empty_labels} empty labels")
    print(f"Excluded images: {summary_excluded}")
    print(f"Excluded-image report rows: {len(excluded_rows)}")

    if errors:
        print(f"\nAUDIT FAILED: {len(errors)} issue(s)")
        for error in errors[:50]:
            print(f"  - {error}")
        if len(errors) > 50:
            print(f"  ... plus {len(errors) - 50} more")
        print("Do not start training until the issues are fixed.")
        return 1

    if duplicate_groups:
        print(f"\nWARNING: {len(duplicate_groups)} exact-image duplicate group(s) occur across different splits.")
        for entries in duplicate_groups[:10]:
            print("  " + " | ".join(f"{split}/{name}" for split, name in entries))
        print("Review duplicates before using test metrics as an independent benchmark.")

    print("\nAUDIT PASSED: V5 YAML, image/label pairing, two-class IDs, bounding boxes, image readability, and build-summary counts are consistent.")
    if duplicate_groups:
        print("Audit passed with a duplicate-split warning. No files were modified.")
    else:
        print("No cross-split exact image duplicates found. No files were modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nAUDIT STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
