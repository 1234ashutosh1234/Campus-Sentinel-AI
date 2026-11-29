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
DEFAULT_DATASET = ROOT / "datasets" / "custom_exam_detector_v4"
EXPECTED_CLASSES = {
    0: "mobile_phone",
    1: "smartwatch",
    2: "traditional_looking_watch",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label_file(path: Path):
    counts = Counter()
    rows = 0
    errors = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        rows += 1
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path}:{line_no}: expected exactly 5 fields, got {len(parts)}")
            continue
        try:
            class_float = float(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            errors.append(f"{path}:{line_no}: non-numeric value")
            continue
        if not class_float.is_integer():
            errors.append(f"{path}:{line_no}: class ID is not an integer")
            continue
        class_id = int(class_float)
        if class_id not in EXPECTED_CLASSES:
            errors.append(f"{path}:{line_no}: unexpected class ID {class_id}")
            continue
        if not all(math.isfinite(v) for v in coords):
            errors.append(f"{path}:{line_no}: non-finite coordinates")
            continue
        cx, cy, width, height = coords
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            errors.append(f"{path}:{line_no}: coordinates outside normalized YOLO range")
            continue
        tolerance = 1e-4
        if (cx - width / 2 < -tolerance or cx + width / 2 > 1 + tolerance or
                cy - height / 2 < -tolerance or cy + height / 2 > 1 + tolerance):
            errors.append(f"{path}:{line_no}: bounding box extends outside image boundaries")
            continue
        counts[class_id] += 1
    return counts, rows, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only integrity audit for Campus Sentinel Dataset V4")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    dataset = args.dataset.resolve()

    print("=" * 68)
    print("CAMPUS SENTINEL AI - DATASET V4 INTEGRITY AUDIT")
    print("=" * 68)
    print(f"Dataset: {dataset}")

    if not dataset.is_dir():
        fail(f"Dataset folder does not exist: {dataset}")

    yaml_path = dataset / "data.yaml"
    summary_path = dataset / "reports" / "build_summary.json"
    if not yaml_path.is_file():
        fail(f"Missing data.yaml: {yaml_path}")
    if not summary_path.is_file():
        fail(f"Missing build summary: {summary_path}")

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = config.get("names", {})
    if isinstance(names, list):
        parsed_names = {i: name for i, name in enumerate(names)}
    elif isinstance(names, dict):
        parsed_names = {int(k): v for k, v in names.items()}
    else:
        fail("data.yaml 'names' must be a list or mapping")
    if parsed_names != EXPECTED_CLASSES:
        fail(f"Class mapping mismatch. Found: {parsed_names}; expected: {EXPECTED_CLASSES}")
    if int(config.get("nc", -1)) != 3:
        fail(f"Expected nc: 3 in data.yaml, found {config.get('nc')!r}")

    yaml_root = Path(config.get("path", "."))
    if not yaml_root.is_absolute():
        yaml_root = (dataset / yaml_root).resolve()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_images = summary.get("images_copied_by_split", {})
    expected_boxes = summary.get("output_boxes_by_split_and_class", {})

    total_images = 0
    total_boxes = Counter()
    total_empty = 0
    all_hashes = defaultdict(list)
    all_errors = []
    unreadable = []
    split_counts = {}

    for split in SPLITS:
        image_dir = yaml_root / config["train" if split == "train" else "val" if split == "valid" else "test"]
        label_dir = dataset / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            fail(f"Missing split folders for {split}: {image_dir} or {label_dir}")

        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        missing_labels = sorted(image_stems - label_stems)
        orphan_labels = sorted(label_stems - image_stems)
        if missing_labels:
            all_errors.append(f"{split}: {len(missing_labels)} images have no label file; examples: {missing_labels[:5]}")
        if orphan_labels:
            all_errors.append(f"{split}: {len(orphan_labels)} orphan label files; examples: {orphan_labels[:5]}")

        split_boxes = Counter()
        empty_labels = 0
        for image_path in images:
            try:
                with Image.open(image_path) as im:
                    im.verify()
            except Exception as exc:
                unreadable.append(f"{image_path}: {exc}")

            try:
                file_hash = sha256_file(image_path)
                all_hashes[file_hash].append((split, image_path.name))
            except OSError as exc:
                all_errors.append(f"Cannot read image bytes {image_path}: {exc}")

            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                continue
            counts, rows, errors = parse_label_file(label_path)
            split_boxes.update(counts)
            all_errors.extend(errors)
            if rows == 0:
                empty_labels += 1

        split_counts[split] = (len(images), split_boxes, empty_labels, len(labels))
        total_images += len(images)
        total_boxes.update(split_boxes)
        total_empty += empty_labels

        expected_count = expected_images.get(split)
        if expected_count is not None and len(images) != int(expected_count):
            all_errors.append(f"{split}: image count {len(images)} does not match build summary {expected_count}")
        for class_id, class_name in EXPECTED_CLASSES.items():
            key = f"{split}_{class_id}_{class_name}"
            expected = expected_boxes.get(key)
            if expected is not None and split_boxes[class_id] != int(expected):
                all_errors.append(
                    f"{split}: class {class_id} count {split_boxes[class_id]} does not match summary {expected}"
                )

    cross_split_duplicates = []
    for digest, entries in all_hashes.items():
        if len({split for split, _ in entries}) > 1:
            cross_split_duplicates.append(entries)

    print("\nDATASET SUMMARY")
    print("-" * 68)
    for split in SPLITS:
        image_count, boxes, empty_labels, label_count = split_counts[split]
        print(f"{split}: {image_count} images | {label_count} label files | {empty_labels} empty labels")
        for class_id, class_name in EXPECTED_CLASSES.items():
            print(f"  {class_id} {class_name}: {boxes[class_id]} boxes")
    print(f"TOTAL: {total_images} images | {sum(total_boxes.values())} boxes | {total_empty} empty labels")
    print(f"Excluded images recorded in build summary: {summary.get('images_excluded', 'unknown')}")

    if cross_split_duplicates:
        print(f"\nWARNING: {len(cross_split_duplicates)} exact-image hash groups occur across different splits.")
        for entries in cross_split_duplicates[:10]:
            print("  " + " | ".join(f"{split}/{name}" for split, name in entries))

    if unreadable:
        all_errors.extend(f"Unreadable image: {item}" for item in unreadable)

    if all_errors:
        print(f"\nAUDIT FAILED: {len(all_errors)} issue(s)")
        for item in all_errors[:50]:
            print(f"  - {item}")
        if len(all_errors) > 50:
            print(f"  ... plus {len(all_errors) - 50} more")
        print("Do not start training until these issues are reviewed.")
        return 1

    if cross_split_duplicates:
        print("\nAUDIT PASSED WITH WARNING: exact duplicates across splits need manual review before benchmarking.")
        return 0

    print("\nAUDIT PASSED: YAML, image/label pairing, class IDs, box coordinates, image readability, and build-summary counts are consistent.")
    print("No files were modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nAUDIT STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
