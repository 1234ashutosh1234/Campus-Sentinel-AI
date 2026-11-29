"""Build Campus Sentinel AI V5 dataset (two classes, conservative watch policy).

Source:
    datasets/custom_exam_detector_v3

Review inputs:
    data/hard_examples/watch_source_review.csv
    data/hard_examples/watch_valid_review.csv
    data/hard_examples/watch_test_review.csv
    data/hard_examples/watch_box_review.csv

Output:
    datasets/custom_exam_detector_v5

Classes:
    0 = mobile_phone
    1 = smartwatch

Policy:
- Copy V3 into a new folder; never modify V1/V2/V3 or any model checkpoint.
- Keep a source watch_ image only when its image-level decision is smartwatch
  AND every per-box decision (for multi-box images) is smartwatch.
- Exclude the complete image if any watch decision is traditional-looking,
  ambiguous, remove/invalid, or incorrect/unusable. This avoids leaving an
  unlabelled watch visible in an otherwise retained image.
- Use the image-level decision for single-watch-box images. If a per-box review
  exists for a single-box image, it must agree with the image-level decision.
- Exclude six previously flagged hard-negative examples until their contents
  have been independently verified: negative_0003, 0012, 0015, 0016, 0017, 0018.
- Retain other V3 images (including verified phone/watch hard examples and
  the other negative scenes) with their existing two-class labels.
- This is a visual-review dataset. A visual label is not proof of a watch's
  electronics. A high model confidence is not proof either; use human review.

Run:
    python scripts\\build_phone_watch_v5.py --dry-run
    python scripts\\build_phone_watch_v5.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets" / "custom_exam_detector_v3"
DEFAULT_OUTPUT = ROOT / "datasets" / "custom_exam_detector_v5"

IMAGE_REVIEW_FILES = {
    "train": ROOT / "data" / "hard_examples" / "watch_source_review.csv",
    "valid": ROOT / "data" / "hard_examples" / "watch_valid_review.csv",
    "test": ROOT / "data" / "hard_examples" / "watch_test_review.csv",
}
BOX_REVIEW_FILE = ROOT / "data" / "hard_examples" / "watch_box_review.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "mobile_phone", 1: "smartwatch"}
# These were previously flagged as false detections / visually uncertain watch items.
SUSPICIOUS_NEGATIVE_IDS = {"0003", "0012", "0015", "0016", "0017", "0018"}


def say(message: str = "") -> None:
    print(message, flush=True)


def norm_col(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_column(columns: list[str], aliases: tuple[str, ...], file_path: Path) -> str:
    by_normalised = {norm_col(c): c for c in columns}
    for alias in aliases:
        if alias in by_normalised:
            return by_normalised[alias]
    raise ValueError(
        f"Missing expected column in {file_path.name}.\n"
        f"Columns found: {columns}\nExpected one of: {aliases}"
    )


def normalise_filename(value: object) -> str:
    if value is None or not str(value).strip():
        raise ValueError("A review CSV contains an empty filename.")
    return Path(str(value).strip().replace("\\", "/")).name


def normalise_decision(value: object) -> str:
    raw = norm_col(value)
    if raw in {
        "smartwatch", "smart_watch", "confirmed_smartwatch", "confirmed_smart_watch"
    }:
        return "smartwatch"
    if raw in {
        "traditional_looking_watch", "traditional_looking", "traditional_watch",
        "traditional", "analog_watch", "analogue_watch"
    }:
        return "traditional_looking_watch"
    if raw in {
        "incorrect_or_unusable", "incorrect", "unusable", "invalid", "remove",
        "ambiguous", "exclude"
    }:
        return "exclude"
    raise ValueError(f"Unrecognised review decision: {value!r}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required review CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Review CSV is empty or has no header: {path}")
        return [dict(row) for row in reader]


def read_image_review(split: str, path: Path) -> dict[str, str]:
    rows = read_csv_rows(path)
    columns = list(rows[0].keys()) if rows else []
    if not columns:
        raise ValueError(f"Image review CSV has no data rows: {path}")
    filename_col = find_column(
        columns,
        ("filename", "file_name", "image_filename", "image_file", "image", "path"),
        path,
    )
    decision_col = find_column(
        columns,
        ("decision", "review_decision", "classification", "class_name", "label", "result"),
        path,
    )
    split_col = next((c for c in columns if norm_col(c) in {"split", "dataset_split"}), None)

    result: dict[str, str] = {}
    for row in rows:
        if split_col:
            row_split = str(row.get(split_col, "")).strip().lower()
            if row_split and row_split != split:
                continue
        filename = normalise_filename(row.get(filename_col))
        decision = normalise_decision(row.get(decision_col))
        previous = result.get(filename)
        if previous is not None and previous != decision:
            raise ValueError(f"Conflicting image review rows for {split}/{filename} in {path.name}")
        result[filename] = decision
    if not result:
        raise ValueError(f"No usable review rows found for split={split} in {path}")
    return result


def read_box_review(path: Path) -> dict[tuple[str, str], dict[int, dict[str, Any]]]:
    rows = read_csv_rows(path)
    columns = list(rows[0].keys()) if rows else []
    if not columns:
        raise ValueError(f"Per-box review CSV has no data rows: {path}")

    split_col = find_column(columns, ("split", "dataset_split"), path)
    filename_col = find_column(
        columns,
        ("filename", "file_name", "image_filename", "image_file", "image", "path"),
        path,
    )
    line_col = find_column(columns, ("line_index", "label_line_index", "line"), path)
    decision_col = find_column(columns, ("decision", "review_decision", "class_name", "label", "result"), path)
    coord_cols = {
        "cx": find_column(columns, ("cx", "center_x", "x"), path),
        "cy": find_column(columns, ("cy", "center_y", "y"), path),
        "width": find_column(columns, ("width", "w", "box_width"), path),
        "height": find_column(columns, ("height", "h", "box_height"), path),
    }

    result: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        split = str(row.get(split_col, "")).strip().lower()
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Invalid split in {path.name}: {split!r}")
        filename = normalise_filename(row.get(filename_col))
        try:
            line_index = int(row.get(line_col, ""))
            coords = {name: float(row.get(col, "")) for name, col in coord_cols.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid line index/coordinates for {split}/{filename} in {path.name}") from exc
        key = (split, filename)
        if line_index in result[key]:
            raise ValueError(f"Duplicate per-box review: {split}/{filename}, line {line_index}")
        result[key][line_index] = {
            "decision": normalise_decision(row.get(decision_col)),
            "coords": coords,
        }
    return dict(result)


def parse_label_line(line: str, where: str) -> tuple[int, list[str]]:
    fields = line.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Expected exactly 5 YOLO fields in {where}; got {len(fields)}: {line!r}")
    try:
        class_id = int(fields[0])
        coords = [float(v) for v in fields[1:]]
    except ValueError as exc:
        raise ValueError(f"Invalid numeric YOLO label in {where}: {line!r}") from exc
    if class_id not in CLASS_NAMES:
        raise ValueError(f"Unexpected source class ID {class_id} in {where}; V3 must use 0 and 1 only")
    cx, cy, width, height = coords
    if not all(0.0 <= value <= 1.0 for value in coords):
        raise ValueError(f"YOLO coordinates outside [0,1] in {where}: {line!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"Zero/negative box size in {where}: {line!r}")
    if cx - width / 2 < -0.001 or cy - height / 2 < -0.001 or cx + width / 2 > 1.001 or cy + height / 2 > 1.001:
        raise ValueError(f"Bounding box extends outside image in {where}: {line!r}")
    return class_id, fields


def check_box_match(fields: list[str], review: dict[str, Any], where: str) -> None:
    actual = [float(value) for value in fields[1:5]]
    expected = [review["coords"][name] for name in ("cx", "cy", "width", "height")]
    for a, b, name in zip(actual, expected, ("cx", "cy", "width", "height")):
        if abs(a - b) > 1e-5:
            raise ValueError(
                f"Review/source box mismatch for {where} ({name}): source={a}, review={b}. "
                "Stop: the review CSV may belong to a different dataset revision."
            )


def suspicious_negative_reason(filename: str) -> str | None:
    stem = Path(filename).stem.lower()
    for negative_id in SUSPICIOUS_NEGATIVE_IDS:
        if re.search(rf"(?:^|_)negative_{negative_id}(?:_|$)", stem):
            return f"previously flagged hard-negative frame negative_{negative_id}; verify before reuse"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a conservative two-class Campus Sentinel V5 dataset.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="V3 source dataset folder")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New V5 output dataset folder")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report only; do not copy files")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    say("=" * 68)
    say("CAMPUS SENTINEL AI - BUILD DATASET V5")
    say("=" * 68)
    say(f"Source: {source}")
    say(f"Output: {output}")
    say("Classes: 0 mobile_phone | 1 smartwatch")
    say("Policy: keep watch images only when all review decisions confirm smartwatch")

    if not source.is_dir():
        raise FileNotFoundError(f"V3 source dataset not found: {source}")
    if output.exists():
        raise FileExistsError(f"V5 output already exists; nothing was overwritten: {output}")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Source and output paths must be separate, non-nested folders.")

    box_reviews = read_box_review(BOX_REVIEW_FILE)
    image_reviews = {split: read_image_review(split, path) for split, path in IMAGE_REVIEW_FILES.items()}

    plans: dict[str, list[tuple[Path, list[str]]]] = {}
    excluded: list[dict[str, str]] = []
    excluded_counts = Counter()
    class_counts = Counter()
    retained_watch_images = Counter()
    retained_non_watch_images = Counter()
    suspicious_negative_excluded = Counter()
    used_box_rows: set[tuple[str, str, int]] = set()
    used_image_rows: set[tuple[str, str]] = set()

    for split in ("train", "valid", "test"):
        image_dir = source / split / "images"
        label_dir = source / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing V3 folders for {split}: {image_dir} | {label_dir}")

        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"No images found in {image_dir}")

        label_names = {p.name for p in label_dir.glob("*.txt") if p.is_file()}
        expected_labels = {f"{p.stem}.txt" for p in images}
        missing_labels = sorted(expected_labels - label_names)
        orphan_labels = sorted(label_names - expected_labels)
        if missing_labels or orphan_labels:
            raise ValueError(
                f"Image/label pairing problem in {split}. Missing labels: {missing_labels[:5]}; "
                f"orphan labels: {orphan_labels[:5]}"
            )

        split_plan: list[tuple[Path, list[str]]] = []
        split_image_reviews = image_reviews[split]

        for image_path in images:
            filename = image_path.name
            label_path = label_dir / f"{image_path.stem}.txt"
            original_lines = label_path.read_text(encoding="utf-8-sig").splitlines()
            parsed: list[tuple[int, list[str]] | None] = []
            watch_line_indexes: list[int] = []

            for line_index, line in enumerate(original_lines):
                if not line.strip():
                    parsed.append(None)
                    continue
                class_id, fields = parse_label_line(line, f"{split}/{filename}, line {line_index}")
                parsed.append((class_id, fields))
                class_counts[("source", split, class_id)] += 1
                if class_id == 1 and filename.lower().startswith("watch_"):
                    watch_line_indexes.append(line_index)

            is_source_watch = filename.lower().startswith("watch_")
            if is_source_watch:
                img_decision = split_image_reviews.get(filename)
                if img_decision is None:
                    raise ValueError(f"No image-level review row for {split}/{filename}")
                used_image_rows.add((split, filename))
                if not watch_line_indexes:
                    raise ValueError(f"Watch source image has no class-1 box: {split}/{filename}")

                reason: str | None = None
                if img_decision != "smartwatch":
                    reason = f"image-level review is {img_decision}, not confirmed smartwatch"

                reviewed_boxes = box_reviews.get((split, filename), {})
                expected_lines = set(watch_line_indexes)
                if len(watch_line_indexes) > 1 and set(reviewed_boxes) != expected_lines:
                    raise ValueError(
                        f"Per-box review coverage mismatch for {split}/{filename}. "
                        f"Expected lines {sorted(expected_lines)}, found {sorted(reviewed_boxes)}"
                    )
                if reviewed_boxes:
                    if set(reviewed_boxes) != expected_lines:
                        raise ValueError(
                            f"Per-box rows do not exactly match watch boxes for {split}/{filename}. "
                            f"Expected {sorted(expected_lines)}, found {sorted(reviewed_boxes)}"
                        )
                    for line_index, review in reviewed_boxes.items():
                        item = parsed[line_index]
                        if item is None:
                            raise ValueError(f"Per-box review points to blank label line: {split}/{filename}:{line_index}")
                        source_class, fields = item
                        if source_class != 1:
                            raise ValueError(f"Per-box review points to non-watch class at {split}/{filename}:{line_index}")
                        check_box_match(fields, review, f"{split}/{filename}, line {line_index}")
                        used_box_rows.add((split, filename, line_index))
                        if review["decision"] != "smartwatch":
                            reason = (
                                f"per-box review includes {review['decision']} at label line {line_index}; "
                                "whole image excluded to avoid an unlabelled watch"
                            )
                else:
                    if len(watch_line_indexes) != 1:
                        raise ValueError(f"Expected per-box reviews for multi-watch image {split}/{filename}")
                    # Single-box images use the image-level decision; any contrary decision excludes it.

                if reason:
                    excluded.append({"split": split, "filename": filename, "reason": reason})
                    excluded_counts[(split, reason.split(";")[0])] += 1
                    continue

                retained_watch_images[split] += 1

            else:
                negative_reason = suspicious_negative_reason(filename)
                if negative_reason:
                    excluded.append({"split": split, "filename": filename, "reason": negative_reason})
                    excluded_counts[(split, "flagged_negative")] += 1
                    suspicious_negative_excluded[split] += 1
                    continue
                retained_non_watch_images[split] += 1

            # Copy all original V3 annotations unchanged for retained images.
            # For source watch_ photos, every class-1 box has been human-reviewed as smartwatch.
            final_lines = [line.strip() for line in original_lines if line.strip()]
            for line_index, line in enumerate(final_lines):
                class_id, _ = parse_label_line(line, f"V5 {split}/{filename}, output line {line_index}")
                class_counts[("output", split, class_id)] += 1
            split_plan.append((image_path, final_lines))

        plans[split] = split_plan

    # Every row in each review CSV must match a source watch image/box.
    unused_image_rows = {
        (split, filename)
        for split, rows in image_reviews.items()
        for filename in rows
        if (split, filename) not in used_image_rows
    }
    if unused_image_rows:
        raise ValueError(f"{len(unused_image_rows)} image-review rows did not match V3 watch images. Examples: {sorted(unused_image_rows)[:8]}")

    unused_box_rows = {
        (split, filename, line_index)
        for (split, filename), records in box_reviews.items()
        for line_index in records
        if (split, filename, line_index) not in used_box_rows
    }
    if unused_box_rows:
        raise ValueError(f"{len(unused_box_rows)} per-box review rows did not match V3 watch boxes. Examples: {sorted(unused_box_rows)[:8]}")

    # Ensure each split retains at least some images and both classes across the dataset.
    for split in ("train", "valid", "test"):
        if not plans[split]:
            raise ValueError(f"No images remain in {split} after conservative filtering")
    if class_counts[("output", "train", 1)] == 0 or class_counts[("output", "train", 0)] == 0:
        raise ValueError("V5 training split must contain both mobile_phone and smartwatch boxes")
    if class_counts[("output", "valid", 1)] == 0 or class_counts[("output", "test", 1)] == 0:
        raise ValueError("V5 validation and test splits must both retain smartwatch boxes")

    say("\nVALIDATION SUMMARY")
    say("-" * 68)
    for split in ("train", "valid", "test"):
        phone_count = class_counts[("output", split, 0)]
        watch_count = class_counts[("output", split, 1)]
        say(
            f"{split}: {len(plans[split])} images | "
            f"mobile_phone={phone_count} boxes | smartwatch={watch_count} boxes"
        )
        say(f"  retained source watch images: {retained_watch_images[split]}")
        say(f"  retained other images: {retained_non_watch_images[split]}")
        say(f"  flagged negative frames excluded: {suspicious_negative_excluded[split]}")

    say(f"\nTotal images ready: {sum(len(v) for v in plans.values())}")
    say(f"Total images excluded: {len(excluded)}")
    split_names = ("train", "valid", "test")
    source_phone_total = sum(class_counts[("source", split, 0)] for split in split_names)
    source_watch_total = sum(class_counts[("source", split, 1)] for split in split_names)
    output_phone_total = sum(class_counts[("output", split, 0)] for split in split_names)
    output_watch_total = sum(class_counts[("output", split, 1)] for split in split_names)
    say(f"Source boxes: phone={source_phone_total}, watch={source_watch_total}")
    say(f"Output boxes: phone={output_phone_total}, watch={output_watch_total}")
    for item in excluded:
        say(f"  EXCLUDE | {item['split']} | {item['filename']} | {item['reason']}")

    if args.dry_run:
        say("\nDRY RUN PASSED - no files were copied or modified.")
        say("Next command after reviewing this summary:")
        say("python scripts\\build_phone_watch_v5.py")
        return 0

    output.mkdir(parents=True, exist_ok=False)
    try:
        for split in ("train", "valid", "test"):
            out_images = output / split / "images"
            out_labels = output / split / "labels"
            out_images.mkdir(parents=True, exist_ok=True)
            out_labels.mkdir(parents=True, exist_ok=True)
            for image_path, label_lines in plans[split]:
                shutil.copy2(image_path, out_images / image_path.name)
                label_out = out_labels / f"{image_path.stem}.txt"
                label_out.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

        # Absolute dataset root prevents the relative-path issue seen in V4 training.
        data_config = {
            "path": output.resolve().as_posix(),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": 2,
            "names": {0: "mobile_phone", 1: "smartwatch"},
        }
        with (output / "data.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(data_config, handle, sort_keys=False, allow_unicode=True)

        reports = output / "reports"
        reports.mkdir(exist_ok=True)
        with (reports / "excluded_images.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["split", "filename", "reason"])
            writer.writeheader()
            writer.writerows(excluded)

        summary = {
            "version": "V5",
            "source": str(source),
            "output": str(output),
            "class_names": CLASS_NAMES,
            "policy": "Keep source watch images only when image-level and all applicable per-box reviews say smartwatch.",
            "suspicious_negative_ids_excluded": sorted(SUSPICIOUS_NEGATIVE_IDS),
            "images_copied_by_split": {split: len(plans[split]) for split in plans},
            "retained_source_watch_images_by_split": dict(retained_watch_images),
            "retained_other_images_by_split": dict(retained_non_watch_images),
            "flagged_negative_frames_excluded_by_split": dict(suspicious_negative_excluded),
            "images_excluded": len(excluded),
            "excluded_images": excluded,
            "output_boxes_by_split": {
                split: {
                    "mobile_phone": class_counts[("output", split, 0)],
                    "smartwatch": class_counts[("output", split, 1)],
                }
                for split in ("train", "valid", "test")
            },
            "note": "Visual confirmation is not proof of hardware identity; human review is required before any real-world action.",
        }
        (reports / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    except Exception:
        # Remove only the incomplete new V5 output, never any existing dataset.
        shutil.rmtree(output, ignore_errors=True)
        raise

    say("\nV5 DATASET CREATED")
    say(f"Output: {output}")
    say(f"Dataset YAML: {output / 'data.yaml'}")
    say(f"Build summary: {output / 'reports' / 'build_summary.json'}")
    say("V1, V2, V3, V4 and all model checkpoints were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nV5 BUILD STOPPED. Existing datasets and model checkpoints were not modified.", file=sys.stderr)
        print(f"Reason: {exc}", file=sys.stderr)
        raise SystemExit(1)
