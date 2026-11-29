"""
Build Campus Sentinel AI Dataset V4 with three watch/object classes.

Source:
    datasets/custom_exam_detector_v3
    (keeps the V2/V3 hard examples and negative images)

Review inputs:
    data/hard_examples/watch_source_review.csv
    data/hard_examples/watch_valid_review.csv
    data/hard_examples/watch_test_review.csv
    data/hard_examples/watch_box_review.csv

Output:
    datasets/custom_exam_detector_v4

Class IDs:
    0 = mobile_phone
    1 = smartwatch
    2 = traditional_looking_watch

Safety:
- Does not modify V1/V2/V3 datasets or model weights.
- Stops if required review data, images, labels, or box references do not match.
- Excludes an entire image if any of its watch boxes is ambiguous/invalid,
  or its image-level review marks it incorrect/unusable.
- Uses image-level decisions only for images with exactly one watch box.
- Requires the per-box CSV to cover every watch box in each multi-box image.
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

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets" / "custom_exam_detector_v3"
DEFAULT_OUTPUT = ROOT / "datasets" / "custom_exam_detector_v4"

IMAGE_REVIEW_FILES = {
    "train": ROOT / "data" / "hard_examples" / "watch_source_review.csv",
    "valid": ROOT / "data" / "hard_examples" / "watch_valid_review.csv",
    "test": ROOT / "data" / "hard_examples" / "watch_test_review.csv",
}
BOX_REVIEW_FILE = ROOT / "data" / "hard_examples" / "watch_box_review.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["mobile_phone", "smartwatch", "traditional_looking_watch"]


def say(message: str) -> None:
    print(message, flush=True)


def normalise_column(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_column(df: pd.DataFrame, aliases: tuple[str, ...], file_path: Path) -> str:
    columns = {normalise_column(c): c for c in df.columns}
    for alias in aliases:
        if alias in columns:
            return columns[alias]
    raise ValueError(
        f"Could not identify a required column in {file_path.name}.\n"
        f"Columns found: {list(df.columns)}\n"
        f"Expected one of: {aliases}"
    )


def normalise_filename(value: object) -> str:
    if pd.isna(value):
        raise ValueError("Review CSV contains an empty filename.")
    # Review files may store a full path; only the original image basename is needed.
    return Path(str(value).strip().replace("\\", "/")).name


def normalise_review_decision(value: object) -> str:
    if pd.isna(value):
        return "unknown"
    s = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")

    if s in {
        "smartwatch",
        "confirmed_smartwatch",
        "confirmed_smart_watch",
        "smart_watch",
    }:
        return "smartwatch"

    if s in {
        "traditional_looking_watch",
        "traditional_looking",
        "traditional_watch",
        "traditional",
    }:
        return "traditional_looking_watch"

    if s in {
        "incorrect_or_unusable",
        "incorrect",
        "unusable",
        "invalid",
        "remove",
        "ambiguous",
    }:
        return "exclude"

    return "unknown"


def read_image_review(split: str, file_path: Path) -> dict[str, str]:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Missing image-level review CSV for {split}:\n{file_path}"
        )

    df = pd.read_csv(file_path)
    filename_col = find_column(
        df,
        ("filename", "file_name", "image_filename", "image_file", "image", "path"),
        file_path,
    )
    decision_col = find_column(
        df,
        ("decision", "review_decision", "classification", "class_name", "label", "result"),
        file_path,
    )

    # Some versions of the review scripts may include a split column; if present,
    # only rows for the requested split are used.
    split_col = None
    for col in df.columns:
        if normalise_column(col) in {"split", "dataset_split"}:
            split_col = col
            break

    result: dict[str, str] = {}
    for _, row in df.iterrows():
        if split_col is not None:
            row_split = str(row[split_col]).strip().lower()
            if row_split and row_split != split:
                continue

        filename = normalise_filename(row[filename_col])
        decision = normalise_review_decision(row[decision_col])

        if decision == "unknown":
            raise ValueError(
                f"Unrecognised image-level decision in {file_path.name}: "
                f"{filename} -> {row[decision_col]!r}"
            )
        if filename in result and result[filename] != decision:
            raise ValueError(
                f"Conflicting image-level decisions for {split}/{filename}."
            )
        result[filename] = decision

    return result


def read_box_review(file_path: Path) -> dict[tuple[str, str], dict[int, dict]]:
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing per-box review CSV:\n{file_path}")

    df = pd.read_csv(file_path)
    split_col = find_column(df, ("split", "dataset_split"), file_path)
    filename_col = find_column(
        df, ("filename", "file_name", "image_filename", "image_file", "image", "path"),
        file_path,
    )
    line_col = find_column(df, ("line_index", "label_line_index", "line"), file_path)
    decision_col = find_column(
        df, ("decision", "review_decision", "class_name", "label", "result"),
        file_path,
    )

    # Coordinates are included by the reviewer; require them so the script can
    # verify each row still points to the same original bounding box.
    coord_cols = {}
    for coord, aliases in {
        "cx": ("cx", "center_x", "x"),
        "cy": ("cy", "center_y", "y"),
        "width": ("width", "w", "box_width"),
        "height": ("height", "h", "box_height"),
    }.items():
        coord_cols[coord] = find_column(df, aliases, file_path)

    result: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    for _, row in df.iterrows():
        split = str(row[split_col]).strip().lower()
        filename = normalise_filename(row[filename_col])
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Invalid split in {file_path.name}: {split!r}")

        line_index = int(row[line_col])
        decision_raw = row[decision_col]
        decision = normalise_review_decision(decision_raw)
        if decision == "unknown":
            raise ValueError(
                f"Unrecognised per-box decision: {split}/{filename}, "
                f"line {line_index}: {decision_raw!r}"
            )

        coords = {name: float(row[col]) for name, col in coord_cols.items()}
        key = (split, filename)
        if line_index in result[key]:
            raise ValueError(
                f"Duplicate per-box review row: {split}/{filename}, line {line_index}"
            )
        result[key][line_index] = {"decision": decision, "coords": coords}

    return dict(result)


def parse_label_line(line: str, where: str) -> tuple[int, list[str]]:
    fields = line.strip().split()
    if len(fields) < 5:
        raise ValueError(f"Invalid YOLO label line in {where}: {line!r}")
    try:
        class_id = int(float(fields[0]))
        coords = [float(v) for v in fields[1:5]]
    except ValueError as exc:
        raise ValueError(f"Non-numeric YOLO label in {where}: {line!r}") from exc
    if class_id < 0:
        raise ValueError(f"Negative class ID in {where}: {line!r}")
    return class_id, fields


def check_box_match(fields: list[str], reviewed: dict, where: str) -> None:
    names = ("cx", "cy", "width", "height")
    values = [float(v) for v in fields[1:5]]
    reviewed_values = [reviewed["coords"][n] for n in names]
    for actual, expected, name in zip(values, reviewed_values, names):
        if abs(actual - expected) > 1e-5:
            raise ValueError(
                f"Bounding-box mismatch for {where} ({name}): "
                f"source={actual}, review_csv={expected}. "
                "Stop: review file may belong to a different dataset version."
            )


def count_labels(label_path: Path) -> Counter:
    counts = Counter()
    if not label_path.exists():
        return counts
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        class_id, _ = parse_label_line(line, f"{label_path}:{line_number}")
        counts[class_id] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a separately labelled three-class Campus Sentinel V4 dataset."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all source/review files and print the build plan without copying.",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()

    say("=" * 66)
    say("CAMPUS SENTINEL AI - BUILD DATASET V4")
    say("=" * 66)
    say(f"Source: {source}")
    say(f"Output: {output}")
    say("Classes: 0 mobile_phone | 1 smartwatch | 2 traditional_looking_watch")

    if not source.is_dir():
        raise FileNotFoundError(
            f"V3 source dataset folder not found:\n{source}\n"
            "Do not build from V1 or V2 by mistake. Check that V3 exists."
        )
    if output.exists():
        raise FileExistsError(
            f"Output already exists:\n{output}\n"
            "Nothing was overwritten. Rename/archive that folder before rebuilding."
        )

    box_reviews = read_box_review(BOX_REVIEW_FILE)
    image_reviews = {
        split: read_image_review(split, path)
        for split, path in IMAGE_REVIEW_FILES.items()
    }

    plans = {}
    excluded = []
    total_box_conversions = Counter()
    source_image_count = Counter()
    output_image_count = Counter()
    source_class_counts = Counter()
    output_class_counts = Counter()
    used_box_rows = set()
    used_image_rows = set()

    for split in ("train", "valid", "test"):
        src_images = source / split / "images"
        src_labels = source / split / "labels"
        if not src_images.is_dir() or not src_labels.is_dir():
            raise FileNotFoundError(
                f"Expected source folders are missing:\n{src_images}\n{src_labels}"
            )

        image_files = sorted(
            p for p in src_images.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_files:
            raise ValueError(f"No images found in {src_images}")

        image_plans = []
        image_review = image_reviews[split]

        for image_path in image_files:
            filename = image_path.name
            label_path = src_labels / f"{image_path.stem}.txt"
            lines = (
                label_path.read_text(encoding="utf-8-sig").splitlines()
                if label_path.is_file()
                else []
            )

            parsed = []
            watch_line_indexes = []
            for line_index, line in enumerate(lines):
                if not line.strip():
                    parsed.append(None)
                    continue
                class_id, fields = parse_label_line(
                    line, f"{split}/{filename} label line {line_index}"
                )
                parsed.append((class_id, fields))
                source_class_counts[(split, class_id)] += 1
                if class_id == 1 and filename.lower().startswith("watch_"):
                    watch_line_indexes.append(line_index)
                elif class_id not in (0, 1):
                    raise ValueError(
                        f"Unexpected source class {class_id} in {split}/{filename}. "
                        "V3 should contain only class IDs 0 and 1."
                    )

            exclude_reason = None
            new_lines = list(lines)

            if filename.lower().startswith("watch_"):
                img_decision = image_review.get(filename)
                if img_decision is None:
                    raise ValueError(
                        f"No image-level review decision for {split}/{filename}."
                    )
                used_image_rows.add((split, filename))

                if img_decision == "exclude":
                    exclude_reason = "image-level review marked incorrect/unusable"

                if not watch_line_indexes:
                    raise ValueError(
                        f"{split}/{filename} is a watch_ image but has no class-1 "
                        "watch bounding box in the V3 label file."
                    )

                box_key = (split, filename)
                reviewed_boxes = box_reviews.get(box_key, {})

                if len(watch_line_indexes) > 1:
                    expected = set(watch_line_indexes)
                    got = set(reviewed_boxes)
                    if expected != got:
                        raise ValueError(
                            f"Per-box coverage mismatch for {split}/{filename}.\n"
                            f"Source watch label line indexes: {sorted(expected)}\n"
                            f"Review CSV line indexes: {sorted(got)}\n"
                            "Every watch box in a multi-box image must be reviewed."
                        )

                if reviewed_boxes:
                    # A per-box CSV row means the image was reviewed individually.
                    expected = set(watch_line_indexes)
                    got = set(reviewed_boxes)
                    if expected != got:
                        raise ValueError(
                            f"Per-box review rows do not exactly match source watch "
                            f"boxes for {split}/{filename}: source={sorted(expected)}, "
                            f"review={sorted(got)}"
                        )

                    for line_index, reviewed in reviewed_boxes.items():
                        item = parsed[line_index]
                        if item is None:
                            raise ValueError(
                                f"Review points to an empty label line: "
                                f"{split}/{filename}:{line_index}"
                            )
                        class_id, fields = item
                        if class_id != 1:
                            raise ValueError(
                                f"Review points to class {class_id}, not smartwatch: "
                                f"{split}/{filename}:{line_index}"
                            )
                        check_box_match(
                            fields, reviewed, f"{split}/{filename}:{line_index}"
                        )
                        used_box_rows.add((split, filename, line_index))

                        decision = reviewed["decision"]
                        if decision == "exclude":
                            exclude_reason = (
                                "at least one per-box review was ambiguous/invalid"
                            )
                        elif decision == "smartwatch":
                            fields[0] = "1"
                            total_box_conversions[(split, "smartwatch")] += 1
                        elif decision == "traditional_looking_watch":
                            fields[0] = "2"
                            total_box_conversions[(split, "traditional_looking_watch")] += 1
                        new_lines[line_index] = " ".join(fields)

                else:
                    # Only a single watch box may be classified from an image-level review.
                    if len(watch_line_indexes) != 1:
                        raise ValueError(
                            f"{split}/{filename} has {len(watch_line_indexes)} watch "
                            "boxes but no individual per-box review."
                        )
                    line_index = watch_line_indexes[0]
                    item = parsed[line_index]
                    assert item is not None
                    _, fields = item

                    if img_decision == "smartwatch":
                        fields[0] = "1"
                        total_box_conversions[(split, "smartwatch")] += 1
                    elif img_decision == "traditional_looking_watch":
                        fields[0] = "2"
                        total_box_conversions[(split, "traditional_looking_watch")] += 1
                    elif img_decision == "exclude":
                        pass
                    else:
                        raise ValueError(
                            f"Unsupported image decision for {split}/{filename}: "
                            f"{img_decision}"
                        )
                    new_lines[line_index] = " ".join(fields)

            if exclude_reason:
                excluded.append(
                    {"split": split, "filename": filename, "reason": exclude_reason}
                )
                continue

            # Revalidate the final label lines and count output classes.
            for line_number, line in enumerate(new_lines, 1):
                if not line.strip():
                    continue
                class_id, _ = parse_label_line(
                    line, f"V4 {split}/{filename} line {line_number}"
                )
                if class_id not in (0, 1, 2):
                    raise ValueError(
                        f"Invalid V4 class ID {class_id} in {split}/{filename}"
                    )
                output_class_counts[(split, class_id)] += 1

            image_plans.append((image_path, new_lines))
            source_image_count[split] += 1

        plans[split] = image_plans

    # Detect review rows that never matched a real image/label.
    unused_box_rows = set()
    for (split, filename), rows in box_reviews.items():
        for line_index in rows:
            key = (split, filename, line_index)
            if key not in used_box_rows:
                unused_box_rows.add(key)
    if unused_box_rows:
        sample = sorted(unused_box_rows)[:10]
        raise ValueError(
            f"{len(unused_box_rows)} per-box review rows were not matched to source "
            f"labels. Examples: {sample}"
        )

    unused_image_rows = set()
    for split, rows in image_reviews.items():
        for filename in rows:
            if (split, filename) not in used_image_rows:
                unused_image_rows.add((split, filename))
    if unused_image_rows:
        sample = sorted(unused_image_rows)[:10]
        raise ValueError(
            f"{len(unused_image_rows)} image-level review rows were not matched to "
            f"watch_ images in V3. Examples: {sample}"
        )

    if args.dry_run:
        say("\nDRY RUN PASSED - no files were copied or changed.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        for split in ("train", "valid", "test"):
            out_images = output / split / "images"
            out_labels = output / split / "labels"
            out_images.mkdir(parents=True, exist_ok=True)
            out_labels.mkdir(parents=True, exist_ok=True)

            for image_path, label_lines in plans[split]:
                shutil.copy2(image_path, out_images / image_path.name)
                out_label = out_labels / f"{image_path.stem}.txt"
                out_label.write_text(
                    "\n".join(label_lines).rstrip() + ("\n" if label_lines else ""),
                    encoding="utf-8",
                )
                output_image_count[split] += 1

        yaml_text = (
            "path: .\n"
            "train: train/images\n"
            "val: valid/images\n"
            "test: test/images\n"
            "nc: 3\n"
            "names:\n"
            "  0: mobile_phone\n"
            "  1: smartwatch\n"
            "  2: traditional_looking_watch\n"
        )
        (output / "data.yaml").write_text(yaml_text, encoding="utf-8")

        report_dir = output / "reports"
        report_dir.mkdir(exist_ok=True)
        with (report_dir / "excluded_images.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=["split", "filename", "reason"]
            )
            writer.writeheader()
            writer.writerows(excluded)

        summary = {
            "source": str(source),
            "output": str(output),
            "class_names": CLASS_NAMES,
            "images_copied_by_split": dict(output_image_count),
            "images_excluded": len(excluded),
            "excluded_images": excluded,
            "watch_boxes_converted": {
                f"{split}_{class_name}": count
                for (split, class_name), count in total_box_conversions.items()
            },
            "output_boxes_by_split_and_class": {
                f"{split}_{class_id}_{CLASS_NAMES[class_id]}": count
                for (split, class_id), count in output_class_counts.items()
            },
        }
        (report_dir / "build_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    say("\nVALIDATION SUMMARY")
    say("-" * 66)
    for split in ("train", "valid", "test"):
        say(f"{split}: {len(plans[split])} images ready")
        for class_id, class_name in enumerate(CLASS_NAMES):
            count = output_class_counts[(split, class_id)]
            say(f"  {class_id} {class_name}: {count} boxes")
    say(f"Images excluded: {len(excluded)}")
    for item in excluded:
        say(f"  {item['split']} | {item['filename']} | {item['reason']}")
    say("\nWatch boxes relabelled:")
    for (split, class_name), count in sorted(total_box_conversions.items()):
        say(f"  {split} | {class_name}: {count}")

    if args.dry_run:
        say("\nNext command after the dry run passes:")
        say("python scripts\\build_phone_watch_v4.py")
    else:
        say(f"\nV4 DATASET CREATED: {output}")
        say(f"Dataset YAML: {output / 'data.yaml'}")
        say(f"Build summary: {output / 'reports' / 'build_summary.json'}")
        say("V1, V2, and V3 were not modified.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nBUILD STOPPED - no existing dataset or model was modified.", file=sys.stderr)
        print(f"Reason: {exc}", file=sys.stderr)
        raise SystemExit(1)
