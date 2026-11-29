"""Evaluate V5 smartwatch false alerts on held-out visually traditional-looking watches.

This script uses only source V3 validation/test images that were excluded from
V5 because every reviewed watch box was labelled traditional_looking_watch.
It does NOT treat appearance as proof of the watch's actual electronics.

Outputs (new folder; refuses to overwrite):
  runs/campus_sentinel/phone_watch_v5_lookalike_negative_eval/
    traditional_watch_predictions.csv
    threshold_summary.csv
    evaluation_summary.json

Run from project root:
  python scripts\\evaluate_v5_watch_lookalike_negatives.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "datasets" / "custom_exam_detector_v3"
MODEL = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5" / "weights" / "best.pt"
IMAGE_REVIEW_FILES = {
    "valid": ROOT / "data" / "hard_examples" / "watch_valid_review.csv",
    "test": ROOT / "data" / "hard_examples" / "watch_test_review.csv",
}
BOX_REVIEW_FILE = ROOT / "data" / "hard_examples" / "watch_box_review.csv"
OUTPUT = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5_lookalike_negative_eval"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)


def norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_col(headers: list[str], aliases: tuple[str, ...], path: Path) -> str:
    lookup = {norm(h): h for h in headers}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    raise ValueError(f"Could not find one of {aliases} in {path.name}; columns={headers}")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required review file missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def normalise_filename(value: object) -> str:
    if value is None or not str(value).strip():
        raise ValueError("Empty filename in review CSV")
    return Path(str(value).strip().replace("\\", "/")).name


def normalise_decision(value: object) -> str:
    d = norm(value)
    if d in {"smartwatch", "smart_watch", "confirmed_smartwatch", "confirmed_smart_watch"}:
        return "smartwatch"
    if d in {"traditional_looking_watch", "traditional_looking", "traditional_watch", "traditional", "analog_watch", "analogue_watch"}:
        return "traditional_looking_watch"
    if d in {"ambiguous", "remove", "exclude", "incorrect", "unusable", "incorrect_or_unusable", "invalid"}:
        return "exclude"
    raise ValueError(f"Unrecognised review decision: {value!r}")


def read_image_reviews(split: str, path: Path) -> dict[str, str]:
    rows = read_rows(path)
    if not rows:
        raise ValueError(f"No review rows in {path}")
    headers = list(rows[0])
    filename_col = find_col(headers, ("filename", "file_name", "image_filename", "image_file", "image", "path"), path)
    decision_col = find_col(headers, ("decision", "review_decision", "classification", "class_name", "label", "result"), path)
    split_col = next((h for h in headers if norm(h) in {"split", "dataset_split"}), None)
    result: dict[str, str] = {}
    for row in rows:
        if split_col:
            row_split = str(row.get(split_col, "")).strip().lower()
            if row_split and row_split != split:
                continue
        filename = normalise_filename(row.get(filename_col))
        decision = normalise_decision(row.get(decision_col))
        if filename in result and result[filename] != decision:
            raise ValueError(f"Conflicting image-level decisions in {path.name}: {filename}")
        result[filename] = decision
    return result


def read_box_reviews(path: Path) -> dict[tuple[str, str], dict[int, dict[str, Any]]]:
    rows = read_rows(path)
    if not rows:
        raise ValueError(f"No rows in per-box review CSV: {path}")
    headers = list(rows[0])
    split_col = find_col(headers, ("split", "dataset_split"), path)
    filename_col = find_col(headers, ("filename", "file_name", "image_filename", "image_file", "image", "path"), path)
    line_col = find_col(headers, ("line_index", "label_line_index", "line"), path)
    decision_col = find_col(headers, ("decision", "review_decision", "class_name", "label", "result"), path)
    coord_cols = {
        "cx": find_col(headers, ("cx", "center_x", "x"), path),
        "cy": find_col(headers, ("cy", "center_y", "y"), path),
        "width": find_col(headers, ("width", "w", "box_width"), path),
        "height": find_col(headers, ("height", "h", "box_height"), path),
    }
    result: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        split = str(row.get(split_col, "")).strip().lower()
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Invalid split in {path.name}: {split!r}")
        filename = normalise_filename(row.get(filename_col))
        try:
            line_index = int(row.get(line_col, ""))
            coords = {k: float(row.get(v, "")) for k, v in coord_cols.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid line/coordinates for {split}/{filename}") from exc
        key = (split, filename)
        if line_index in result[key]:
            raise ValueError(f"Duplicate per-box row: {split}/{filename}, line {line_index}")
        result[key][line_index] = {"decision": normalise_decision(row.get(decision_col)), "coords": coords}
    return dict(result)


def parse_watch_boxes(label_path: Path, image_name: str) -> dict[int, list[float]]:
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing source label file: {label_path}")
    boxes: dict[int, list[float]] = {}
    for i, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label in {image_name}, line {i}")
        try:
            class_id = int(parts[0])
            values = [float(v) for v in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"Non-numeric YOLO label in {image_name}, line {i}") from exc
        if class_id == 1:
            boxes[i] = values
    if not boxes:
        raise ValueError(f"No smartwatch/watch boxes in source watch image: {image_name}")
    return boxes


def check_review_matches(filename: str, split: str, boxes: dict[int, list[float]], reviews: dict[int, dict[str, Any]]) -> bool:
    """True only when every source watch box is individually reviewed as traditional-looking."""
    if len(boxes) > 1 and set(reviews) != set(boxes):
        return False
    if reviews and set(reviews) != set(boxes):
        return False
    if not reviews and len(boxes) != 1:
        return False
    for line_index, values in boxes.items():
        if not reviews:
            continue  # A single-box image uses its image-level decision.
        review = reviews[line_index]
        if review["decision"] != "traditional_looking_watch":
            return False
        expected = [review["coords"][k] for k in ("cx", "cy", "width", "height")]
        if any(abs(a - b) > 1e-5 for a, b in zip(values, expected)):
            raise ValueError(f"Review/source bounding-box mismatch: {split}/{filename}, line {line_index}")
    return True


def main() -> int:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - V5 WATCH-LIKE NEGATIVE EVALUATION")
    print("=" * 68)
    print("Model:", MODEL)
    print("Source for excluded images:", V3)
    print("Output:", OUTPUT)

    if not MODEL.is_file():
        raise FileNotFoundError(f"V5 checkpoint not found: {MODEL}")
    if not V3.is_dir():
        raise FileNotFoundError(f"V3 source dataset not found: {V3}")
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {OUTPUT}")

    image_reviews = {split: read_image_reviews(split, path) for split, path in IMAGE_REVIEW_FILES.items()}
    box_reviews = read_box_reviews(BOX_REVIEW_FILE)
    candidates: dict[str, list[Path]] = {"valid": [], "test": []}
    skipped = Counter()

    for split in ("valid", "test"):
        image_dir = V3 / split / "images"
        label_dir = V3 / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image/label folders in V3")
        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not image_path.name.lower().startswith("watch_"):
                continue
            decision = image_reviews[split].get(image_path.name)
            if decision != "traditional_looking_watch":
                skipped[f"{split}: image decision not traditional-looking"] += 1
                continue
            boxes = parse_watch_boxes(label_dir / f"{image_path.stem}.txt", image_path.name)
            reviews = box_reviews.get((split, image_path.name), {})
            if not check_review_matches(image_path.name, split, boxes, reviews):
                skipped[f"{split}: not all boxes individually traditional-looking"] += 1
                continue
            candidates[split].append(image_path)

    for split in ("valid", "test"):
        print(f"Eligible {split} lookalike-negative images: {len(candidates[split])}")
    total = sum(map(len, candidates.values()))
    if not total:
        raise RuntimeError("No eligible pure traditional-looking watch images found; no evaluation was run.")

    print("\nLoading V5 model and evaluating candidates at confidence 0.001...")
    model = YOLO(str(MODEL))
    output_rows: list[dict[str, Any]] = []
    per_split_scores: dict[str, list[dict[str, Any]]] = {"valid": [], "test": []}

    for split in ("valid", "test"):
        for image_path in candidates[split]:
            result = model.predict(
                source=str(image_path), imgsz=512, conf=0.001, device="cpu", verbose=False, save=False
            )[0]
            scores: list[float] = []
            if result.boxes is not None and len(result.boxes) > 0:
                cls_values = result.boxes.cls.cpu().tolist()
                conf_values = result.boxes.conf.cpu().tolist()
                scores = [float(conf) for cls, conf in zip(cls_values, conf_values) if int(cls) == 1]
            row: dict[str, Any] = {
                "split": split,
                "filename": image_path.name,
                "max_smartwatch_confidence": round(max(scores), 6) if scores else 0.0,
                "smartwatch_detections_at_0_001": len(scores),
            }
            for threshold in THRESHOLDS:
                row[f"detections_at_{threshold:.2f}"] = sum(score >= threshold for score in scores)
            output_rows.append(row)
            per_split_scores[split].append({"filename": image_path.name, "scores": scores})
            print(f"{split:5s} | {image_path.name} | max smartwatch confidence={row['max_smartwatch_confidence']:.3f}")

    threshold_rows = []
    for split in ("valid", "test"):
        records = per_split_scores[split]
        n_images = len(records)
        for threshold in THRESHOLDS:
            alerted_images = sum(any(s >= threshold for s in rec["scores"]) for rec in records)
            predicted_boxes = sum(sum(s >= threshold for s in rec["scores"]) for rec in records)
            threshold_rows.append({
                "split": split,
                "confidence_threshold": threshold,
                "candidate_images": n_images,
                "images_with_smartwatch_detection": alerted_images,
                "image_false_alert_rate_pct": round(100.0 * alerted_images / n_images, 2) if n_images else 0.0,
                "smartwatch_detections": predicted_boxes,
            })

    OUTPUT.mkdir(parents=True, exist_ok=False)
    predictions_path = OUTPUT / "traditional_watch_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    threshold_path = OUTPUT / "threshold_summary.csv"
    with threshold_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)

    summary = {
        "model": str(MODEL),
        "source": str(V3),
        "eligible_candidates_by_split": {split: len(candidates[split]) for split in candidates},
        "total_candidates": total,
        "thresholds": list(THRESHOLDS),
        "threshold_results": threshold_rows,
        "skipped_counts": dict(skipped),
        "interpretation": (
            "These are appearance-based traditional-looking-watch negatives based on human visual review. "
            "They are not proof that each device is non-smartwatch hardware. Any smartwatch prediction is "
            "a false alert relative to the visual-review category, not a definitive hardware finding. "
            "Use VALID results to choose a threshold; keep TEST results as the final held-out check."
        ),
    }
    (OUTPUT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTHRESHOLD SUMMARY")
    print("-" * 68)
    for row in threshold_rows:
        print(
            f"{row['split']:5s} | conf>={row['confidence_threshold']:.2f} | "
            f"alerted images={row['images_with_smartwatch_detection']}/" 
            f"{row['candidate_images']} ({row['image_false_alert_rate_pct']:.1f}%) | "
            f"watch detections={row['smartwatch_detections']}"
        )
    print("\nFiles saved:")
    print(" ", predictions_path)
    print(" ", threshold_path)
    print(" ", OUTPUT / "evaluation_summary.json")
    print("\nNo dataset labels or model weights were changed.")
    print("Reminder: visual appearance is not proof of actual watch electronics.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nNEGATIVE EVALUATION STOPPED: {exc}", file=sys.stderr)
        raise
