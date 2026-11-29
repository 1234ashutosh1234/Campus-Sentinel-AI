"""
Evaluate Campus Sentinel V5 at a fixed smartwatch confidence threshold.

Default operating point:
    confidence = 0.55
    IoU matching = 0.50

This script evaluates ONLY the held-out V5 test split. It does not train,
change model weights, or modify dataset images/labels.

Run:
    python scripts/evaluate_v5_test_at_threshold.py
Optional:
    python scripts/evaluate_v5_test_at_threshold.py --conf 0.55
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    ROOT / "runs" / "campus_sentinel" / "phone_watch_v5"
    / "weights" / "best.pt"
)
DATASET_ROOT = ROOT / "datasets" / "custom_exam_detector_v5"
IMAGE_DIR = DATASET_ROOT / "test" / "images"
LABEL_DIR = DATASET_ROOT / "test" / "labels"
OUTPUT_DIR = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5_test_conf055"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SMARTWATCH_CLASS_ID = 1


def box_iou_xyxy(a: list[float], b: list[float]) -> float:
    """Calculate IoU between two [x1, y1, x2, y2] boxes."""
    x_left = max(a[0], b[0])
    y_top = max(a[1], b[1])
    x_right = min(a[2], b[2])
    y_bottom = min(a[3], b[3])

    intersection_w = max(0.0, x_right - x_left)
    intersection_h = max(0.0, y_bottom - y_top)
    intersection = intersection_w * intersection_h

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def read_gt_smartwatches(label_path: Path, image_width: int, image_height: int):
    """Read only class-1 ground-truth boxes and convert YOLO xywh to xyxy."""
    boxes: list[list[float]] = []

    if not label_path.is_file():
        raise FileNotFoundError(f"Missing test label file: {label_path}")

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue

        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"Invalid YOLO label format: {label_path.name}, line {line_number}"
            )

        class_id = int(float(fields[0]))
        if class_id != SMARTWATCH_CLASS_ID:
            continue

        cx, cy, width, height = map(float, fields[1:])
        x1 = (cx - width / 2) * image_width
        y1 = (cy - height / 2) * image_height
        x2 = (cx + width / 2) * image_width
        y2 = (cy + height / 2) * image_height
        boxes.append([x1, y1, x2, y2])

    return boxes


def match_predictions(
    predictions: list[dict[str, Any]],
    ground_truth: list[list[float]],
    match_iou: float,
):
    """
    Greedy confidence-ordered one-to-one matching.
    Duplicate/unmatched smartwatch detections count as false positives.
    """
    unmatched_gt = set(range(len(ground_truth)))
    true_positives = 0
    false_positives = 0

    predictions = sorted(
        predictions, key=lambda item: item["confidence"], reverse=True
    )

    for prediction in predictions:
        best_gt_index = None
        best_iou = 0.0

        for gt_index in unmatched_gt:
            score = box_iou_xyxy(prediction["xyxy"], ground_truth[gt_index])
            if score > best_iou:
                best_iou = score
                best_gt_index = gt_index

        if best_gt_index is not None and best_iou >= match_iou:
            true_positives += 1
            unmatched_gt.remove(best_gt_index)
        else:
            false_positives += 1

    false_negatives = len(unmatched_gt)
    return true_positives, false_positives, false_negatives


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate V5 smartwatch detections at one fixed confidence."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.55,
        help="Fixed smartwatch confidence threshold (default: 0.55).",
    )
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.50,
        help="IoU required to match a detection to a ground-truth box.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1.")
    if not 0.0 <= args.match_iou <= 1.0:
        raise ValueError("--match-iou must be between 0 and 1.")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"V5 best checkpoint not found: {MODEL_PATH}")
    if not IMAGE_DIR.is_dir() or not LABEL_DIR.is_dir():
        raise FileNotFoundError(
            f"V5 test folders not found:\n{IMAGE_DIR}\n{LABEL_DIR}"
        )
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists:\n{OUTPUT_DIR}\n"
            "Rename/archive it before running again; this script will not overwrite it."
        )

    image_files = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise RuntimeError(f"No test images found in {IMAGE_DIR}")

    print("=" * 68)
    print("CAMPUS SENTINEL AI - V5 FIXED-THRESHOLD TEST EVALUATION")
    print("=" * 68)
    print("Model:", MODEL_PATH)
    print("Test images:", IMAGE_DIR)
    print("Confidence threshold:", args.conf)
    print("Matching IoU:", args.match_iou)
    print("Images:", len(image_files))
    print("Output:", OUTPUT_DIR)
    print("\nEvaluation only. No model weights or dataset labels will be changed.")

    model = YOLO(str(MODEL_PATH))

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    total_detections = 0
    alert_images = 0
    rows = []

    for index, image_path in enumerate(image_files, start=1):
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        # Predict at a low floor, then apply the requested fixed threshold
        # explicitly to avoid dropping borderline detections before counting.
        results = model.predict(
            source=str(image_path),
            imgsz=512,
            conf=0.001,
            iou=0.70,
            device="cpu",
            verbose=False,
        )
        result = results[0]

        image_height, image_width = result.orig_shape
        ground_truth = read_gt_smartwatches(
            label_path, image_width, image_height
        )

        predictions: list[dict[str, Any]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy_values = result.boxes.xyxy.cpu().tolist()
            conf_values = result.boxes.conf.cpu().tolist()
            cls_values = result.boxes.cls.cpu().tolist()

            for xyxy, confidence, class_id in zip(
                xyxy_values, conf_values, cls_values
            ):
                if int(class_id) != SMARTWATCH_CLASS_ID:
                    continue
                if float(confidence) < args.conf:
                    continue
                predictions.append({
                    "xyxy": [float(value) for value in xyxy],
                    "confidence": float(confidence),
                })

        tp, fp, fn = match_predictions(
            predictions, ground_truth, args.match_iou
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt += len(ground_truth)
        total_detections += len(predictions)
        if predictions:
            alert_images += 1

        rows.append({
            "filename": image_path.name,
            "ground_truth_smartwatches": len(ground_truth),
            "predicted_smartwatches_at_threshold": len(predictions),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "max_smartwatch_confidence": (
                max((p["confidence"] for p in predictions), default=0.0)
            ),
        })

        if index % 20 == 0 or index == len(image_files):
            print(f"Processed {index}/{len(image_files)} test images")

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    csv_path = OUTPUT_DIR / "test_conf055_per_image.csv"
    json_path = OUTPUT_DIR / "test_conf055_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": str(MODEL_PATH),
        "split": "test",
        "images": len(image_files),
        "class_evaluated": "smartwatch",
        "class_id": SMARTWATCH_CLASS_ID,
        "confidence_threshold": args.conf,
        "matching_iou": args.match_iou,
        "ground_truth_smartwatch_boxes": total_gt,
        "predicted_smartwatch_boxes": total_detections,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "images_with_at_least_one_smartwatch_detection": alert_images,
        "note": (
            "These metrics measure matching against the labelled V5 test split. "
            "They do not measure false alerts on ordinary watches or empty scenes, "
            "because those negative categories are not represented in this test split."
        ),
    }

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("V5 HELD-OUT TEST RESULTS AT FIXED THRESHOLD")
    print("=" * 68)
    print(f"Confidence threshold: {args.conf:.2f}")
    print(f"Matching IoU:         {args.match_iou:.2f}")
    print(f"Ground-truth boxes:   {total_gt}")
    print(f"Predicted boxes:      {total_detections}")
    print(f"TP: {total_tp} | FP: {total_fp} | FN: {total_fn}")
    print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1:        {f1:.4f}")
    print(f"Images with smartwatch detection: {alert_images}/{len(image_files)}")
    print("\nSaved:")
    print(csv_path)
    print(json_path)
    print("\nReminder: ordinary-watch and empty-scene false alerts require")
    print("separately verified negative test images.")


if __name__ == "__main__":
    main()
