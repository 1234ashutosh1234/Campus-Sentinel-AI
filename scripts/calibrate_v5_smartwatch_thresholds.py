"""Measure smartwatch precision/recall on the V5 validation split at fixed thresholds.

This script is READ-ONLY. It does not train, edit labels, or modify model weights.

It uses V5 validation labels as the positive/negative ground truth for class 1
(smartwatch), performs one-to-one IoU matching, and reports class-1 P/R/F1 at
several confidence thresholds. It deliberately does NOT use the held-out test
split to choose a threshold.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5" / "weights" / "best.pt"
DATASET_ROOT = ROOT / "datasets" / "custom_exam_detector_v5"
IMAGE_DIR = DATASET_ROOT / "valid" / "images"
LABEL_DIR = DATASET_ROOT / "valid" / "labels"
OUTPUT_DIR = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5_threshold_calibration"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90)
PREDICT_MIN_CONF = 0.001
NMS_IOU = 0.70
MATCH_IOU = 0.50
IMG_SIZE = 512


def xywhn_to_xyxy(cx: float, cy: float, w: float, h: float, image_w: int, image_h: int):
    x1 = (cx - w / 2) * image_w
    y1 = (cy - h / 2) * image_h
    x2 = (cx + w / 2) * image_w
    y2 = (cy + h / 2) * image_h
    return (x1, y1, x2, y2)


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def read_smartwatch_gt(label_path: Path, image_w: int, image_h: int):
    boxes = []
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing V5 validation label file: {label_path}")
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Bad YOLO label format: {label_path.name}:{line_no}")
        cls = int(parts[0])
        vals = [float(v) for v in parts[1:]]
        if cls == 1:
            cx, cy, w, h = vals
            boxes.append(xywhn_to_xyxy(cx, cy, w, h, image_w, image_h))
    return boxes


def match_image(predictions, ground_truth, threshold: float):
    # Keep only class-1 detections meeting the requested threshold.
    selected = [p for p in predictions if p["confidence"] >= threshold]
    selected.sort(key=lambda p: p["confidence"], reverse=True)
    unmatched_gt = set(range(len(ground_truth)))
    tp = 0
    fp = 0
    for pred in selected:
        best_gt = None
        best_iou = 0.0
        for gt_index in unmatched_gt:
            score = iou_xyxy(pred["xyxy"], ground_truth[gt_index])
            if score > best_iou:
                best_iou = score
                best_gt = gt_index
        if best_gt is not None and best_iou >= MATCH_IOU:
            tp += 1
            unmatched_gt.remove(best_gt)
        else:
            fp += 1
    fn = len(unmatched_gt)
    return tp, fp, fn, len(selected)


def main():
    print("=" * 68)
    print("CAMPUS SENTINEL AI - V5 SMARTWATCH THRESHOLD CALIBRATION")
    print("=" * 68)
    print("Model:", MODEL_PATH)
    print("Validation images:", IMAGE_DIR)
    print("Output:", OUTPUT_DIR)
    print("Thresholds:", ", ".join(f"{v:.2f}" for v in THRESHOLDS))
    print("Matching IoU:", MATCH_IOU)
    print("This uses VALIDATION only. The held-out test split is not used to select a threshold.")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"V5 best checkpoint not found: {MODEL_PATH}")
    if not IMAGE_DIR.is_dir() or not LABEL_DIR.is_dir():
        raise FileNotFoundError(f"V5 validation images/labels folder missing: {IMAGE_DIR} / {LABEL_DIR}")

    image_files = sorted(p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_files:
        raise RuntimeError(f"No validation images found: {IMAGE_DIR}")

    model = YOLO(str(MODEL_PATH))
    print("\nRunning predictions once at low confidence to measure all thresholds...")
    prediction_map = {}
    results = model.predict(
        source=str(IMAGE_DIR),
        conf=PREDICT_MIN_CONF,
        iou=NMS_IOU,
        imgsz=IMG_SIZE,
        device="cpu",
        stream=True,
        verbose=False,
        save=False,
    )
    for result in results:
        image_path = Path(result.path)
        key = image_path.name
        preds = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxys = result.boxes.xyxy.cpu().tolist()
            classes = result.boxes.cls.cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            for box, cls, conf in zip(xyxys, classes, confidences):
                if int(cls) == 1:
                    preds.append({"xyxy": tuple(float(v) for v in box), "confidence": float(conf)})
        prediction_map[key] = preds

    missing_predictions = [p.name for p in image_files if p.name not in prediction_map]
    if missing_predictions:
        raise RuntimeError(f"Predictions missing for {len(missing_predictions)} validation images; first: {missing_predictions[:5]}")

    per_image = {}
    total_gt = 0
    for image_path in image_files:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Cannot read validation image: {image_path}")
        image_h, image_w = image.shape[:2]
        gt = read_smartwatch_gt(LABEL_DIR / f"{image_path.stem}.txt", image_w, image_h)
        per_image[image_path.name] = (prediction_map[image_path.name], gt)
        total_gt += len(gt)

    rows = []
    print(f"\nImages evaluated: {len(image_files)}")
    print(f"Ground-truth smartwatch boxes: {total_gt}")
    print("\nSMARTWATCH-ONLY VALIDATION THRESHOLD SWEEP")
    print("-" * 68)
    print(f"{'Threshold':>10} {'TP':>7} {'FP':>7} {'FN':>7} {'Precision':>12} {'Recall':>10} {'F1':>10} {'Alert imgs':>12}")

    for threshold in THRESHOLDS:
        totals = defaultdict(int)
        alert_images = 0
        for preds, gt in per_image.values():
            tp, fp, fn, selected_count = match_image(preds, gt, threshold)
            totals["tp"] += tp
            totals["fp"] += fp
            totals["fn"] += fn
            if selected_count > 0:
                alert_images += 1
        tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        row = {
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "alert_images": alert_images,
            "total_images": len(image_files),
            "ground_truth_smartwatch_boxes": total_gt,
            "matching_iou": MATCH_IOU,
        }
        rows.append(row)
        print(f"{threshold:10.2f} {tp:7d} {fp:7d} {fn:7d} {precision:12.3f} {recall:10.3f} {f1:10.3f} {alert_images:7d}/{len(image_files):<4d}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "validation_threshold_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = OUTPUT_DIR / "validation_threshold_sweep.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({
            "model": str(MODEL_PATH),
            "split": "valid",
            "images": len(image_files),
            "ground_truth_smartwatch_boxes": total_gt,
            "prediction_min_confidence": PREDICT_MIN_CONF,
            "nms_iou": NMS_IOU,
            "matching_iou": MATCH_IOU,
            "thresholds": rows,
            "note": "Use validation results only for threshold selection. This does not establish performance on ordinary watches or prove watch electronics.",
        }, handle, indent=2)

    print("\nSaved:")
    print(" ", csv_path)
    print(" ", json_path)
    print("\nNo model weights, dataset images, or labels were modified.")


if __name__ == "__main__":
    main()
