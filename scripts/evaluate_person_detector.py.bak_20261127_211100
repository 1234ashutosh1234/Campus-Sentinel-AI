"""Evaluate YOLO26n person detection on a labelled, held-out YOLO test split.

This performs validation only; it does not train or alter any model weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "yolo26n.pt"
DEFAULT_OUTPUT = ROOT / "runs" / "campus_sentinel" / "person_detector_eval" / "person_detector_metrics.json"


def find_person_class(names) -> int:
    if isinstance(names, dict):
        pairs = [(int(k), str(v)) for k, v in names.items()]
    elif isinstance(names, list):
        pairs = list(enumerate(str(v) for v in names))
    else:
        raise ValueError("Dataset YAML must define 'names' as a list or mapping.")
    for class_id, name in pairs:
        if name.strip().lower() == "person":
            return class_id
    raise ValueError(
        "Could not find a class named 'person' in dataset YAML. "
        "Use names: {0: person}, or pass --class-id with the correct label ID."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate person detection on a labelled YOLO dataset.")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML with train/val/test and names.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="YOLO model/checkpoint path.")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Use test for final held-out evaluation.")
    parser.add_argument("--class-id", default="auto", help="Class index for person, or 'auto' from YAML names.")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "0"], default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    model_path = args.model.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if args.imgsz < 160 or args.batch < 1:
        raise ValueError("imgsz must be >=160 and batch must be >=1.")

    dataset_config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if args.split not in dataset_config or not dataset_config[args.split]:
        raise ValueError(
            f"Dataset YAML has no '{args.split}' entry. Add a labelled {args.split} split; "
            "do not substitute training images for final evaluation."
        )

    class_id = find_person_class(dataset_config.get("names")) if args.class_id.lower() == "auto" else int(args.class_id)
    device = args.device
    if device == "auto":
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    print("=" * 68)
    print("CAMPUS SENTINEL AI - PERSON DETECTOR EVALUATION")
    print("=" * 68)
    print("Model:", model_path)
    print("Dataset:", data_yaml)
    print("Split:", args.split)
    print("Person class ID:", class_id)
    print("Image size:", args.imgsz)
    print("Device:", device)
    print("This is validation only; model weights and datasets are not changed.")

    model = YOLO(str(model_path))
    run_name = f"person_{args.split}_{args.imgsz}"
    results = model.val(
        data=str(data_yaml),
        split=args.split,
        classes=[class_id],
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=0,
        conf=0.001,
        iou=0.60,
        plots=True,
        verbose=True,
        project=str(args.output.parent),
        name=run_name,
        exist_ok=True,
    )

    box_metrics = results.box
    image_metrics = getattr(box_metrics, "image_metrics", {}) or {}
    speed = getattr(results, "speed", {}) or {}
    evaluation_directory = str(getattr(results, "save_dir", args.output.parent / run_name))
    payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": str(model_path),
        "data_yaml": str(data_yaml),
        "split": args.split,
        "class_id": class_id,
        "class_name": "person",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "metrics": {
            "precision": float(box_metrics.mp),
            "recall": float(box_metrics.mr),
            "map50": float(box_metrics.map50),
            "map50_95": float(box_metrics.map),
        },
        "speed_ms_per_image": {
            str(key): float(value) for key, value in speed.items()
            if isinstance(value, (int, float))
        },
        "per_image_metric_entries": len(image_metrics),
        "evaluation_directory": evaluation_directory,
        "interpretation_note": (
            "These metrics describe this labelled split and model configuration. "
            "They are not a guarantee of live-camera accuracy in other locations or conditions."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nPERSON DETECTOR METRICS")
    print(f"Precision:     {payload['metrics']['precision']:.4f}")
    print(f"Recall:        {payload['metrics']['recall']:.4f}")
    print(f"mAP@0.50:      {payload['metrics']['map50']:.4f}")
    print(f"mAP@0.50:0.95: {payload['metrics']['map50_95']:.4f}")
    print("Speed ms/img:", payload["speed_ms_per_image"])
    print("Metrics JSON:", args.output.resolve())
    print("Evaluation folder:", evaluation_directory)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nEvaluation cancelled by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
