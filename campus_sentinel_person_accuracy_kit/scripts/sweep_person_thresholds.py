"""Compare person confidence thresholds on VALIDATION only; never tune on test."""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
import yaml
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Threshold sweep on the validation split only.")
    parser.add_argument("--data", type=Path, default=Path("datasets/person_eval/person_eval.yaml"))
    parser.add_argument("--model", type=Path, default=Path("yolo26n.pt"))
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--thresholds", default="0.15,0.25,0.35,0.45,0.55")
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/campus_sentinel/person_detector_eval/validation_threshold_sweep.csv"))
    args = parser.parse_args()
    data, model_path = args.data.resolve(), args.model.resolve()
    if not data.is_file() or not model_path.is_file():
        raise FileNotFoundError("Dataset YAML or model checkpoint not found.")
    cfg = yaml.safe_load(data.read_text(encoding="utf-8")) or {}
    if not cfg.get("val"):
        raise ValueError("Validation split is required. Never use test split to tune confidence thresholds.")
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    if not thresholds or any(not 0 < x < 1 for x in thresholds):
        raise ValueError("Thresholds must be comma-separated values between 0 and 1.")

    model = YOLO(str(model_path))
    rows = []
    project = args.output.parent / "threshold_runs"
    for conf in thresholds:
        run_name = f"val_conf_{str(conf).replace('.', '_')}"
        print(f"\nValidation run at confidence={conf:.2f}")
        result = model.val(
            data=str(data), split="val", classes=[0], imgsz=args.imgsz, batch=4,
            device=args.device, workers=0, conf=conf, iou=0.60, plots=False,
            project=str(project), name=run_name, exist_ok=True, verbose=False,
        )
        p = float(result.box.mp)
        r = float(result.box.mr)
        f1 = (2 * p * r / (p + r)) if p + r else 0.0
        rows.append({"confidence_threshold": conf, "precision": p, "recall": r, "f1_from_precision_recall": f1,
                     "map50": float(result.box.map50), "map50_95": float(result.box.map)})
        print(f"P={p:.4f} R={r:.4f} F1={f1:.4f} mAP50={float(result.box.map50):.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nValidation threshold report:", args.output.resolve())
    print("Select a threshold using validation trade-offs and review examples. Keep test untouched until final evaluation.")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nThreshold sweep interrupted.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
