"""Fine-tune a separate YOLO26n person model; never overwrites the source model."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import yaml
from ultralytics import YOLO
from audit_person_dataset import run_audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a campus-specific person detector from a labelled YOLO dataset.")
    parser.add_argument("--data", type=Path, default=Path("datasets/person_eval/person_eval.yaml"))
    parser.add_argument("--model", type=Path, default=Path("yolo26n.pt"), help="Starting checkpoint. Output goes to a different run folder.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    parser.add_argument("--name", default="person_yolo26n_campus_v1")
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    data_path, model_path = args.data.resolve(), args.model.resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML missing: {data_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Starting model missing: {model_path}")
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    audit_ok, audit_report = run_audit(data_path, allow_incomplete=False)
    if not audit_ok:
        print("Dataset audit failed:", file=sys.stderr)
        for issue in audit_report["errors"][:50]:
            print(" -", issue, file=sys.stderr)
        raise ValueError("Fix the dataset audit issues before training.")
    for split in ("train", "val"):
        if not cfg.get(split):
            raise ValueError(f"Dataset YAML needs a '{split}' entry before training.")
    if args.epochs < 1 or args.imgsz < 160 or args.batch < 1:
        raise ValueError("epochs/batch must be positive and imgsz must be >=160")

    project = Path("runs/campus_sentinel/person_training").resolve()
    project.mkdir(parents=True, exist_ok=True)
    run_dir = project / args.name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}. Choose a new --name so prior training is preserved.")

    print("Training a separate campus-specific person model.")
    print("Starting weights:", model_path)
    print("Dataset:", data_path)
    print("Output:", run_dir)
    for split, stats in audit_report["splits"].items():
        print(f"{split}: {stats['images']} images, {stats['persons']} person boxes, {stats['empty_negatives']} empty-scene images")
    print("The original yolo26n.pt and phone/watch V5 weights will not be changed.")
    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        cache=False,
        amp=False if args.device == "cpu" else True,
        optimizer="AdamW",
        patience=args.patience,
        seed=42,
        deterministic=True,
        pretrained=True,
        close_mosaic=10,
        plots=True,
        project=str(project),
        name=args.name,
        exist_ok=False,
        verbose=True,
    )
    best = run_dir / "weights" / "best.pt"
    print("\nTRAINING COMPLETE")
    print("Best checkpoint:", best)
    print("Next: evaluate best.pt on validation first; tune thresholds on val only; use test once for final reporting.")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTraining interrupted. Checkpoint files in the run folder are retained.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
