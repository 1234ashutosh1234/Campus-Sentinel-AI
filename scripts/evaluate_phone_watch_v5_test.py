"""Evaluate Campus Sentinel AI V5 on its held-out test split.

This script performs evaluation only. It does not train or modify model weights
or dataset labels. Ultralytics may create a labels.cache file in the test folder.
"""
from pathlib import Path
import sys
import yaml
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5" / "weights" / "best.pt"
DATA_YAML = ROOT / "datasets" / "custom_exam_detector_v5" / "data_train_absolute_v5.yaml"
OUTPUT_PROJECT = ROOT / "runs" / "campus_sentinel"
RUN_NAME = "phone_watch_v5_test_eval"
OUTPUT = OUTPUT_PROJECT / RUN_NAME
EXPECTED_NAMES = {0: "mobile_phone", 1: "smartwatch"}


def normalized_names(raw):
    if isinstance(raw, list):
        return {i: str(name) for i, name in enumerate(raw)}
    if isinstance(raw, dict):
        result = {}
        for key, value in raw.items():
            result[int(key)] = str(value)
        return result
    raise ValueError("Dataset YAML 'names' must be a list or dictionary.")


def main() -> int:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - V5 HELD-OUT TEST EVALUATION")
    print("=" * 68)

    if not MODEL.is_file():
        raise FileNotFoundError(f"V5 best checkpoint not found: {MODEL}")
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"V5 absolute-path dataset YAML not found: {DATA_YAML}")
    if OUTPUT.exists():
        raise FileExistsError(
            f"Evaluation output already exists; refusing to overwrite: {OUTPUT}\n"
            "Rename/archive the existing evaluation folder before rerunning."
        )

    with DATA_YAML.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("V5 training YAML is empty or invalid.")
    names = normalized_names(config.get("names"))
    if names != EXPECTED_NAMES:
        raise ValueError(f"Unexpected V5 class mapping. Expected {EXPECTED_NAMES}; found {names}")
    if not config.get("test"):
        raise ValueError("V5 dataset YAML has no test split entry.")

    dataset_root = Path(config.get("path", "")).resolve()
    test_value = Path(config["test"])
    test_dir = test_value if test_value.is_absolute() else dataset_root / test_value
    if not test_dir.is_dir():
        raise FileNotFoundError(f"V5 test image folder not found: {test_dir}")

    print("Ultralytics version:", ultralytics.__version__)
    print("Model:", MODEL)
    print("Dataset YAML:", DATA_YAML)
    print("Test images:", test_dir)
    print("Output:", OUTPUT)
    print("Classes:")
    for class_id, name in EXPECTED_NAMES.items():
        print(f"  {class_id}: {name}")
    print("\nEvaluation only: no training and no model-weight changes.")

    model = YOLO(str(MODEL))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,
        project=str(OUTPUT_PROJECT),
        name=RUN_NAME,
        exist_ok=False,
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 68)
    print("V5 HELD-OUT TEST SUMMARY")
    print("=" * 68)
    box = getattr(metrics, "box", None)
    if box is not None:
        print(f"Precision: {box.mp:.4f}")
        print(f"Recall:    {box.mr:.4f}")
        print(f"mAP50:     {box.map50:.4f}")
        print(f"mAP50-95:  {box.map:.4f}")
    print("\nUltralytics also prints per-class metrics above.")
    print("Plots and evaluation files:", OUTPUT)
    print("\nEvaluation completed. V5 checkpoint and dataset labels were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nEVALUATION FAILED: {exc}", file=sys.stderr)
        raise
