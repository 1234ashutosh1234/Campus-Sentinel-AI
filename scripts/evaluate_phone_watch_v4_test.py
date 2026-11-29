from pathlib import Path
import sys

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL = (
    ROOT / "runs" / "campus_sentinel" / "phone_watch_v4_retry2"
    / "weights" / "best.pt"
)
DATA_YAML = (
    ROOT / "datasets" / "custom_exam_detector_v4"
    / "data_train_absolute_retry2.yaml"
)
PROJECT = ROOT / "runs" / "campus_sentinel"
NAME = "phone_watch_v4_test_eval"
OUTPUT = PROJECT / NAME


def main() -> None:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - V4 HELD-OUT TEST EVALUATION")
    print("=" * 68)

    if not MODEL.is_file():
        raise FileNotFoundError(f"V4 best checkpoint not found: {MODEL}")
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            "Absolute-path training YAML not found: "
            f"{DATA_YAML}\n"
            "Check that train_phone_watch_v4_fixed2.py created it."
        )
    if OUTPUT.exists():
        raise FileExistsError(
            "Test evaluation output already exists; refusing to overwrite it:\n"
            f"{OUTPUT}"
        )

    print("Model:", MODEL)
    print("Dataset YAML:", DATA_YAML)
    print("Split: test (held-out test images)")
    print("Output:", OUTPUT)
    print("\nLoading V4 model...")

    model = YOLO(str(MODEL))

    print("\nStarting evaluation only. No training or dataset files will be changed.")
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,
        project=str(PROJECT),
        name=NAME,
        exist_ok=False,
        plots=True,
        verbose=True,
    )

    box = metrics.box
    print("\n" + "=" * 68)
    print("V4 HELD-OUT TEST RESULTS")
    print("=" * 68)
    print(f"Precision: {float(box.mp):.4f}")
    print(f"Recall:    {float(box.mr):.4f}")
    print(f"mAP50:     {float(box.map50):.4f}")
    print(f"mAP50-95:  {float(box.map):.4f}")
    print("\nUltralytics also printed per-class metrics above.")
    print("Plots and evaluation files:", OUTPUT)
    print("\nEvaluation completed. The V4 checkpoint and dataset were not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nTEST EVALUATION FAILED: {exc}")
        sys.exit(1)
