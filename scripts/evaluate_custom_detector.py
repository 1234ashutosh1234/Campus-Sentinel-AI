
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

DATASET_YAML = (
    ROOT / "datasets" / "custom_exam_detector" / "data.yaml"
)

OUTPUT_DIR = ROOT / "runs" / "campus_sentinel"


def main():
    print("=" * 55)
    print("CAMPUS SENTINEL AI - FINAL TEST EVALUATION")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATASET_YAML.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_YAML}")

    model = YOLO(str(MODEL_PATH))

    print("\nEvaluating on unseen TEST images...")
    print("Device: CPU")
    print("Image size: 512")

    results = model.val(
        data=str(DATASET_YAML),
        split="test",
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR),
        name="phone_watch_test",
        exist_ok=True,
    )

    box = results.box

    print("\n" + "=" * 55)
    print("TEST SET PERFORMANCE")
    print("=" * 55)

    print(f"Precision: {box.mp:.4f}")
    print(f"Recall:    {box.mr:.4f}")
    print(f"mAP50:     {box.map50:.4f}")
    print(f"mAP50-95:  {box.map:.4f}")

    print("\nModel:", MODEL_PATH)
    print("Test results:", OUTPUT_DIR / "phone_watch_test")
    print("\nTEST EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
