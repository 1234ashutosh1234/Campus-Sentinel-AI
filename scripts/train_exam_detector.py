
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "exam_items" / "data.yaml"

OUTPUT_DIR = ROOT / "runs" / "exam_detection"
RUN_NAME = "campus_items_v1"


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATA_YAML}"
        )

    train_dir = ROOT / "data" / "exam_items" / "images" / "train"
    val_dir = ROOT / "data" / "exam_items" / "images" / "val"

    if not list(train_dir.glob("*")):
        raise RuntimeError(
            "Add training images and their YOLO labels first."
        )

    if not list(val_dir.glob("*")):
        raise RuntimeError(
            "Add validation images and their YOLO labels first."
        )

    print("Loading pretrained YOLO26 nano model...")

    model = YOLO("yolo26n.pt")

    print("Starting custom exam-item detector training...")

    results = model.train(
        data=str(DATA_YAML),
        epochs=60,
        imgsz=640,
        batch=4,
        patience=15,
        workers=0,
        pretrained=True,
        project=str(OUTPUT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
    )

    best_weights = (
        Path(results.save_dir) / "weights" / "best.pt"
    )

    print("\nTraining finished.")
    print(f"Best model location: {best_weights}")

    if best_weights.exists():
        print("The trained weights are ready for evaluation.")
    else:
        print(
            "Best weights were not found. Check the training logs."
        )


if __name__ == "__main__":
    main()
