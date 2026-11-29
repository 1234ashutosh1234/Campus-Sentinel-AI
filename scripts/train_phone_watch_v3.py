
from pathlib import Path
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets" / "custom_exam_detector_v3" / "data.yaml"
)

# Start from Version 1 because it performed better
# than Version 2 on the unchanged test set.
BASE_MODEL = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

PROJECT = ROOT / "runs" / "campus_sentinel"
NAME = "phone_watch_v3"
OUTPUT = PROJECT / NAME


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI - MODEL VERSION 3")
    print("=" * 60)

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not BASE_MODEL.exists():
        raise FileNotFoundError(BASE_MODEL)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Version 3 output already exists: {OUTPUT}"
        )

    with DATASET.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if len(config["names"]) != 2:
        raise ValueError("Expected two detection classes.")

    print("Base checkpoint:", BASE_MODEL)
    print("Dataset:", DATASET)
    print("Epochs: 4")
    print("Image size: 512")
    print("Batch size: 4")
    print("Device: CPU")
    print("Learning rate: 0.0002")

    model = YOLO(str(BASE_MODEL))

    print("\nStarting fine-tuning...")

    model.train(
        data=str(DATASET),
        epochs=4,
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,

        project=str(PROJECT),
        name=NAME,
        exist_ok=False,

        optimizer="AdamW",
        lr0=0.0002,
        lrf=0.1,
        weight_decay=0.0005,

        warmup_epochs=0.5,
        patience=2,

        mosaic=0.2,
        close_mosaic=2,

        cache=False,
        amp=False,
        pretrained=True,
        save=True,
        save_period=2,
        plots=True,
        val=True,

        seed=42,
        deterministic=True,
        verbose=True,
    )

    best = OUTPUT / "weights" / "best.pt"

    print("\n" + "=" * 60)

    if best.exists():
        print("VERSION 3 TRAINING COMPLETED")
        print("Best model:", best)
        print("Size:", round(best.stat().st_size / 1048576, 2), "MB")
    else:
        print("Training finished, but best.pt was not found.")

if __name__ == "__main__":
    main()
