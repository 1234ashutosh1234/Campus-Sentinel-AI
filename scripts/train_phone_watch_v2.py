
from pathlib import Path
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET_YAML = (
    ROOT / "datasets"
    / "custom_exam_detector_v2"
    / "data.yaml"
)

BASE_MODEL = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

PROJECT_DIR = ROOT / "runs" / "campus_sentinel"
RUN_NAME = "phone_watch_v2"

OUTPUT_DIR = PROJECT_DIR / RUN_NAME


def main():

    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("CUSTOM YOLO26 - MODEL VERSION 2")
    print("=" * 60)

    # Check required files.
    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_YAML}"
        )

    if not BASE_MODEL.exists():
        raise FileNotFoundError(
            f"Starting model not found: {BASE_MODEL}"
        )

    # Never overwrite an existing training run.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Training output already exists: {OUTPUT_DIR}\n"
            "Rename or inspect that folder before starting another run."
        )

    with DATASET_YAML.open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    names = config.get("names", {})

    print("\nDataset classes:")
    print(names)

    if len(names) != 2:
        raise ValueError(
            "Expected exactly two classes: mobile_phone and smartwatch."
        )

    print("\nStarting weights:", BASE_MODEL)
    print("Dataset:", DATASET_YAML)
    print("Epochs: 8")
    print("Image size: 512")
    print("Batch size: 4")
    print("Device: CPU")
    print("Learning rate: 0.0005")

    print("\nLoading existing custom model...")

    model = YOLO(str(BASE_MODEL))

    print("\nStarting Version 2 fine-tuning...")

    model.train(
        data=str(DATASET_YAML),

        epochs=8,
        imgsz=512,
        batch=4,

        device="cpu",
        workers=0,

        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=False,

        pretrained=True,
        optimizer="AdamW",

        lr0=0.0005,
        lrf=0.01,
        weight_decay=0.0005,

        warmup_epochs=1,
        patience=4,

        mosaic=0.3,
        close_mosaic=3,

        cache=False,
        amp=False,

        save=True,
        save_period=2,
        plots=True,
        val=True,

        seed=42,
        deterministic=True,
        verbose=True,
    )

    best_model = OUTPUT_DIR / "weights" / "best.pt"

    print("\n" + "=" * 60)
    print("VERSION 2 TRAINING FINISHED")
    print("=" * 60)

    if best_model.exists():
        print("BEST MODEL:", best_model)
        print(
            "Model size:",
            round(best_model.stat().st_size / (1024 * 1024), 2),
            "MB"
        )
    else:
        print("WARNING: best.pt was not found.")

    print("Results:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
