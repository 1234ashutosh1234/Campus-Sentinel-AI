
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_YAML = (
    PROJECT_ROOT
    / "datasets"
    / "custom_exam_detector"
    / "data.yaml"
)

RUNS_DIR = PROJECT_ROOT / "runs" / "campus_sentinel"
RUN_NAME = "phone_watch_v1"


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("CUSTOM YOLO26 TRAINING")
    print("=" * 60)

    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {DATASET_YAML}"
        )

    print("Dataset:", DATASET_YAML)
    print("Model: YOLO26 Nano")
    print("Device: CPU")
    print("Classes: mobile_phone, smartwatch")
    print("Epochs: 15")
    print("Image size: 512")
    print("\nLoading pretrained YOLO26 Nano model...")

    model = YOLO("yolo26n.pt")

    print("\nStarting custom training...")

    results = model.train(
        data=str(DATASET_YAML),

        epochs=15,
        imgsz=512,
        batch=4,

        device="cpu",
        workers=0,

        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,

        pretrained=True,
        optimizer="auto",

        patience=5,
        save=True,
        save_period=5,
        plots=True,

        cache=False,
        amp=False,
        verbose=True,
        seed=42,
        deterministic=True,
    )

    best_weights = (
        RUNS_DIR
        / RUN_NAME
        / "weights"
        / "best.pt"
    )

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    if best_weights.exists():
        print("BEST MODEL:", best_weights)
        print("Model file size:",
              round(best_weights.stat().st_size / (1024 * 1024), 2),
              "MB")
    else:
        print("Best weights were not found.")
        print("Check the training logs for errors.")

    print("Training results:", RUNS_DIR / RUN_NAME)


if __name__ == "__main__":
    main()
