from pathlib import Path
import sys

import yaml
import ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "custom_exam_detector_v4" / "data.yaml"
BASE_MODEL = (
    ROOT
    / "runs"
    / "campus_sentinel"
    / "phone_watch_v1"
    / "weights"
    / "best.pt"
)

PROJECT = ROOT / "runs" / "campus_sentinel"
NAME = "phone_watch_v4"
OUTPUT = PROJECT / NAME

EXPECTED_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
    2: "traditional_looking_watch",
}


def normalize_names(raw_names):
    """Convert YAML list/dict class names into {integer_id: class_name}."""
    if isinstance(raw_names, list):
        return {index: str(name) for index, name in enumerate(raw_names)}

    if isinstance(raw_names, dict):
        normalized = {}
        for key, value in raw_names.items():
            try:
                class_id = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid class ID in data.yaml names: {key!r}"
                ) from exc
            normalized[class_id] = str(value)
        return normalized

    raise ValueError("data.yaml 'names' must be a list or dictionary.")


def main():
    print("=" * 68)
    print("CAMPUS SENTINEL AI - MODEL VERSION 4 TRAINING")
    print("=" * 68)

    if not DATASET.is_file():
        raise FileNotFoundError(f"V4 dataset YAML not found: {DATASET}")

    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"V1 base checkpoint not found: {BASE_MODEL}")

    if OUTPUT.exists():
        raise FileExistsError(
            "V4 training output already exists. To protect previous results, "
            f"this script will not overwrite it:\n{OUTPUT}"
        )

    with DATASET.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("V4 data.yaml is empty or invalid.")

    names = normalize_names(config.get("names"))
    if names != EXPECTED_NAMES:
        raise ValueError(
            "V4 class mapping does not match the expected mapping.\n"
            f"Expected: {EXPECTED_NAMES}\n"
            f"Found:    {names}"
        )

    for split in ("train", "val", "test"):
        if split not in config:
            raise ValueError(f"V4 data.yaml is missing the '{split}' entry.")

    print("Ultralytics version:", ultralytics.__version__)
    print("Base checkpoint:", BASE_MODEL)
    print("Dataset YAML:", DATASET)
    print("Output:", OUTPUT)
    print("Classes:")
    for class_id, class_name in EXPECTED_NAMES.items():
        print(f"  {class_id}: {class_name}")

    # Keep the same training settings as V3 for a controlled first run.
    # The V1 checkpoint has a 2-class detection head. Ultralytics transfers
    # compatible pretrained weights and adapts the detection head for the
    # 3-class V4 dataset; all three classes are then learned during training.
    print("\nTraining settings:")
    print("  Epochs: 4")
    print("  Image size: 512")
    print("  Batch size: 4")
    print("  Device: CPU")
    print("  Workers: 0")
    print("  Optimizer: AdamW")
    print("  Initial learning rate: 0.0002")
    print("  Seed: 42")

    model = YOLO(str(BASE_MODEL))

    print("\nStarting V4 fine-tuning...")
    print("Do not close this terminal while training is running.")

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
    last = OUTPUT / "weights" / "last.pt"

    print("\n" + "=" * 68)
    if best.is_file():
        print("VERSION 4 TRAINING COMPLETED")
        print("Best model:", best)
        print("Best model size:", round(best.stat().st_size / 1048576, 2), "MB")
        if last.is_file():
            print("Last checkpoint:", last)
    else:
        print("Training ended, but best.pt was not found.")
        print("Check the Ultralytics training output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
