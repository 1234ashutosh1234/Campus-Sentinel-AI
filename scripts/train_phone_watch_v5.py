"""Train Campus Sentinel AI V5 (mobile phone + smartwatch only).

This script reads the already-audited V5 dataset and starts from the V1
checkpoint. It writes a separate absolute-path dataset YAML and a new run
folder; it never edits V1-V4 datasets or model checkpoints.
"""

from __future__ import annotations

from pathlib import Path
import sys

import ultralytics
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "datasets" / "custom_exam_detector_v5"
SOURCE_YAML = DATASET_DIR / "data.yaml"
TRAINING_YAML = DATASET_DIR / "data_train_absolute_v5.yaml"

BASE_MODEL = (
    ROOT
    / "runs"
    / "campus_sentinel"
    / "phone_watch_v1"
    / "weights"
    / "best.pt"
)

PROJECT = ROOT / "runs" / "campus_sentinel"
RUN_NAME = "phone_watch_v5"
OUTPUT = PROJECT / RUN_NAME

EXPECTED_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
}

SPLIT_PATHS = {
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
}


def normalize_names(raw_names: object) -> dict[int, str]:
    """Normalize YAML list/dict class names to an integer-key dictionary."""
    if isinstance(raw_names, list):
        return {index: str(name) for index, name in enumerate(raw_names)}

    if isinstance(raw_names, dict):
        normalized: dict[int, str] = {}
        for key, value in raw_names.items():
            try:
                class_id = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid class ID in data.yaml: {key!r}") from exc
            normalized[class_id] = str(value)
        return normalized

    raise ValueError("V5 data.yaml 'names' must be a list or dictionary.")


def load_and_validate_source_yaml() -> dict:
    if not SOURCE_YAML.is_file():
        raise FileNotFoundError(f"V5 dataset YAML not found: {SOURCE_YAML}")

    with SOURCE_YAML.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("V5 data.yaml is empty or invalid.")

    names = normalize_names(config.get("names"))
    if names != EXPECTED_NAMES:
        raise ValueError(
            "Unexpected V5 class mapping.\n"
            f"Expected: {EXPECTED_NAMES}\n"
            f"Found:    {names}"
        )

    return config


def make_absolute_training_yaml(source_config: dict) -> None:
    """Create a separate YAML with paths rooted at the V5 dataset folder."""
    dataset_root = DATASET_DIR.resolve()

    for split, relative_path in SPLIT_PATHS.items():
        image_dir = dataset_root / relative_path
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image folder: {image_dir}")

    training_config = dict(source_config)
    training_config["path"] = str(dataset_root)
    training_config.update(SPLIT_PATHS)
    training_config["nc"] = 2
    training_config["names"] = EXPECTED_NAMES

    # Do not silently overwrite an existing generated config.
    if TRAINING_YAML.exists():
        with TRAINING_YAML.open("r", encoding="utf-8") as file:
            existing = yaml.safe_load(file)
        if existing != training_config:
            raise FileExistsError(
                "An absolute-path V5 training YAML already exists but does not "
                "match the current dataset configuration. Inspect it manually; "
                f"the script will not overwrite it:\n{TRAINING_YAML}"
            )
    else:
        with TRAINING_YAML.open("w", encoding="utf-8") as file:
            yaml.safe_dump(training_config, file, sort_keys=False)

    # Read back and validate the exact file that Ultralytics will receive.
    with TRAINING_YAML.open("r", encoding="utf-8") as file:
        check = yaml.safe_load(file)

    if check.get("path") != str(dataset_root):
        raise ValueError("Absolute dataset root in generated YAML is incorrect.")
    if normalize_names(check.get("names")) != EXPECTED_NAMES:
        raise ValueError("Class mapping in generated training YAML is incorrect.")


def main() -> int:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - MODEL VERSION 5 TRAINING")
    print("=" * 68)

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"V5 dataset folder not found: {DATASET_DIR}")
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"V1 base checkpoint not found: {BASE_MODEL}")
    if OUTPUT.exists():
        raise FileExistsError(
            "V5 training output already exists. To protect previous results, "
            f"this script will not overwrite it:\n{OUTPUT}"
        )

    source_config = load_and_validate_source_yaml()
    make_absolute_training_yaml(source_config)

    print("Ultralytics version:", ultralytics.__version__)
    print("Starting checkpoint:", BASE_MODEL)
    print("Original dataset YAML (unchanged):", SOURCE_YAML)
    print("Training YAML (absolute paths):", TRAINING_YAML)
    print("Dataset root:", DATASET_DIR.resolve())
    print("Output:", OUTPUT)
    print("Classes:")
    for class_id, name in EXPECTED_NAMES.items():
        print(f"  {class_id}: {name}")

    print("\nTraining configuration (controlled first V5 run):")
    print("  Epochs: 4")
    print("  Image size: 512")
    print("  Batch size: 4")
    print("  Device: CPU")
    print("  Workers: 0")
    print("  Optimizer: AdamW")
    print("  Initial learning rate: 0.0002")
    print("  Seed: 42")

    print(
        "\nNOTE: V5 validation and test splits contain no fully empty-label "
        "images. These metrics alone cannot measure false alerts on empty "
        "scenes or ordinary watches. A separately verified negative test "
        "set is still required before enabling audible smartwatch alerts."
    )

    model = YOLO(str(BASE_MODEL))
    print("\nStarting V5 fine-tuning...")
    print("V1-V4 checkpoints and datasets will not be modified.")

    model.train(
        data=str(TRAINING_YAML),  # Ultralytics receives a YAML path, not a dict.
        epochs=4,
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,
        project=str(PROJECT),
        name=RUN_NAME,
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
        print("VERSION 5 TRAINING COMPLETED")
        print("Best checkpoint:", best)
        print("Best checkpoint size:", round(best.stat().st_size / 1048576, 2), "MB")
        if last.is_file():
            print("Last checkpoint:", last)
    else:
        print("Training ended, but best.pt was not found.")
        print("Check the Ultralytics training output above.")
        return 1

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\nV5 TRAINING NOT STARTED/COMPLETED: {error}", file=sys.stderr)
        raise
