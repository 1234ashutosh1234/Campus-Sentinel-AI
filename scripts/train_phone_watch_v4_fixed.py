from pathlib import Path
import sys

import yaml
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "custom_exam_detector_v4" / "data.yaml"
BASE_MODEL = (
    ROOT / "runs" / "campus_sentinel" / "phone_watch_v1" / "weights" / "best.pt"
)
PROJECT = ROOT / "runs" / "campus_sentinel"
# Use a fresh run name so the failed first attempt is preserved untouched.
NAME = "phone_watch_v4_retry"
OUTPUT = PROJECT / NAME

EXPECTED_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
    2: "traditional_looking_watch",
}


def normalize_names(raw_names):
    if isinstance(raw_names, list):
        return {index: str(name) for index, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        result = {}
        for key, value in raw_names.items():
            try:
                result[int(key)] = str(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid class ID in data.yaml: {key!r}") from exc
        return result
    raise ValueError("data.yaml 'names' must be a list or dictionary.")


def main():
    print("=" * 68)
    print("CAMPUS SENTINEL AI - MODEL VERSION 4 TRAINING (PATH FIX)")
    print("=" * 68)

    if not DATASET.is_file():
        raise FileNotFoundError(f"V4 dataset YAML not found: {DATASET}")
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"V1 base checkpoint not found: {BASE_MODEL}")
    if OUTPUT.exists():
        raise FileExistsError(
            "Retry output already exists; refusing to overwrite it:\n" + str(OUTPUT)
        )

    with DATASET.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("V4 data.yaml is empty or invalid.")

    names = normalize_names(config.get("names"))
    if names != EXPECTED_NAMES:
        raise ValueError(
            f"Unexpected class mapping. Expected {EXPECTED_NAMES}, found {names}"
        )

    # Ultralytics interpreted the relative YAML path against its configured
    # datasets directory instead of the V4 dataset folder in this environment.
    # Set an absolute path in the in-memory config; the on-disk YAML is untouched.
    dataset_root = DATASET.parent.resolve()
    split_paths = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
    }
    for split, relative_path in split_paths.items():
        image_dir = dataset_root / relative_path
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected {split} images folder not found: {image_dir}")

    config["path"] = str(dataset_root)
    config.update(split_paths)
    config["nc"] = 3
    config["names"] = EXPECTED_NAMES

    print("Ultralytics version:", ultralytics.__version__)
    print("Base checkpoint:", BASE_MODEL)
    print("Dataset YAML:", DATASET)
    print("Resolved dataset root:", dataset_root)
    print("Train images:", dataset_root / split_paths["train"])
    print("Validation images:", dataset_root / split_paths["val"])
    print("Test images:", dataset_root / split_paths["test"])
    print("Output:", OUTPUT)
    print("Classes:")
    for class_id, class_name in EXPECTED_NAMES.items():
        print(f"  {class_id}: {class_name}")

    print("\nTraining settings:")
    print("  Epochs: 4")
    print("  Image size: 512")
    print("  Batch size: 4")
    print("  Device: CPU")
    print("  Optimizer: AdamW")
    print("  Initial learning rate: 0.0002")
    print("  Seed: 42")

    model = YOLO(str(BASE_MODEL))
    print("\nStarting V4 fine-tuning...")
    print("This retry writes to phone_watch_v4_retry; the previous attempt is preserved.")

    model.train(
        data=config,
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
        sys.exit(1)


if __name__ == "__main__":
    main()
