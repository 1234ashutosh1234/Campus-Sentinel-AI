from pathlib import Path
import sys

import yaml
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET_YAML = ROOT / "datasets" / "custom_exam_detector_v4" / "data.yaml"
DATASET_ROOT = DATASET_YAML.parent.resolve()
BASE_MODEL = (
    ROOT / "runs" / "campus_sentinel" / "phone_watch_v1" / "weights" / "best.pt"
)
PROJECT = ROOT / "runs" / "campus_sentinel"

# Use a new run name. This preserves the first two failed attempts.
NAME = "phone_watch_v4_retry2"
OUTPUT = PROJECT / NAME

# A separate YAML file with an absolute dataset root. The original data.yaml
# created by the dataset builder is not edited.
TRAIN_DATASET_YAML = DATASET_ROOT / "data_train_absolute_retry2.yaml"

EXPECTED_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
    2: "traditional_looking_watch",
}


def normalize_names(raw_names):
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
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
    print("=" * 70)
    print("CAMPUS SENTINEL AI - MODEL VERSION 4 TRAINING (YAML PATH FIX)")
    print("=" * 70)

    if not DATASET_YAML.is_file():
        raise FileNotFoundError(f"V4 dataset YAML not found: {DATASET_YAML}")
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"V1 base checkpoint not found: {BASE_MODEL}")
    if OUTPUT.exists():
        raise FileExistsError(
            f"Training output already exists; refusing to overwrite it:\n{OUTPUT}"
        )

    with DATASET_YAML.open("r", encoding="utf-8") as file:
        source_config = yaml.safe_load(file)
    if not isinstance(source_config, dict):
        raise ValueError("V4 data.yaml is empty or invalid.")

    names = normalize_names(source_config.get("names"))
    if names != EXPECTED_NAMES:
        raise ValueError(
            "Unexpected V4 class mapping.\n"
            f"Expected: {EXPECTED_NAMES}\n"
            f"Found:    {names}"
        )

    split_paths = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
    }
    for split, relative_path in split_paths.items():
        image_dir = DATASET_ROOT / relative_path
        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"Expected {split} images folder not found: {image_dir}"
            )
        image_count = sum(1 for p in image_dir.iterdir() if p.is_file())
        if image_count == 0:
            raise RuntimeError(f"No images found in {image_dir}")

    # Ultralytics expects data= to be a YAML filepath, not a Python dict.
    # Create a new YAML containing an absolute root to avoid the earlier
    # relative-path resolution issue. Never change the dataset's original YAML.
    train_config = {
        "path": DATASET_ROOT.as_posix(),
        "train": split_paths["train"],
        "val": split_paths["val"],
        "test": split_paths["test"],
        "nc": 3,
        "names": EXPECTED_NAMES,
    }
    yaml_text = yaml.safe_dump(train_config, sort_keys=False, allow_unicode=True)

    if TRAIN_DATASET_YAML.exists():
        existing_text = TRAIN_DATASET_YAML.read_text(encoding="utf-8")
        if existing_text != yaml_text:
            raise FileExistsError(
                "The generated training YAML already exists but does not match. "
                f"Inspect it before proceeding:\n{TRAIN_DATASET_YAML}"
            )
    else:
        TRAIN_DATASET_YAML.write_text(yaml_text, encoding="utf-8")

    # Read back the generated YAML and verify its root and class mapping.
    with TRAIN_DATASET_YAML.open("r", encoding="utf-8") as file:
        check_config = yaml.safe_load(file)
    if Path(check_config["path"]).resolve() != DATASET_ROOT:
        raise ValueError("Generated training YAML has an incorrect dataset root.")
    if normalize_names(check_config.get("names")) != EXPECTED_NAMES:
        raise ValueError("Generated training YAML has an incorrect class mapping.")

    print("Ultralytics version:", ultralytics.__version__)
    print("Base checkpoint:", BASE_MODEL)
    print("Original dataset YAML (unchanged):", DATASET_YAML)
    print("Training YAML (absolute path):", TRAIN_DATASET_YAML)
    print("Resolved dataset root:", DATASET_ROOT)
    print("Train images:", DATASET_ROOT / split_paths["train"])
    print("Validation images:", DATASET_ROOT / split_paths["val"])
    print("Test images:", DATASET_ROOT / split_paths["test"])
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
    print("This run writes to phone_watch_v4_retry2.")

    model.train(
        data=str(TRAIN_DATASET_YAML),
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
    print("\n" + "=" * 70)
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
