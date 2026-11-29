
from pathlib import Path
from shutil import copytree, copy2, ignore_patterns
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets" / "custom_exam_detector_v2"
OUTPUT = ROOT / "datasets" / "custom_exam_detector_v3"
RAW_NEGATIVE = ROOT / "data" / "hard_examples" / "raw" / "negative"

def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI - VERSION 3 DATASET")
    print("=" * 60)

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if not (SOURCE / "data.yaml").exists():
        raise FileNotFoundError(SOURCE / "data.yaml")

    if not RAW_NEGATIVE.exists():
        raise FileNotFoundError(RAW_NEGATIVE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Version 3 already exists: {OUTPUT}. "
            "Do not overwrite it."
        )

    # Copy Version 2, excluding old Ultralytics cache files.
    print("\nCopying Version 2 dataset...")

    copytree(
        SOURCE,
        OUTPUT,
        ignore=ignore_patterns("*.cache")
    )

    train_images = OUTPUT / "train" / "images"
    train_labels = OUTPUT / "train" / "labels"

    added = 0

    print("\nAdding ten new negative images to training...")

    for number in range(27, 37):
        filename = f"negative_{number:04d}.jpg"
        source_image = RAW_NEGATIVE / filename

        if not source_image.exists():
            raise FileNotFoundError(source_image)

        # Confirm the image is readable.
        with Image.open(source_image) as image:
            image.verify()

        new_name = f"hard_extra_{filename}"

        target_image = train_images / new_name
        target_label = train_labels / (
            Path(new_name).stem + ".txt"
        )

        if target_image.exists() or target_label.exists():
            raise FileExistsError(
                f"Duplicate output: {new_name}"
            )

        copy2(source_image, target_image)

        # Empty YOLO annotation means no target objects.
        target_label.write_text("", encoding="utf-8")

        added += 1
        print(f"Added: {filename}")

    # Update dataset YAML to point to Version 3.
    yaml_path = OUTPUT / "data.yaml"

    with yaml_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config["path"] = OUTPUT.as_posix()

    with yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    print("\nVerifying all splits...")

    for split in ["train", "valid", "test"]:
        image_dir = OUTPUT / split / "images"
        label_dir = OUTPUT / split / "labels"

        images = [
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }
        ]

        missing_labels = [
            p.name for p in images
            if not (label_dir / f"{p.stem}.txt").exists()
        ]

        if missing_labels:
            raise RuntimeError(
                f"Missing labels in {split}: {missing_labels[:5]}"
            )

        print(
            f"{split}: {len(images)} images, "
            f"{len(list(label_dir.glob('*.txt')))} labels"
        )

    print("\n" + "=" * 60)
    print("VERSION 3 DATASET CREATED")
    print("=" * 60)
    print("Additional negative images:", added)
    print("Output:", OUTPUT)
    print("YAML:", yaml_path)
    print("Original Version 1 and Version 2 preserved.")

if __name__ == "__main__":
    main()
