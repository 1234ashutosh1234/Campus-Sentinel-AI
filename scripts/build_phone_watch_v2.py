
from pathlib import Path
from collections import Counter
from shutil import copy2
import yaml

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = ROOT / "datasets" / "custom_exam_detector"
VERIFIED = ROOT / "data" / "hard_examples" / "verified_v2"
OUTPUT = ROOT / "datasets" / "custom_exam_detector_v2"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASS_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
}

CATEGORIES = {
    "mobile_phone_": 0,
    "smartwatch_": 1,
    "negative_": None,
}


def read_and_validate_label(label_path, category):
    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing annotation: {label_path}"
        )

    boxes = []
    class_counts = Counter()

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{label_path.name}, line {line_number}: "
                "Expected 5 YOLO fields."
            )

        try:
            class_id = int(parts[0])
            cx, cy, width, height = map(float, parts[1:])
        except ValueError as error:
            raise ValueError(
                f"Invalid numbers in {label_path.name}"
            ) from error

        if class_id not in CLASS_NAMES:
            raise ValueError(
                f"Unknown class ID {class_id} in {label_path.name}"
            )

        if not all(
            0 <= value <= 1
            for value in (cx, cy, width, height)
        ):
            raise ValueError(
                f"Coordinates outside 0-1 in {label_path.name}"
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Zero-size box in {label_path.name}"
            )

        if (
            cx - width / 2 < -0.001
            or cy - height / 2 < -0.001
            or cx + width / 2 > 1.001
            or cy + height / 2 > 1.001
        ):
            raise ValueError(
                f"Box exceeds image boundaries in {label_path.name}"
            )

        boxes.append(
            f"{class_id} {cx:.8f} {cy:.8f} "
            f"{width:.8f} {height:.8f}"
        )

        class_counts[class_id] += 1


    if category == "negative" and boxes:
        raise ValueError(
            f"Negative image {label_path.name} must have no boxes."
        )

    return boxes, class_counts


def copy_original_split(split):
    source_images = ORIGINAL / split / "images"
    source_labels = ORIGINAL / split / "labels"

    target_images = OUTPUT / split / "images"
    target_labels = OUTPUT / split / "labels"

    if not source_images.exists() or not source_labels.exists():
        raise FileNotFoundError(
            f"Original {split} image or label folder is missing."
        )

    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in source_images.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:
        label_path = source_labels / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Original label missing for {image_path.name}"
            )

        copy2(image_path, target_images / image_path.name)
        copy2(label_path, target_labels / label_path.name)

    return len(images)


def add_verified_images():
    source_images = VERIFIED / "images"
    source_labels = VERIFIED / "labels"

    if not source_images.exists() or not source_labels.exists():
        raise FileNotFoundError(
            "Verified images or labels folder is missing."
        )

    target_images = OUTPUT / "train" / "images"
    target_labels = OUTPUT / "train" / "labels"

    images = sorted(
        path for path in source_images.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    added_counts = Counter()
    added_objects = Counter()

    for image_path in images:

        category = next(
            (
                name for prefix, name in [
                    ("mobile_phone_", "mobile_phone"),
                    ("smartwatch_", "smartwatch"),
                    ("negative_", "negative"),
                ]
                if image_path.name.startswith(prefix)
            ),
            None
        )

        if category is None:
            raise ValueError(
                f"Unrecognised hard-example image: {image_path.name}"
            )

        source_label = source_labels / f"{image_path.stem}.txt"

        boxes, class_counts = read_and_validate_label(
            source_label, category
        )

        new_name = f"hard_{image_path.name}"
        target_image = target_images / new_name
        target_label = target_labels / f"hard_{image_path.stem}.txt"

        if target_image.exists() or target_label.exists():
            raise FileExistsError(
                f"Output filename already exists: {new_name}"
            )

        copy2(image_path, target_image)
        target_label.write_text(
            "\n".join(boxes),
            encoding="utf-8"
        )

        added_counts[category] += 1
        added_objects.update(class_counts)

    return added_counts, added_objects


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI - BUILD MODEL VERSION 2 DATASET")
    print("=" * 60)

    if not (ORIGINAL / "data.yaml").exists():
        raise FileNotFoundError(
            f"Original data.yaml missing: {ORIGINAL}"
        )

    if OUTPUT.exists():
        raise FileExistsError(
            f"Version 2 dataset already exists: {OUTPUT}\n"
            "Do not overwrite it. Inspect or rename it first."
        )

    OUTPUT.mkdir(parents=True)

    try:
        original_counts = {}

        for split in ["train", "valid", "test"]:
            original_counts[split] = copy_original_split(split)
            print(
                f"Copied original {split}: "
                f"{original_counts[split]} images"
            )

        added_counts, added_objects = add_verified_images()

        print("\nAdded verified webcam images:")

        for category in [
            "mobile_phone", "smartwatch", "negative"
        ]:
            print(f"  {category}: {added_counts[category]}")

        print("\nAdded object annotations:")
        print("  Mobile phone:", added_objects[0])
        print("  Smartwatch:", added_objects[1])

        names = {
            0: "mobile_phone",
            1: "smartwatch",
        }

        data_config = {
            "path": OUTPUT.as_posix(),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "names": names,
        }

        with (OUTPUT / "data.yaml").open(
            "w", encoding="utf-8"
        ) as file:
            yaml.safe_dump(
                data_config,
                file,
                sort_keys=False
            )

        # Verify image/label pairing in all three splits.
        print("\nFinal dataset verification:")

        for split in ["train", "valid", "test"]:
            image_dir = OUTPUT / split / "images"
            label_dir = OUTPUT / split / "labels"

            image_files = [
                p for p in image_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
            ]

            missing = [
                p.name for p in image_files
                if not (label_dir / f"{p.stem}.txt").exists()
            ]

            if missing:
                raise RuntimeError(
                    f"Missing labels in {split}: {missing[:5]}"
                )

            print(
                f"  {split}: {len(image_files)} images, "
                f"{len(list(label_dir.glob('*.txt')))} label files"
            )

        total_added = sum(added_counts.values())

        print("\n" + "=" * 60)
        print("VERSION 2 DATASET CREATED SUCCESSFULLY")
        print("=" * 60)

        print(
            "Expected training images:",
            original_counts["train"] + total_added
        )
        print("Validation images:", original_counts["valid"])
        print("Test images:", original_counts["test"])
        print("Output:", OUTPUT)
        print("YAML:", OUTPUT / "data.yaml")

        print(
            "\nOriginal dataset and its test split were not modified."
        )

    except Exception:
        print(
            "\nDATASET CREATION FAILED. "
            "Inspect the error before proceeding."
        )
        raise


if __name__ == "__main__":
    main()
