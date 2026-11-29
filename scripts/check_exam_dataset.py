
from pathlib import Path
from collections import Counter

import yaml
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = (
    PROJECT_ROOT
    / "exports"
    / "Exam Entrance Items.v1i.yolov8"
    / "data_local.yaml"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def load_classes(config):
    names = config.get("names", {})

    if isinstance(names, list):
        return {
            index: str(name)
            for index, name in enumerate(names)
        }

    return {
        int(class_id): str(name)
        for class_id, name in names.items()
    }


def resolve_path(root, value):
    path = Path(value)

    if not path.is_absolute():
        path = root / path

    return path.resolve()


def main():
    if not DATA_YAML.exists():
        print(f"ERROR: Missing dataset YAML: {DATA_YAML}")
        sys.exit(1)

    with open(DATA_YAML, "r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    root = Path(config["path"]).resolve()
    classes = load_classes(config)

    if not classes:
        raise ValueError("No classes found in dataset YAML.")

    print("\nCAMPUS SENTINEL DATASET REPORT")
    print("=" * 50)
    print("Dataset:", root)

    print("\nCLASS MAPPING")

    for class_id, class_name in sorted(classes.items()):
        print(f"{class_id}: {class_name}")

    errors = []
    all_counts = {}

    for split in ("train", "val", "test"):
        if not config.get(split):
            if split == "test":
                print("\nTest split: not configured")
                continue

            errors.append(f"{split} path is missing.")
            continue

        image_dir = resolve_path(root, config[split])

        # YOLO directory convention:
        # train/images -> train/labels
        label_dir = image_dir.parent / "labels"

        if not image_dir.is_dir():
            errors.append(
                f"{split}: image folder not found: {image_dir}"
            )
            continue

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        counts = Counter()
        annotated_images = 0
        background_images = 0
        missing_label_files = 0

        print(f"\n{split.upper()} SPLIT")
        print("-" * 50)
        print("Image folder:", image_dir)
        print("Images:", len(images))

        if not images:
            errors.append(f"{split}: no images found.")
            continue

        for image_path in images:
            label_path = label_dir / (
                image_path.stem + ".txt"
            )

            # Missing or empty label means a background image.
            if not label_path.exists():
                missing_label_files += 1
                background_images += 1
                continue

            lines = [
                line.strip()
                for line in label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()
                if line.strip()
            ]

            if not lines:
                background_images += 1
                continue

            annotated_images += 1

            for line_number, line in enumerate(lines, 1):
                parts = line.split()

                if len(parts) != 5:
                    errors.append(
                        f"{label_path.name}:{line_number}: "
                        "expected 5 YOLO fields."
                    )
                    continue

                try:
                    class_id = int(parts[0])
                    x, y, width, height = map(
                        float, parts[1:]
                    )
                except ValueError:
                    errors.append(
                        f"{label_path.name}:{line_number}: "
                        "invalid numeric annotation."
                    )
                    continue

                if class_id not in classes:
                    errors.append(
                        f"{label_path.name}:{line_number}: "
                        f"unknown class ID {class_id}."
                    )
                    continue

                if not all(
                    0 <= value <= 1
                    for value in (x, y, width, height)
                ):
                    errors.append(
                        f"{label_path.name}:{line_number}: "
                        "coordinates must be between 0 and 1."
                    )
                    continue

                if width <= 0 or height <= 0:
                    errors.append(
                        f"{label_path.name}:{line_number}: "
                        "box width and height must be positive."
                    )
                    continue

                counts[class_id] += 1

        all_counts[split] = counts

        print("Images with objects:", annotated_images)
        print("Background images:", background_images)
        print("Images without label files:", missing_label_files)
        print("\nObject instances:")

        for class_id, class_name in sorted(classes.items()):
            print(
                f"  {class_name}: "
                f"{counts.get(class_id, 0)}"
            )

        # Missing label files can indicate an export problem.
        if missing_label_files:
            print(
                "WARNING: Check whether missing label files "
                "are intentional negative/background images."
            )

    print("\n" + "=" * 50)
    print("DATASET SUMMARY")

    for class_id, class_name in sorted(classes.items()):
        train_count = all_counts.get(
            "train", Counter()
        ).get(class_id, 0)

        print(
            f"{class_name}: {train_count} training instances"
        )

        if train_count == 0:
            print(
                f"WARNING: No training examples for {class_name}."
            )

    if errors:
        print("\nDATASET CHECK FAILED:")

        for error in errors:
            print("-", error)

        sys.exit(1)

    print("\nDataset paths and annotation formats look valid.")

    train_images = len(
        list(
            (
                resolve_path(root, config["train"])
            ).glob("*")
        )
    )

    if train_images < 100:
        print(
            "\nWARNING: This dataset is too small for dependable "
            "custom object-detector training."
        )

    print("Inspection complete.")


if __name__ == "__main__":
    main()
