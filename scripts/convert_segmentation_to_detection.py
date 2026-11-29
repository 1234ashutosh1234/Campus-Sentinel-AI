
from pathlib import Path
from collections import Counter
import shutil
import sys

import yaml


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_CONFIG = (
    PROJECT_ROOT
    / "exports"
    / "Exam Entrance Items.v1i.yolov8"
    / "data_local.yaml"
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "exam_items_detection"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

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


# --------------------------------------------------
# CONVERT ONE ANNOTATION LINE
# --------------------------------------------------

def convert_annotation(line, number_of_classes):
    """
    Supports:
    1. Standard YOLO detection labels (5 values).
    2. YOLO polygon segmentation labels (class + coordinate pairs).

    Polygon annotations become axis-aligned bounding boxes.
    """

    values = line.split()

    if len(values) < 5:
        raise ValueError("Too few annotation values.")

    try:
        class_id = int(values[0])
        coordinates = [float(v) for v in values[1:]]
    except ValueError as error:
        raise ValueError("Invalid numeric annotation.") from error

    if not 0 <= class_id < number_of_classes:
        raise ValueError(f"Invalid class ID: {class_id}")

    if not all(0 <= value <= 1 for value in coordinates):
        raise ValueError("Coordinates must be normalized from 0 to 1.")

    # Already standard detection format.
    if len(values) == 5:
        cx, cy, width, height = coordinates

        if width <= 0 or height <= 0:
            raise ValueError("Invalid bounding-box dimensions.")

        return (
            f"{class_id} {cx:.8f} {cy:.8f} "
            f"{width:.8f} {height:.8f}"
        )

    # Polygon format: class ID followed by x,y coordinate pairs.
    if len(coordinates) < 6 or len(coordinates) % 2 != 0:
        raise ValueError(
            "Invalid polygon: expected at least 3 coordinate pairs."
        )

    xs = coordinates[0::2]
    ys = coordinates[1::2]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    width = x_max - x_min
    height = y_max - y_min

    if width <= 0 or height <= 0:
        raise ValueError("Polygon has zero bounding-box area.")

    # Convert corners to YOLO centre-based bounding box.
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2

    return (
        f"{class_id} "
        f"{cx:.8f} {cy:.8f} "
        f"{width:.8f} {height:.8f}"
    )


# --------------------------------------------------
# MAIN CONVERSION
# --------------------------------------------------

def main():

    if not SOURCE_CONFIG.exists():
        raise FileNotFoundError(
            f"Roboflow configuration not found: {SOURCE_CONFIG}"
        )

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_ROOT}\n"
            "Inspect or rename it before running the conversion again."
        )

    with open(
        SOURCE_CONFIG,
        "r",
        encoding="utf-8-sig",
    ) as file:
        config = yaml.safe_load(file)

    classes = load_classes(config)

    if not classes:
        raise ValueError("No class names found.")

    source_root = Path(config["path"]).resolve()

    print("\nCAMPUS SENTINEL DATA CONVERSION")
    print("=" * 50)

    print("Source:", source_root)
    print("Destination:", OUTPUT_ROOT)

    print("\nClasses:")

    for class_id, name in sorted(classes.items()):
        print(f"{class_id}: {name}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    total_counts = Counter()
    errors = []
    split_map = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }

    try:
        for output_split, source_split in split_map.items():

            source_image_dir = (
                source_root
                / source_split
                / "images"
            )

            source_label_dir = (
                source_root
                / source_split
                / "labels"
            )

            output_image_dir = (
                OUTPUT_ROOT
                / output_split
                / "images"
            )

            output_label_dir = (
                OUTPUT_ROOT
                / output_split
                / "labels"
            )

            if not source_image_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing image folder: {source_image_dir}"
                )

            if not source_label_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing label folder: {source_label_dir}"
                )

            output_image_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_label_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            images = [
                p for p in source_image_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
            ]

            if not images:
                raise ValueError(
                    f"No images found in {source_image_dir}"
                )

            print(
                f"\nProcessing {output_split}: "
                f"{len(images)} images"
            )

            split_counts = Counter()

            for image_path in images:

                source_label = (
                    source_label_dir
                    / f"{image_path.stem}.txt"
                )

                if not source_label.exists():
                    raise FileNotFoundError(
                        f"Missing annotation: {source_label}"
                    )

                lines = [
                    line.strip()
                    for line in source_label.read_text(
                        encoding="utf-8-sig"
                    ).splitlines()
                    if line.strip()
                ]

                converted_lines = []

                for line_number, line in enumerate(lines, 1):
                    try:
                        converted = convert_annotation(
                            line,
                            len(classes),
                        )

                    except ValueError as error:
                        raise ValueError(
                            f"{source_label.name}, "
                            f"line {line_number}: {error}"
                        ) from error

                    converted_lines.append(converted)

                    class_id = int(converted.split()[0])
                    split_counts[class_id] += 1
                    total_counts[class_id] += 1

                # Copy original image without modification.
                shutil.copy2(
                    image_path,
                    output_image_dir / image_path.name,
                )

                # Save the converted detection annotations.
                output_label = (
                    output_label_dir
                    / f"{image_path.stem}.txt"
                )

                output_label.write_text(
                    "\n".join(converted_lines)
                    + ("\n" if converted_lines else ""),
                    encoding="utf-8",
                )

            print("Converted object instances:")

            for class_id, name in sorted(classes.items()):
                print(
                    f"  {name}: {split_counts.get(class_id, 0)}"
                )

        # Create a standard detection dataset YAML.
        output_config = {
            "path": OUTPUT_ROOT.as_posix(),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": {
                class_id: name
                for class_id, name in sorted(classes.items())
            },
        }

        with open(
            OUTPUT_ROOT / "data.yaml",
            "w",
            encoding="utf-8",
        ) as file:
            yaml.safe_dump(
                output_config,
                file,
                sort_keys=False,
                allow_unicode=True,
            )

    except Exception as error:
        shutil.rmtree(OUTPUT_ROOT, ignore_errors=True)
        print(f"\nCONVERSION FAILED: {error}")
        sys.exit(1)

    print("\n" + "=" * 50)
    print("CONVERSION COMPLETED SUCCESSFULLY")

    print("\nTotal object instances:")

    for class_id, name in sorted(classes.items()):
        print(
            f"{class_id}: {name} = "
            f"{total_counts.get(class_id, 0)}"
        )

    print("\nNew dataset:", OUTPUT_ROOT)
    print("New YAML:", OUTPUT_ROOT / "data.yaml")
    print("\nOriginal Roboflow export was not modified.")


if __name__ == "__main__":
    main()
