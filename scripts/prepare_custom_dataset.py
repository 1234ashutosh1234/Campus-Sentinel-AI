
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from collections import Counter
import shutil
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "custom_exam_detector"

DATASETS = [
    {
        "zip": PROJECT_ROOT / "datasets/public/mobile_phone.zip.zip",
        "tag": "phone",
        "target_class": 0,
    },
    {
        "zip": PROJECT_ROOT / "datasets/public/smartwatch.zip.zip",
        "tag": "watch",
        "target_class": 1,
    },
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

SPLIT_NAMES = {
    "train": "train",
    "valid": "valid",
    "val": "valid",
    "test": "test",
}


def get_class_names(config):
    names = config.get("names", {})

    if isinstance(names, list):
        return {
            index: str(name)
            for index, name in enumerate(names)
        }

    return {
        int(index): str(name)
        for index, name in names.items()
    }


def intersection_over_union(box1, box2):
    # Each box is [center_x, center_y, width, height]
    x1_min = box1[0] - box1[2] / 2
    y1_min = box1[1] - box1[3] / 2
    x1_max = box1[0] + box1[2] / 2
    y1_max = box1[1] + box1[3] / 2

    x2_min = box2[0] - box2[2] / 2
    y2_min = box2[1] - box2[3] / 2
    x2_max = box2[0] + box2[2] / 2
    y2_max = box2[1] + box2[3] / 2

    intersection_width = max(
        0.0, min(x1_max, x2_max) - max(x1_min, x2_min)
    )
    intersection_height = max(
        0.0, min(y1_max, y2_max) - max(y1_min, y2_min)
    )

    intersection = intersection_width * intersection_height

    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def parse_annotation(line, class_names, target_class):
    parts = line.strip().split()

    if not parts:
        return None

    source_class = int(parts[0])

    if source_class not in class_names:
        raise ValueError(f"Unknown class ID: {source_class}")

    values = [float(value) for value in parts[1:]]

    # Standard YOLO bounding box:
    # class_id center_x center_y width height
    if len(values) == 4:
        cx, cy, width, height = values

        if not all(0 <= value <= 1 for value in values):
            raise ValueError("Bounding box values outside 0-1")

        if width <= 0 or height <= 0:
            raise ValueError("Bounding box has zero size")

        return [target_class, cx, cy, width, height]

    # YOLO segmentation polygon:
    # class_id x1 y1 x2 y2 x3 y3 ...
    if len(values) >= 6 and len(values) % 2 == 0:

        if not all(0 <= value <= 1 for value in values):
            raise ValueError("Polygon values outside 0-1")

        x_points = values[0::2]
        y_points = values[1::2]

        x_min = min(x_points)
        x_max = max(x_points)
        y_min = min(y_points)
        y_max = max(y_points)

        width = x_max - x_min
        height = y_max - y_min

        if width <= 0 or height <= 0:
            raise ValueError("Polygon has zero size")

        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2

        return [target_class, cx, cy, width, height]

    raise ValueError(
        f"Unsupported annotation with {len(parts)} fields"
    )


def convert_label_file(
    archive,
    label_path,
    class_names,
    target_class,
    stats,
):
    if label_path not in archive.namelist():
        stats["missing_labels"] += 1
        return []

    content = archive.read(label_path).decode(
        "utf-8", errors="replace"
    )

    boxes = []

    for line in content.splitlines():

        if not line.strip():
            continue

        try:
            parts = line.split()

            if len(parts) == 5:
                stats["original_boxes"] += 1
            else:
                stats["converted_polygons"] += 1

            box = parse_annotation(
                line,
                class_names,
                target_class
            )

            if box is not None:
                boxes.append(box)

        except (ValueError, IndexError) as error:
            stats["invalid_rows"] += 1
            print(
                f"Skipped annotation in {label_path}: {error}"
            )

    # Remove near-identical duplicate boxes created when
    # multiple phone subclasses describe the same phone.
    unique_boxes = []

    for box in boxes:
        coords = box[1:]

        duplicate = any(
            intersection_over_union(coords, existing[1:]) >= 0.95
            for existing in unique_boxes
        )

        if duplicate:
            stats["duplicates_removed"] += 1
        else:
            unique_boxes.append(box)

    return unique_boxes


def prepare_dataset():

    print("\nCAMPUS SENTINEL AI")
    print("CUSTOM DATASET PREPARATION")
    print("=" * 55)

    for dataset in DATASETS:
        if not dataset["zip"].exists():
            raise FileNotFoundError(
                f"ZIP file missing: {dataset['zip']}"
            )

    # Rebuild only the generated custom dataset folder.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split in ("train", "valid", "test"):
        (OUTPUT_DIR / split / "images").mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_DIR / split / "labels").mkdir(
            parents=True, exist_ok=True
        )

    stats = Counter()
    image_counts = Counter()
    class_counts = Counter()

    for dataset in DATASETS:

        zip_path = dataset["zip"]
        tag = dataset["tag"]
        target_class = dataset["target_class"]

        print(f"\nProcessing: {zip_path.name}")

        with ZipFile(zip_path, "r") as archive:

            members = [
                name for name in archive.namelist()
                if not name.endswith("/")
            ]

            yaml_files = [
                name for name in members
                if PurePosixPath(name).name.lower()
                in ("data.yaml", "data.yml")
            ]

            if not yaml_files:
                raise ValueError(
                    f"No data.yaml inside {zip_path.name}"
                )

            config = yaml.safe_load(
                archive.read(yaml_files[0])
            )

            class_names = get_class_names(config)

            print("Source classes:")
            for index, name in sorted(class_names.items()):
                print(f"  {index}: {name}")

            image_files = [
                name for name in members
                if PurePosixPath(name).suffix.lower()
                in IMAGE_EXTENSIONS
                and "images" in PurePosixPath(name).parts
            ]

            for index, image_name in enumerate(image_files):

                image_path = PurePosixPath(image_name)

                source_split = next(
                    (
                        part.lower()
                        for part in image_path.parts
                        if part.lower() in SPLIT_NAMES
                    ),
                    None
                )

                if source_split is None:
                    continue

                split = SPLIT_NAMES[source_split]

                parts = list(image_path.parts)
                image_folder_index = parts.index("images")

                label_parts = parts.copy()
                label_parts[image_folder_index] = "labels"
                label_parts[-1] = image_path.stem + ".txt"

                label_name = str(
                    PurePosixPath(*label_parts)
                )

                boxes = convert_label_file(
                    archive,
                    label_name,
                    class_names,
                    target_class,
                    stats,
                )

                new_name = (
                    f"{tag}_{index:05d}_{image_path.stem}"
                    + image_path.suffix.lower()
                )

                destination_image = (
                    OUTPUT_DIR / split / "images" / new_name
                )

                destination_label = (
                    OUTPUT_DIR / split / "labels"
                    / f"{Path(new_name).stem}.txt"
                )

                destination_image.write_bytes(
                    archive.read(image_name)
                )

                label_lines = [
                    str(box[0]) + " " +
                    " ".join(f"{value:.8f}" for value in box[1:])
                    for box in boxes
                ]

                destination_label.write_text(
                    "\n".join(label_lines),
                    encoding="utf-8"
                )

                image_counts[split] += 1
                class_counts[target_class] += len(boxes)

        print(f"Finished: {tag}")

    data_yaml = {
        "path": OUTPUT_DIR.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {
            0: "mobile_phone",
            1: "smartwatch",
        },
    }

    with (OUTPUT_DIR / "data.yaml").open(
        "w", encoding="utf-8"
    ) as file:
        yaml.safe_dump(
            data_yaml,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print("\n" + "=" * 55)
    print("DATASET PREPARATION FINISHED")
    print("=" * 55)

    print("\nIMAGE COUNTS:")
    for split in ("train", "valid", "test"):
        print(f"  {split}: {image_counts[split]}")

    print("\nOBJECT COUNTS:")
    print(f"  Mobile phone: {class_counts[0]}")
    print(f"  Smartwatch: {class_counts[1]}")

    print("\nANNOTATION PROCESSING:")
    print(f"  Original boxes: {stats['original_boxes']}")
    print(f"  Converted polygons: {stats['converted_polygons']}")
    print(f"  Duplicates removed: {stats['duplicates_removed']}")
    print(f"  Invalid rows: {stats['invalid_rows']}")
    print(f"  Missing label files: {stats['missing_labels']}")

    print("\nOUTPUT:")
    print(OUTPUT_DIR)
    print("\nYAML:")
    print(OUTPUT_DIR / "data.yaml")


if __name__ == "__main__":
    prepare_dataset()
