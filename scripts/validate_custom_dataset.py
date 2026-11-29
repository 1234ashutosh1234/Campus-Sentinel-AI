
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "datasets" / "custom_exam_detector"
PREVIEW = DATASET / "preview"

SPLITS = ["train", "valid", "test"]

CLASS_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def validate_box(parts, label_path):
    if len(parts) != 5:
        raise ValueError("Expected exactly 5 YOLO fields")

    class_id = int(parts[0])
    cx, cy, width, height = map(float, parts[1:])

    if class_id not in CLASS_NAMES:
        raise ValueError(f"Unknown class ID: {class_id}")

    values = [cx, cy, width, height]

    if not all(0 <= value <= 1 for value in values):
        raise ValueError("Coordinate outside the 0-1 range")

    if width <= 0 or height <= 0:
        raise ValueError("Bounding box has zero size")

    if (
        cx - width / 2 < -0.001
        or cy - height / 2 < -0.001
        or cx + width / 2 > 1.001
        or cy + height / 2 > 1.001
    ):
        raise ValueError("Bounding box extends outside image")

    return class_id, cx, cy, width, height


def save_preview(image, boxes, class_id):
    """Save up to three labelled examples per class."""

    count = preview_counts[class_id]

    if count >= 3:
        return

    image = image.copy()
    draw = ImageDraw.Draw(image)

    for box_class, cx, cy, width, height in boxes:
        x1 = int((cx - width / 2) * image.width)
        y1 = int((cy - height / 2) * image.height)
        x2 = int((cx + width / 2) * image.width)
        y2 = int((cy + height / 2) * image.height)

        color = "lime" if box_class == 0 else "cyan"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            CLASS_NAMES[box_class],
            fill=color
        )

    filename = f"{CLASS_NAMES[class_id]}_{count + 1}.jpg"

    image.save(PREVIEW / filename)
    preview_counts[class_id] += 1


def main():
    PREVIEW.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_boxes = Counter()
    split_images = Counter()
    errors = []
    empty_labels = 0

    global preview_counts
    preview_counts = Counter()

    if not DATASET.exists():
        print("ERROR: Dataset folder not found:", DATASET)
        return

    print("=" * 55)
    print("CAMPUS SENTINEL AI - DATASET VALIDATION")
    print("=" * 55)

    for split in SPLITS:

        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            errors.append(f"Missing folders for split: {split}")
            continue

        images = sorted(
            path for path in image_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\n{split.upper()} - {len(images)} images")

        for image_path in images:

            total_images += 1
            split_images[split] += 1

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                errors.append(f"Missing label: {label_path}")
                continue

            try:
                with Image.open(image_path) as source:
                    source.load()
                    image = source.convert("RGB")

                lines = label_path.read_text(
                    encoding="utf-8"
                ).splitlines()

                if not any(line.strip() for line in lines):
                    empty_labels += 1
                    continue

                valid_boxes = []

                for line_number, line in enumerate(lines, start=1):

                    if not line.strip():
                        continue

                    try:
                        box = validate_box(
                            line.split(),
                            label_path
                        )

                        valid_boxes.append(box)
                        total_boxes[box[0]] += 1

                    except (ValueError, IndexError) as error:
                        errors.append(
                            f"{label_path}, line {line_number}: {error}"
                        )

                # Save visual examples for both classes.
                present_classes = {
                    box[0] for box in valid_boxes
                }

                for class_id in present_classes:
                    if preview_counts[class_id] < 3:
                        save_preview(
                            image,
                            valid_boxes,
                            class_id
                        )

            except Exception as error:
                errors.append(
                    f"Could not read {image_path}: {error}"
                )

        print("  Mobile phone boxes:", total_boxes[0])
        print("  Smartwatch boxes:", total_boxes[1])

    print("\n" + "=" * 55)
    print("FINAL VALIDATION REPORT")
    print("=" * 55)

    print("Total images:", total_images)

    for split in SPLITS:
        print(f"{split} images:", split_images[split])

    print("\nOBJECT COUNTS:")
    print("Mobile phone:", total_boxes[0])
    print("Smartwatch:", total_boxes[1])

    print("\nEmpty label files:", empty_labels)
    print("Validation errors:", len(errors))

    print("\nPREVIEW IMAGES:")
    print("Mobile phone:", preview_counts[0])
    print("Smartwatch:", preview_counts[1])
    print("Location:", PREVIEW)

    if errors:
        print("\nVALIDATION FAILED")

        for error in errors[:20]:
            print("-", error)

        if len(errors) > 20:
            print("Additional errors:", len(errors) - 20)

    else:
        print("\nVALIDATION PASSED")
        print("Dataset is structurally ready for training.")


if __name__ == "__main__":
    main()
