
from pathlib import Path
from datetime import datetime
from shutil import copy2
from collections import Counter
import csv
import cv2

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "hard_examples" / "verified_v2"

IMAGES = DATASET / "images"
LABELS = DATASET / "labels"

PREVIEW = DATASET / "audit_previews"
REPORT = DATASET / "annotation_audit_report.csv"

BACKUP = DATASET / (
    "labels_backup_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EXPECTED_CLASSES = {
    "mobile_phone": 0,
    "smartwatch": 1,
    "negative": None,
}

CLASS_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
}


def get_category(filename):
    for category in EXPECTED_CLASSES:
        if filename.startswith(category + "_"):
            return category

    return None


def read_boxes(label_path):
    boxes = []

    if not label_path.exists():
        return boxes, ["Missing label file"]

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            return boxes, [
                f"Invalid YOLO format on line {line_number}"
            ]

        try:
            class_id = int(parts[0])
            cx, cy, width, height = map(float, parts[1:])

        except ValueError:
            return boxes, [
                f"Invalid numeric value on line {line_number}"
            ]

        if class_id not in CLASS_NAMES:
            return boxes, [
                f"Unknown class ID on line {line_number}"
            ]

        if not all(
            0 <= value <= 1
            for value in (cx, cy, width, height)
        ):
            return boxes, [
                f"Coordinates outside range on line {line_number}"
            ]

        if width <= 0 or height <= 0:
            return boxes, [
                f"Zero-size box on line {line_number}"
            ]

        if (
            cx - width / 2 < -0.001
            or cy - height / 2 < -0.001
            or cx + width / 2 > 1.001
            or cy + height / 2 > 1.001
        ):
            return boxes, [
                f"Box outside image on line {line_number}"
            ]

        boxes.append([class_id, cx, cy, width, height])

    return boxes, []


def draw_preview(image_path, boxes, output_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return False

    height, width = image.shape[:2]

    for class_id, cx, cy, box_w, box_h in boxes:

        x1 = int((cx - box_w / 2) * width)
        y1 = int((cy - box_h / 2) * height)
        x2 = int((cx + box_w / 2) * width)
        y2 = int((cy + box_h / 2) * height)

        color = (
            (0, 255, 0)
            if class_id == 0
            else (255, 255, 0)
        )

        cv2.rectangle(
            image, (x1, y1), (x2, y2), color, 2
        )

        cv2.putText(
            image,
            CLASS_NAMES[class_id],
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    cv2.imwrite(str(output_path), image)
    return True


def main():
    if not IMAGES.exists() or not LABELS.exists():
        raise FileNotFoundError(
            "Verified images or labels folder not found."
        )

    image_files = sorted(
        path for path in IMAGES.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )

    PREVIEW.mkdir(parents=True, exist_ok=True)
    BACKUP.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    report_rows = []
    errors = []

    print("=" * 60)
    print("CAMPUS SENTINEL AI - ANNOTATION AUDIT")
    print("=" * 60)

    for image_path in image_files:

        category = get_category(image_path.name)

        if category is None:
            errors.append(
                f"Unknown filename category: {image_path.name}"
            )
            continue

        label_path = LABELS / f"{image_path.stem}.txt"

        if not label_path.exists():
            errors.append(
                f"Missing labels: {image_path.name}"
            )
            continue

        backup_path = BACKUP / label_path.name

        # Preserve original annotations before modifying them.
        copy2(label_path, backup_path)

        boxes, problems = read_boxes(label_path)

        if problems:
            for problem in problems:
                errors.append(
                    f"{image_path.name}: {problem}"
                )
            continue

        flags = []
        expected_class = EXPECTED_CLASSES[category]

        if category == "negative":

            if boxes:
                flags.append("Negative boxes removed")
                boxes = []

        else:
            corrected = 0

            for box in boxes:
                if box[0] != expected_class:
                    box[0] = expected_class
                    corrected += 1

            if corrected:
                flags.append(
                    f"{corrected} class IDs corrected"
                )

            if len(boxes) == 0:
                flags.append("No target box - needs annotation")

            if len(boxes) > 1:
                flags.append(
                    "Multiple boxes - visual review required"
                )

        # Save the audited YOLO labels.
        lines = [
            f"{class_id} "
            f"{cx:.8f} {cy:.8f} "
            f"{box_w:.8f} {box_h:.8f}"
            for class_id, cx, cy, box_w, box_h in boxes
        ]

        label_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        for class_id, *_ in boxes:
            counts[class_id] += 1

        preview_path = PREVIEW / (
            image_path.stem + ".jpg"
        )

        if not draw_preview(
            image_path,
            boxes,
            preview_path
        ):
            errors.append(
                f"Could not read image: {image_path.name}"
            )

        report_rows.append({
            "filename": image_path.name,
            "category": category,
            "boxes": len(boxes),
            "issues": "; ".join(flags) if flags else "None",
        })

        print(
            f"{image_path.name}: "
            f"{len(boxes)} boxes | "
            f"{'; '.join(flags) if flags else 'OK'}"
        )

    with REPORT.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "category",
                "boxes",
                "issues",
            ]
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)

    print("Images processed:", len(report_rows))
    print("Phone boxes:", counts[0])
    print("Smartwatch boxes:", counts[1])
    print("Errors:", len(errors))

    print("\nBackup:", BACKUP)
    print("Previews:", PREVIEW)
    print("Report:", REPORT)

    if errors:
        print("\nPLEASE FIX THESE ERRORS:")

        for error in errors:
            print("-", error)

    else:
        print("\nSTRUCTURAL AUDIT COMPLETED.")

    print(
        "\nRemember: bounding boxes still require visual review."
    )


if __name__ == "__main__":
    main()
