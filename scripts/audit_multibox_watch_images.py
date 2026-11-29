
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw
import csv
import math

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "custom_exam_detector"
REPORT_DIR = ROOT / "data" / "hard_examples"

OUTPUT = (
    ROOT / "runs" / "campus_sentinel"
    / "multibox_watch_audit"
)

REPORTS = {
    "train": REPORT_DIR / "watch_source_review.csv",
    "valid": REPORT_DIR / "watch_valid_review.csv",
    "test": REPORT_DIR / "watch_test_review.csv",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CELL_W = 320
CELL_H = 260
COLUMNS = 4
ROWS = 4


def read_report(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return {
            row["filename"]: row["decision"]
            for row in csv.DictReader(file)
        }


def read_watch_boxes(label_path):
    if not label_path.exists():
        raise FileNotFoundError(label_path)

    boxes = []

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid YOLO row: {label_path.name}, "
                f"line {line_number}"
            )

        class_id = int(parts[0])
        cx, cy, width, height = map(float, parts[1:])

        if not all(
            0 <= v <= 1
            for v in (cx, cy, width, height)
        ):
            raise ValueError(
                f"Invalid coordinates: {label_path.name}"
            )

        if class_id == 1:
            boxes.append((cx, cy, width, height))

    return boxes


def make_preview(image_path, split, decision, boxes):
    image = Image.open(image_path).convert("RGB")

    original_w, original_h = image.size

    image.thumbnail((300, 190))

    cell = Image.new(
        "RGB",
        (CELL_W, CELL_H),
        "white"
    )

    draw = ImageDraw.Draw(cell)

    draw.text(
        (5, 5),
        f"{split.upper()} | {len(boxes)} WATCH BOXES",
        fill="black"
    )

    draw.text(
        (5, 22),
        decision[:42],
        fill="black"
    )

    offset_x = (CELL_W - image.width) // 2
    offset_y = 45

    cell.paste(image, (offset_x, offset_y))

    scale_x = image.width / original_w
    scale_y = image.height / original_h

    for number, (cx, cy, bw, bh) in enumerate(boxes, start=1):
        x1 = offset_x + int(
            (cx - bw / 2) * original_w * scale_x
        )
        y1 = offset_y + int(
            (cy - bh / 2) * original_h * scale_y
        )
        x2 = offset_x + int(
            (cx + bw / 2) * original_w * scale_x
        )
        y2 = offset_y + int(
            (cy + bh / 2) * original_h * scale_y
        )

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="lime",
            width=3
        )

        draw.text(
            (x1, max(offset_y, y1 - 15)),
            str(number),
            fill="red"
        )

    draw.text(
        (5, 242),
        image_path.name[:48],
        fill="black"
    )

    return cell


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("MULTIPLE WATCH BOX AUDIT")
    print("=" * 60)

    all_rows = []
    summary = Counter()

    for split, report_path in REPORTS.items():

        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"

        decisions = read_report(report_path)

        multi_items = []
        missing_decisions = []

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
            and p.name.startswith("watch_")
        )

        for image_path in images:
            decision = decisions.get(image_path.name)

            if decision is None:
                missing_decisions.append(image_path.name)
                continue

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            boxes = read_watch_boxes(label_path)

            if len(boxes) == 0:
                summary[f"{split}_zero_box"] += 1

            if len(boxes) > 1:
                multi_items.append(
                    (image_path, decision, boxes)
                )

                all_rows.append({
                    "split": split,
                    "filename": image_path.name,
                    "decision": decision,
                    "watch_boxes": len(boxes)
                })

        summary[f"{split}_images"] = len(images)
        summary[f"{split}_multibox"] = len(multi_items)
        summary[f"{split}_missing_decision"] = len(
            missing_decisions
        )

        print(f"\n{split.upper()}")
        print("Images:", len(images))
        print("Multiple watch boxes:", len(multi_items))
        print("Zero watch boxes:", summary[f"{split}_zero_box"])
        print("Missing decisions:", len(missing_decisions))

        if missing_decisions:
            print("Missing decision examples:", missing_decisions[:5])

        for page_number in range(
            math.ceil(len(multi_items) / (COLUMNS * ROWS))
        ):
            batch = multi_items[
                page_number * COLUMNS * ROWS:
                (page_number + 1) * COLUMNS * ROWS
            ]

            sheet = Image.new(
                "RGB",
                (COLUMNS * CELL_W, ROWS * CELL_H),
                "#dddddd"
            )

            for index, (image_path, decision, boxes) in enumerate(batch):
                preview = make_preview(
                    image_path,
                    split,
                    decision,
                    boxes
                )

                x = (index % COLUMNS) * CELL_W
                y = (index // COLUMNS) * CELL_H

                sheet.paste(preview, (x, y))

            sheet.save(
                OUTPUT / f"{split}_multibox_{page_number + 1:02d}.jpg",
                quality=92
            )

    report_path = OUTPUT / "multibox_images.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "filename",
                "decision",
                "watch_boxes"
            ]
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 60)
    print("MULTIBOX AUDIT COMPLETED")
    print("=" * 60)

    print("Total multi-box images:", len(all_rows))
    print("Report:", report_path)
    print("Preview folder:", OUTPUT)


if __name__ == "__main__":
    main()
