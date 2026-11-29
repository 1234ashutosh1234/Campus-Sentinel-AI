
from pathlib import Path
from collections import Counter
import csv
import cv2

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "custom_exam_detector"
AUDIT_DIR = (
    ROOT / "runs" / "campus_sentinel"
    / "multibox_watch_audit"
)

OUTPUT = (
    ROOT / "data" / "hard_examples"
    / "watch_box_review.csv"
)

MULTIBOX_CSV = AUDIT_DIR / "multibox_images.csv"

IMAGE_REPORTS = {
    "train": ROOT / "data" / "hard_examples"
        / "watch_source_review.csv",
    "valid": ROOT / "data" / "hard_examples"
        / "watch_valid_review.csv",
    "test": ROOT / "data" / "hard_examples"
        / "watch_test_review.csv",
}

SPLITS = ["train", "valid", "test"]
WINDOW = "Campus Sentinel - Individual Watch Review"

# Image-level decisions are suggestions only.
SUGGESTIONS = {
    "confirmed_smartwatch": "smartwatch",
    "traditional_looking_watch": "traditional_looking_watch",
    "ambiguous": "ambiguous",
    "incorrect_or_unusable": "remove",
}

KEY_DECISIONS = {
    ord("1"): "smartwatch",
    ord("2"): "traditional_looking_watch",
    ord("3"): "ambiguous",
    ord("4"): "remove",
}


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


def save_results(results):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "split",
        "filename",
        "line_index",
        "box_index",
        "suggested_decision",
        "decision",
        "cx",
        "cy",
        "width",
        "height",
    ]

    with OUTPUT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results.values())


def read_watch_boxes(label_path):
    if not label_path.exists():
        raise FileNotFoundError(label_path)

    boxes = []

    for line_index, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines()
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid label format: {label_path.name}"
            )

        class_id = int(parts[0])
        cx, cy, width, height = map(float, parts[1:])

        if not all(
            0 <= value <= 1
            for value in (cx, cy, width, height)
        ):
            raise ValueError(
                f"Invalid coordinates: {label_path.name}"
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Zero-size box: {label_path.name}"
            )

        if class_id == 1:
            boxes.append({
                "line_index": line_index,
                "cx": cx,
                "cy": cy,
                "width": width,
                "height": height,
            })

    return boxes


def fit_image(image, max_width, max_height):
    h, w = image.shape[:2]

    scale = min(
        max_width / w,
        max_height / h,
        1.0
    )

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )


def make_display(task, position, total):
    split = task["split"]
    filename = task["filename"]

    image_path = (
        DATASET / split / "images" / filename
    )

    label_path = (
        DATASET / split / "labels"
        / f"{Path(filename).stem}.txt"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")

    h, w = image.shape[:2]

    boxes = read_watch_boxes(label_path)

    target = next(
        (
            box for box in boxes
            if box["line_index"] == task["line_index"]
        ),
        None
    )

    if target is None:
        raise RuntimeError(
            f"Target bounding box missing: {filename}"
        )

    scale = min(690 / w, 590 / h, 1.0)

    resized = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    x_offset, y_offset = 20, 100

    # Highlight every watch box, especially the current one.
    for index, box in enumerate(boxes, start=1):

        x1 = int(
            (box["cx"] - box["width"] / 2) * w * scale
        ) + x_offset

        y1 = int(
            (box["cy"] - box["height"] / 2) * h * scale
        ) + y_offset

        x2 = int(
            (box["cx"] + box["width"] / 2) * w * scale
        ) + x_offset

        y2 = int(
            (box["cy"] + box["height"] / 2) * h * scale
        ) + y_offset

        is_current = (
            box["line_index"] == task["line_index"]
        )

        color = (0, 0, 255) if is_current else (0, 255, 0)
        thickness = 3 if is_current else 2

        cv2.rectangle(
            resized,
            (x1 - x_offset, y1 - y_offset),
            (x2 - x_offset, y2 - y_offset),
            color,
            thickness
        )

        cv2.putText(
            resized,
            str(index),
            (
                max(0, x1 - x_offset),
                max(15, y1 - y_offset - 5)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Extract an enlarged crop of the current object.
    bw = target["width"] * w
    bh = target["height"] * h
    cx = target["cx"] * w
    cy = target["cy"] * h

    margin_x = max(15, int(bw * 0.35))
    margin_y = max(15, int(bh * 0.35))

    left = max(0, int(cx - bw / 2) - margin_x)
    top = max(0, int(cy - bh / 2) - margin_y)
    right = min(w, int(cx + bw / 2) + margin_x)
    bottom = min(h, int(cy + bh / 2) + margin_y)

    crop = image[top:bottom, left:right]

    if crop.size == 0:
        raise RuntimeError("Cannot generate object crop.")

    crop = fit_image(crop, 420, 430)

    canvas = cv2.copyMakeBorder(
        resized,
        0, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

    # Fixed review screen.
    screen = cv2.imread(str(image_path))
    screen = cv2.resize(
        screen,
        (1200, 720)
    )

    screen[:] = (30, 30, 30)

    # Source photograph on left.
    source_display = fit_image(image, 700, 560)

    screen[100:100 + source_display.shape[0],
           20:20 + source_display.shape[1]] = source_display

    # Draw source-image annotations at correct scaled dimensions.
    sh, sw = source_display.shape[:2]

    for index, box in enumerate(boxes, start=1):
        x1 = int((box["cx"] - box["width"] / 2) * sw)
        y1 = int((box["cy"] - box["height"] / 2) * sh)
        x2 = int((box["cx"] + box["width"] / 2) * sw)
        y2 = int((box["cy"] + box["height"] / 2) * sh)

        current = (
            box["line_index"] == task["line_index"]
        )

        color = (0, 0, 255) if current else (0, 255, 0)

        cv2.rectangle(
            screen,
            (20 + x1, 100 + y1),
            (20 + x2, 100 + y2),
            color,
            3 if current else 2
        )

        cv2.putText(
            screen,
            str(index),
            (20 + x1, max(115, 100 + y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    crop_y = 125
    crop_x = 770

    screen[
        crop_y:crop_y + crop.shape[0],
        crop_x:crop_x + crop.shape[1]
    ] = crop

    suggestion = task["suggested_decision"]

    lines = [
        f"{split.upper()} | {position}/{total}",
        filename[:52],
        f"Watch box {task['box_index']} of {len(boxes)}",
        f"Image-level suggestion: {suggestion}",
        "1 = Smartwatch",
        "2 = Traditional-looking watch",
        "3 = Ambiguous - exclude from training",
        "4 = Wrong/invalid box - exclude image",
        "A = Accept suggestion",
        "S = Skip this box",
        "Q = Save and quit",
    ]

    y = 25

    for line in lines:
        cv2.putText(
            screen,
            line,
            (770, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (0, 255, 255),
            1
        )
        y += 22

    cv2.putText(
        screen,
        "FULL IMAGE - CURRENT BOX RED",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )

    cv2.putText(
        screen,
        "ENLARGED OBJECT CROP",
        (770, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )

    return screen


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("INDIVIDUAL WATCH BOX REVIEW")
    print("=" * 60)

    multibox_rows = load_csv(MULTIBOX_CSV)

    tasks = []

    reports = {
        split: {
            row["filename"]: row["decision"]
            for row in load_csv(report_path)
        }
        for split, report_path in IMAGE_REPORTS.items()
    }

    for row in multibox_rows:
        split = row["split"]
        filename = row["filename"]

        label_path = (
            DATASET / split / "labels"
            / f"{Path(filename).stem}.txt"
        )

        boxes = read_watch_boxes(label_path)

        if len(boxes) != int(row["watch_boxes"]):
            raise ValueError(
                f"Box count mismatch: {filename}"
            )

        image_decision = reports[split].get(filename)

        if image_decision not in SUGGESTIONS:
            raise ValueError(
                f"Missing image-level review: {filename}"
            )

        suggested = SUGGESTIONS[image_decision]

        for box_index, box in enumerate(boxes, start=1):
            tasks.append({
                "split": split,
                "filename": filename,
                "line_index": box["line_index"],
                "box_index": box_index,
                "suggested_decision": suggested,
                "cx": box["cx"],
                "cy": box["cy"],
                "width": box["width"],
                "height": box["height"],
            })

    saved = {}

    if OUTPUT.exists():
        for row in load_csv(OUTPUT):
            key = (
                row["split"],
                row["filename"],
                int(row["line_index"])
            )
            saved[key] = row

    # Skip previously reviewed boxes.
    pending = [
        task for task in tasks
        if (
            task["split"],
            task["filename"],
            task["line_index"]
        ) not in saved
    ]

    print("Images:", len(multibox_rows))
    print("Individual watch boxes:", len(tasks))
    print("Already reviewed:", len(saved))
    print("Remaining:", len(pending))

    skipped = set()

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL
    )

    try:
        position = 0

        while position < len(pending):
            task = pending[position]

            key_id = (
                task["split"],
                task["filename"],
                task["line_index"]
            )

            if key_id in skipped:
                position += 1
                continue

            display = make_display(
                task,
                position + 1,
                len(pending)
            )

            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(0) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord("s"):
                skipped.add(key_id)
                position += 1
                continue

            if key == ord("a"):
                decision = task["suggested_decision"]

            elif key in KEY_DECISIONS:
                decision = KEY_DECISIONS[key]

            else:
                continue

            record = {
                "split": task["split"],
                "filename": task["filename"],
                "line_index": task["line_index"],
                "box_index": task["box_index"],
                "suggested_decision": task["suggested_decision"],
                "decision": decision,
                "cx": task["cx"],
                "cy": task["cy"],
                "width": task["width"],
                "height": task["height"],
            }

            saved[key_id] = record

            save_results(saved)

            print(
                f"{task['split']} | {task['filename']} | "
                f"box {task['box_index']}: {decision}"
            )

            position += 1

    finally:
        cv2.destroyAllWindows()
        save_results(saved)

    counts = Counter(
        row["decision"] for row in saved.values()
    )

    print("\n" + "=" * 55)
    print("BOX REVIEW PROGRESS")
    print("=" * 55)

    print("Reviewed:", len(saved), "/", len(tasks))

    for decision, count in counts.items():
        print(f"{decision}: {count}")

    print("Remaining:", len(tasks) - len(saved))
    print("Report:", OUTPUT)


if __name__ == "__main__":
    main()
