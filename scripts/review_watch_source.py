
from pathlib import Path
from collections import Counter
import csv
import cv2

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    ROOT / "datasets" / "custom_exam_detector"
    / "train" / "images"
)

LABEL_DIR = (
    ROOT / "datasets" / "custom_exam_detector"
    / "train" / "labels"
)

REPORT = (
    ROOT / "data" / "hard_examples"
    / "watch_source_review.csv"
)

WINDOW = "Campus Sentinel AI - Watch Dataset Review"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DECISIONS = {
    ord("1"): "confirmed_smartwatch",
    ord("2"): "traditional_looking_watch",
    ord("3"): "ambiguous",
    ord("4"): "incorrect_or_unusable",
}


def load_reviewed():
    reviewed = {}

    if REPORT.exists():
        with REPORT.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                reviewed[row["filename"]] = row["decision"]

    return reviewed


def save_reviewed(reviewed):
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    with REPORT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["filename", "decision"]
        )

        writer.writeheader()

        for filename, decision in sorted(reviewed.items()):
            writer.writerow({
                "filename": filename,
                "decision": decision
            })


def load_boxes(image_path):
    label_path = LABEL_DIR / f"{image_path.stem}.txt"
    boxes = []

    if not label_path.exists():
        return boxes

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            class_id = int(parts[0])
            cx, cy, width, height = map(float, parts[1:])

            if class_id not in (0, 1):
                continue

            if not all(
                0 <= value <= 1
                for value in (cx, cy, width, height)
            ):
                continue

            boxes.append(
                (class_id, cx, cy, width, height)
            )

        except ValueError:
            continue

    return boxes


def render(image_path, position, total):
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Cannot read image: {image_path}"
        )

    original_height, original_width = image.shape[:2]

    scale = min(
        1150 / original_width,
        700 / original_height,
        1.0
    )

    display = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    boxes = load_boxes(image_path)

    for class_id, cx, cy, width, height in boxes:

        x1 = int((cx - width / 2) * original_width * scale)
        y1 = int((cy - height / 2) * original_height * scale)
        x2 = int((cx + width / 2) * original_width * scale)
        y2 = int((cy + height / 2) * original_height * scale)

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    instructions = [
        f"IMAGE {position}/{total}: {image_path.name}",
        f"Existing bounding boxes: {len(boxes)}",
        "1 = Confirmed smartwatch",
        "2 = Traditional-looking analog watch",
        "3 = Ambiguous / uncertain",
        "4 = Incorrect image / unusable",
        "0 = Skip | Q = Save and quit"
    ]

    y = 24

    for text in instructions:
        cv2.putText(
            display,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (0, 255, 255),
            1
        )
        y += 23

    return display


def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    if not LABEL_DIR.exists():
        raise FileNotFoundError(LABEL_DIR)

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
        and path.name.startswith("watch_")
    )

    if not images:
        raise RuntimeError(
            "No watch-prefixed training images found."
        )

    # Review ALL smartwatch training images.
    # Previously reviewed images are automatically skipped.
    selected = images

    reviewed = load_reviewed()

    pending = [
        path for path in selected
        if path.name not in reviewed
    ]

    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("SMARTWATCH DATASET CLASS REVIEW")
    print("=" * 60)

    print("Total smartwatch training images:", len(selected))
    print("Already reviewed:", len(reviewed))
    print("Remaining:", len(pending))

    if not pending:
        print("\nAll images have already been reviewed.")
        print("Report:", REPORT)
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    try:
        total = len(pending)

        for position, image_path in enumerate(pending, start=1):

            display = render(
                image_path,
                position,
                total
            )

            cv2.imshow(WINDOW, display)

            while True:
                key = cv2.waitKey(0) & 0xFF

                if key in DECISIONS:
                    decision = DECISIONS[key]

                    reviewed[image_path.name] = decision
                    save_reviewed(reviewed)

                    print(
                        f"{image_path.name}: {decision}"
                    )
                    break

                elif key == ord("0"):
                    print("Skipped:", image_path.name)
                    break

                elif key == ord("q") or key == 27:
                    save_reviewed(reviewed)

                    print("\nReview paused.")
                    print("Progress saved:", REPORT)
                    return

    finally:
        cv2.destroyAllWindows()

    save_reviewed(reviewed)

    print("\n" + "=" * 55)
    print("WATCH SOURCE REVIEW SESSION COMPLETED")
    print("=" * 55)

    counts = Counter(reviewed.values())

    for decision, count in counts.items():
        print(f"{decision}: {count}")

    print("\nReview report:", REPORT)


if __name__ == "__main__":
    main()
