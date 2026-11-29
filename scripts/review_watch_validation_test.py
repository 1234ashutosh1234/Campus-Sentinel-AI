
from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "custom_exam_detector"
REPORT_DIR = ROOT / "data" / "hard_examples"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DECISIONS = {
    ord("1"): "confirmed_smartwatch",
    ord("2"): "traditional_looking_watch",
    ord("3"): "ambiguous",
    ord("4"): "incorrect_or_unusable",
}

WINDOW = "Campus Sentinel AI - Evaluation Label Review"


def load_report(report_path):
    reviewed = {}

    if report_path.exists():
        with report_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                reviewed[row["filename"]] = row["decision"]

    return reviewed


def save_report(report_path, reviewed):
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with report_path.open(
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


def draw_review(image_path, label_path, position, total):
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Cannot open image: {image_path}"
        )

    original_h, original_w = image.shape[:2]

    scale = min(
        1150 / original_w,
        700 / original_h,
        1.0
    )

    display = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale
    )

    boxes = []

    if label_path.exists():
        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])

                if class_id == 1:
                    boxes.append((cx, cy, bw, bh))

            except ValueError:
                continue

    for cx, cy, bw, bh in boxes:
        x1 = int((cx - bw / 2) * original_w * scale)
        y1 = int((cy - bh / 2) * original_h * scale)
        x2 = int((cx + bw / 2) * original_w * scale)
        y2 = int((cy + bh / 2) * original_h * scale)

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    instructions = [
        f"IMAGE {position}/{total}: {image_path.name}",
        f"Existing smartwatch boxes: {len(boxes)}",
        "1 = Confirmed smartwatch",
        "2 = Traditional-looking analog watch",
        "3 = Ambiguous / uncertain",
        "4 = Incorrect / unusable",
        "0 = Skip | Q = Save and quit",
    ]

    y = 23

    for line in instructions:
        cv2.putText(
            display,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 255),
            1
        )
        y += 23

    return display


def review_split(split):
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    report_path = (
        REPORT_DIR / f"watch_{split}_review.csv"
    )

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Missing {split} images or labels."
        )

    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
        and path.name.startswith("watch_")
    )

    reviewed = load_report(report_path)

    pending = [
        path for path in images
        if path.name not in reviewed
    ]

    print(f"\n===== {split.upper()} REVIEW =====")
    print("Images found:", len(images))
    print("Already reviewed:", len(reviewed))
    print("Remaining:", len(pending))

    if not pending:
        print("This split is already reviewed.")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    try:
        total = len(pending)

        for index, image_path in enumerate(pending, start=1):

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            display = draw_review(
                image_path,
                label_path,
                index,
                total
            )

            cv2.imshow(WINDOW, display)

            while True:
                key = cv2.waitKey(0) & 0xFF

                if key in DECISIONS:
                    decision = DECISIONS[key]

                    reviewed[image_path.name] = decision

                    save_report(
                        report_path,
                        reviewed
                    )

                    print(
                        f"{image_path.name}: {decision}"
                    )
                    break

                elif key == ord("0"):
                    print("Skipped:", image_path.name)
                    break

                elif key == ord("q") or key == 27:
                    save_report(report_path, reviewed)
                    print("Review paused. Progress saved.")
                    return

    finally:
        cv2.destroyAllWindows()

    save_report(report_path, reviewed)

    print(f"\n{split.upper()} REVIEW COMPLETE")
    print("Report:", report_path)


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("VALIDATION AND TEST WATCH REVIEW")
    print("=" * 60)

    review_split("valid")
    review_split("test")

    print("\nBOTH REVIEW SESSIONS FINISHED.")


if __name__ == "__main__":
    main()
