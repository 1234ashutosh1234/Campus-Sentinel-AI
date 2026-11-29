
from pathlib import Path
from collections import Counter

import cv2


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "exam_items_manual"

IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"
PREVIEW_DIR = DATA_DIR / "preview"

CLASSES = {
    0: "mobile phone",
    1: "smartwatch",
    2: "traditional wristwatch",
    3: "fitness tracker",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main():

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in EXTENSIONS
    ]

    if not images:
        print("No annotated images found.")
        return

    class_counts = Counter()

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read:", image_path.name)
            continue

        height, width = image.shape[:2]

        label_path = LABEL_DIR / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            print("Missing annotation:", image_path.name)
            continue

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                print("Invalid annotation:", label_path.name)
                continue

            try:
                class_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                print("Invalid numbers:", label_path.name)
                continue

            if class_id not in CLASSES:
                print("Unknown class:", class_id)
                continue

            if not all(
                0 <= value <= 1
                for value in (cx, cy, bw, bh)
            ):
                print("Invalid coordinates:", label_path.name)
                continue

            x1 = int((cx - bw / 2) * width)
            y1 = int((cy - bh / 2) * height)
            x2 = int((cx + bw / 2) * width)
            y2 = int((cy + bh / 2) * height)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            class_name = CLASSES[class_id]

            class_counts[class_name] += 1

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                image,
                class_name,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

        output_path = PREVIEW_DIR / image_path.name

        cv2.imwrite(str(output_path), image)

        print("Verified:", image_path.name)

    print("\nOBJECT COUNT SUMMARY")

    for name in CLASSES.values():
        print(f"{name}: {class_counts[name]}")

    print("\nPreview folder:", PREVIEW_DIR)


if __name__ == "__main__":
    main()
