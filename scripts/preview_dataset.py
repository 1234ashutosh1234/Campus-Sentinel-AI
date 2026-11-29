
from pathlib import Path

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = (
    ROOT / "data" / "exam_items_detection" / "data.yaml"
)

OUTPUT_DIR = (
    ROOT / "data" / "exam_items_detection" / "preview"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def main():
    with open(DATA_YAML, "r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    dataset_root = Path(config["path"])

    names = config["names"]

    if isinstance(names, list):
        class_names = names
    else:
        class_names = {
            int(key): value
            for key, value in names.items()
        }

    image_dir = dataset_root / "train" / "images"
    label_dir = dataset_root / "train" / "labels"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        print("No training images found.")
        return

    for image_path in images:
        frame = cv2.imread(str(image_path))

        if frame is None:
            print("Could not open:", image_path.name)
            continue

        height, width = frame.shape[:2]

        label_path = label_dir / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            print("Missing label:", label_path.name)
            continue

        lines = label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        for line in lines:
            parts = line.split()

            if len(parts) != 5:
                print("Invalid label:", label_path.name)
                continue

            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            x1 = int((cx - bw / 2) * width)
            y1 = int((cy - bh / 2) * height)
            x2 = int((cx + bw / 2) * width)
            y2 = int((cy + bh / 2) * height)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            class_name = class_names[class_id]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                class_name,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        output_path = OUTPUT_DIR / image_path.name

        cv2.imwrite(str(output_path), frame)

        print("Preview saved:", output_path.name)

    print("\nPreview generation completed.")
    print("Open this folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
