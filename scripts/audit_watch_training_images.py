
from pathlib import Path
from PIL import Image, ImageDraw
import random
import math

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    ROOT / "datasets" / "custom_exam_detector"
    / "train" / "images"
)

LABEL_DIR = (
    ROOT / "datasets" / "custom_exam_detector"
    / "train" / "labels"
)

OUTPUT = (
    ROOT / "runs" / "campus_sentinel"
    / "watch_dataset_audit"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
}


def draw_sample(image_path):
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    image = Image.open(image_path).convert("RGB")
    original_width, original_height = image.size

    image.thumbnail((300, 205))

    preview = Image.new("RGB", (320, 250), "white")
    x_offset = (320 - image.width) // 2
    y_offset = 30

    preview.paste(image, (x_offset, y_offset))

    draw = ImageDraw.Draw(preview)

    draw.text(
        (6, 6),
        image_path.name[:42],
        fill="black"
    )

    if not label_path.exists():
        draw.text(
            (6, 230),
            "MISSING LABEL",
            fill="red"
        )
        return preview

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    found = []

    scale_x = image.width / original_width
    scale_y = image.height / original_height

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            class_id = int(parts[0])
            cx, cy, width, height = map(float, parts[1:])

        except ValueError:
            continue

        if class_id not in CLASS_NAMES:
            continue

        x1 = int((cx - width / 2) * original_width * scale_x)
        y1 = int((cy - height / 2) * original_height * scale_y)
        x2 = int((cx + width / 2) * original_width * scale_x)
        y2 = int((cy + height / 2) * original_height * scale_y)

        x1 += x_offset
        x2 += x_offset
        y1 += y_offset
        y2 += y_offset

        color = "lime" if class_id == 1 else "red"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=2
        )

        found.append(CLASS_NAMES[class_id])

    label_text = ", ".join(found) if found else "No labels"

    draw.text(
        (6, 230),
        label_text,
        fill="black"
    )

    return preview


def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    if not LABEL_DIR.exists():
        raise FileNotFoundError(LABEL_DIR)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Our dataset preparation script prefixes
    # smartwatch source images with "watch_".
    files = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and p.name.startswith("watch_")
    )

    if not files:
        raise RuntimeError(
            "No watch-prefixed training images found."
        )

    # Select a reproducible sample of up to 80 images.
    rng = random.Random(42)

    sample = rng.sample(
        files,
        min(80, len(files))
    )

    columns = 4
    rows_per_page = 5
    per_page = columns * rows_per_page

    print("=" * 55)
    print("CAMPUS SENTINEL AI")
    print("SMARTWATCH SOURCE DATASET AUDIT")
    print("=" * 55)

    print("Available smartwatch training images:", len(files))
    print("Images selected for review:", len(sample))

    for page_number in range(
        math.ceil(len(sample) / per_page)
    ):
        page_files = sample[
            page_number * per_page:
            (page_number + 1) * per_page
        ]

        sheet = Image.new(
            "RGB",
            (columns * 320, rows_per_page * 250),
            "#dddddd"
        )

        for index, image_path in enumerate(page_files):
            preview = draw_sample(image_path)

            x = (index % columns) * 320
            y = (index // columns) * 250

            sheet.paste(preview, (x, y))

        page_path = (
            OUTPUT / f"watch_audit_page_{page_number + 1:02d}.jpg"
        )

        sheet.save(page_path, quality=92)

        print("Created:", page_path)

    print("\nAUDIT GALLERY CREATED")
    print("Open:", OUTPUT)


if __name__ == "__main__":
    main()
