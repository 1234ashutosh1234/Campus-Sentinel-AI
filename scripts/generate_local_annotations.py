
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "hard_examples" / "raw"
OUTPUT = ROOT / "data" / "hard_examples" / "prelabel_candidates"

PHONE_MODEL_PATH = ROOT / "yolo26n.pt"

WATCH_MODEL_PATH = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

IMAGE_SIZE = 640

# Conservative candidate filters.
PHONE_CONFIDENCE = 0.15
WATCH_CONFIDENCE = 0.75
WATCH_MAX_IMAGE_AREA = 0.18

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_class(names, target):
    for class_id, name in names.items():
        if str(name).lower().strip() == target:
            return int(class_id)

    raise ValueError(
        f"Class '{target}' not found in model classes: {names}"
    )


def get_yolo_box(detection):
    values = detection.xywhn[0].cpu().tolist()
    return [float(value) for value in values]


def process_image(
    image_path,
    category,
    phone_model,
    watch_model,
    phone_class_id,
    watch_class_id,
    output_index,
):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    candidates = []

    if category == "mobile_phone":

        results = phone_model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=PHONE_CONFIDENCE,
            classes=[phone_class_id],
            device="cpu",
            verbose=False,
        )

        for detection in results[0].boxes or []:
            box = get_yolo_box(detection)
            candidates.append((0, box, float(detection.conf[0])))

    elif category == "smartwatch":

        results = watch_model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=0.15,
            device="cpu",
            verbose=False,
        )

        for detection in results[0].boxes or []:

            class_id = int(detection.cls[0])

            if class_id != watch_class_id:
                continue

            confidence = float(detection.conf[0])

            if confidence < WATCH_CONFIDENCE:
                continue

            box = get_yolo_box(detection)

            cx, cy, box_w, box_h = box
            area_fraction = box_w * box_h

            # Avoid large regions such as faces or upper bodies.
            if area_fraction > WATCH_MAX_IMAGE_AREA:
                continue

            candidates.append((1, box, confidence))

    # Negative category deliberately receives no boxes.
    output_name = f"{category}_{output_index:04d}"

    image_output = OUTPUT / "images" / f"{output_name}.jpg"
    label_output = OUTPUT / "labels" / f"{output_name}.txt"
    preview_output = OUTPUT / "previews" / f"{output_name}.jpg"

    cv2.imwrite(str(image_output), image)

    # Write candidate YOLO annotations.
    with label_output.open("w", encoding="utf-8") as file:
        for class_id, box, confidence in candidates:
            line = (
                f"{class_id} "
                + " ".join(f"{value:.8f}" for value in box)
            )
            file.write(line + "\n")

    # Generate visible preview boxes.
    preview = image.copy()

    for class_id, box, confidence in candidates:
        cx, cy, box_w, box_h = box

        x1 = int((cx - box_w / 2) * width)
        y1 = int((cy - box_h / 2) * height)
        x2 = int((cx + box_w / 2) * width)
        y2 = int((cy + box_h / 2) * height)

        color = (0, 255, 0) if class_id == 0 else (255, 255, 0)
        label = "mobile_phone" if class_id == 0 else "smartwatch"

        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            preview,
            f"{label} {confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    if not candidates:
        cv2.putText(
            preview,
            "NO CANDIDATE - MANUAL REVIEW",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
        )

    cv2.imwrite(str(preview_output), preview)

    return candidates


def main():
    if not PHONE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pretrained phone model not found: {PHONE_MODEL_PATH}"
        )

    if not WATCH_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Custom model not found: {WATCH_MODEL_PATH}"
        )

    for category in ["mobile_phone", "smartwatch", "negative"]:
        if not (RAW / category).exists():
            raise FileNotFoundError(
                f"Missing category folder: {RAW / category}"
            )

    # Only remove the previous generated candidate folder.
    if OUTPUT.exists():
        import shutil
        shutil.rmtree(OUTPUT)

    for folder in ["images", "labels", "previews"]:
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

    print("Loading pretrained phone model...")
    phone_model = YOLO(str(PHONE_MODEL_PATH))

    print("Loading custom smartwatch model...")
    watch_model = YOLO(str(WATCH_MODEL_PATH))

    phone_class_id = find_class(
        phone_model.names, "cell phone"
    )

    watch_class_id = find_class(
        watch_model.names, "smartwatch"
    )

    rows = []
    counts = {
        "mobile_phone": 0,
        "smartwatch": 0,
        "negative": 0,
    }

    print("\nGenerating candidate annotations...")

    for category in counts:

        images = sorted(
            path for path in (RAW / category).iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        )

        for index, image_path in enumerate(images, start=1):

            try:
                candidates = process_image(
                    image_path,
                    category,
                    phone_model,
                    watch_model,
                    phone_class_id,
                    watch_class_id,
                    index,
                )

                counts[category] += 1

                rows.append({
                    "category": category,
                    "filename": image_path.name,
                    "candidate_boxes": len(candidates),
                    "review_status": "NOT_REVIEWED",
                })

                print(
                    f"{category}: {image_path.name} "
                    f"-> {len(candidates)} candidate boxes"
                )

            except Exception as error:
                print(
                    f"ERROR processing {image_path.name}: {error}"
                )

    with (OUTPUT / "review_manifest.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "filename",
                "candidate_boxes",
                "review_status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 50)
    print("LOCAL ANNOTATION GENERATION COMPLETED")
    print("=" * 50)

    print("Images processed:", sum(counts.values()))

    for category, count in counts.items():
        print(f"{category}: {count}")

    print("Output:", OUTPUT)
    print("\nAll generated boxes require human review.")


if __name__ == "__main__":
    main()
