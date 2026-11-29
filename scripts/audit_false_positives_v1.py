
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

IMAGE_DIR = (
    ROOT / "data" / "hard_examples"
    / "v1_unseen_eval" / "test" / "images"
)

OUTPUT = (
    ROOT / "runs" / "campus_sentinel"
    / "v1_negative_audit"
)

PREVIEW = OUTPUT / "previews"

THRESHOLDS = [0.15, 0.25, 0.35, 0.50]
BASE_CONFIDENCE = 0.05
IMAGE_SIZE = 512


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("VERSION 1 - FALSE POSITIVE AUDIT")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
        and (
            path.stem.startswith("negative_")
            or path.stem.startswith("extra_negative_")
        )
    )

    if not images:
        raise RuntimeError("No negative images found.")

    print("Negative images found:", len(images))
    print("\nLoading Version 1...")
    model = YOLO(str(MODEL_PATH))

    image_rows = []
    detection_rows = []

    totals = {
        name: {threshold: 0 for threshold in THRESHOLDS}
        for name in model.names.values()
    }

    images_with_detections = {
        name: {threshold: 0 for threshold in THRESHOLDS}
        for name in model.names.values()
    }

    for index, image_path in enumerate(images, start=1):
        print(
            f"\n[{index}/{len(images)}] "
            f"Checking {image_path.name}"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read image. Skipping.")
            continue

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=BASE_CONFIDENCE,
            iou=0.70,
            device="cpu",
            max_det=100,
            verbose=False,
        )[0]

        counts = {
            name: {threshold: 0 for threshold in THRESHOLDS}
            for name in model.names.values()
        }

        preview = image.copy()
        drawn = 0

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                class_name = model.names[class_id]

                for threshold in THRESHOLDS:
                    if confidence >= threshold:
                        counts[class_name][threshold] += 1
                        totals[class_name][threshold] += 1

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy().astype(int)
                )

                # Show predictions at the 0.25 threshold.
                if confidence >= 0.25:
                    color = (
                        (0, 255, 0)
                        if class_name == "mobile_phone"
                        else (255, 255, 0)
                    )

                    cv2.rectangle(
                        preview,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2,
                    )

                    cv2.putText(
                        preview,
                        f"{class_name} {confidence:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

                    drawn += 1

                detection_rows.append({
                    "image": image_path.name,
                    "class": class_name,
                    "confidence": round(confidence, 4),
                })

        for class_name in model.names.values():
            for threshold in THRESHOLDS:
                if counts[class_name][threshold] > 0:
                    images_with_detections[class_name][threshold] += 1

        if drawn == 0:
            cv2.putText(
                preview,
                "NO DETECTION AT 0.25",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imwrite(
            str(PREVIEW / image_path.name),
            preview,
        )

        row = {"image": image_path.name}

        for class_name in model.names.values():
            for threshold in THRESHOLDS:
                key = f"{class_name}_at_{threshold:.2f}"
                row[key] = counts[class_name][threshold]

        image_rows.append(row)

        print("Predictions at 0.25:", drawn)

    # Save image-by-image summary.
    summary_path = OUTPUT / "image_summary.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        fields = list(image_rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(image_rows)

    # Save individual predictions.
    detections_path = OUTPUT / "all_predictions.csv"

    with detections_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "class", "confidence"],
        )
        writer.writeheader()
        writer.writerows(detection_rows)

    print("\n" + "=" * 60)
    print("NEGATIVE IMAGE AUDIT SUMMARY")
    print("=" * 60)

    for class_name in model.names.values():
        print(f"\n{class_name}:")

        for threshold in THRESHOLDS:
            print(
                f"  Threshold {threshold:.2f}: "
                f"{totals[class_name][threshold]} boxes "
                f"across "
                f"{images_with_detections[class_name][threshold]} images"
            )

    print("\nTotal negative images:", len(images))
    print("Summary:", summary_path)
    print("All predictions:", detections_path)
    print("Annotated previews:", PREVIEW)

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
