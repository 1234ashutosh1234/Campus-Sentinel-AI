
from pathlib import Path
from datetime import datetime
from collections import Counter
import cv2
import time
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "runs" / "teacher_demo"

# Model 1: General object detector
GENERAL_MODEL = "yolo26n.pt"

# Model 2: Open-vocabulary detector
SPECIAL_MODEL = "yolov8s-worldv2.pt"

IMAGE_SIZE = 512
WORLD_IMAGE_SIZE = 416

# General COCO object confidence thresholds
GENERAL_THRESHOLDS = {
    "person": 0.45,
    "cell phone": 0.25,
    "laptop": 0.35,
    "backpack": 0.35,
    "handbag": 0.35,
    "suitcase": 0.35,
    "book": 0.35,
    "bottle": 0.35,
    "scissors": 0.45,
    "knife": 0.50,
}

# YOLO-World custom prompts.
WORLD_PROMPTS = [
    "a smartwatch worn on a person's wrist",
    "a ring worn on a person's finger",
]

WORLD_LABELS = {
    0: "smartwatch",
    1: "ring",
}

WORLD_THRESHOLDS = {
    "smartwatch": 0.20,
    "ring": 0.15,
}

COLORS = {
    "person": (255, 255, 0),
    "cell phone": (0, 255, 0),
    "laptop": (255, 150, 0),
    "backpack": (255, 0, 255),
    "handbag": (255, 100, 200),
    "suitcase": (0, 200, 255),
    "book": (200, 255, 0),
    "bottle": (0, 165, 255),
    "scissors": (255, 255, 255),
    "knife": (0, 0, 255),
    "smartwatch": (255, 255, 0),
    "ring": (255, 100, 100),
}


def open_camera():
    for name, backend in [
        ("MSMF", cv2.CAP_MSMF),
        ("DSHOW", cv2.CAP_DSHOW),
    ]:
        print(f"Trying camera using {name}...")

        camera = cv2.VideoCapture(0, backend)

        if not camera.isOpened():
            camera.release()
            continue

        for _ in range(5):
            try:
                success, frame = camera.read()

                if success and frame is not None and frame.size > 0:
                    print("Camera ready:", name)
                    return camera

            except cv2.error:
                pass

        camera.release()

    raise RuntimeError(
        "Webcam unavailable. Close other camera applications."
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("MULTI-OBJECT + SMARTWATCH + RING DETECTION")
    print("=" * 60)

    print("\nLoading YOLO26 general detector...")
    general_model = YOLO(GENERAL_MODEL)

    print("Loading YOLO-World custom detector...")
    world_model = YOLO(SPECIAL_MODEL)

    print("Setting smartwatch and ring prompts...")
    world_model.set_classes(WORLD_PROMPTS)

    general_ids = {
        int(class_id): name
        for class_id, name in general_model.names.items()
        if name in GENERAL_THRESHOLDS
    }

    print("\nGeneral detection classes:")
    for class_name in general_ids.values():
        print(" -", class_name)

    print("\nSpecial detection classes:")
    for label in WORLD_LABELS.values():
        print(" -", label)

    camera = open_camera()

    print("\nLIVE DEMONSTRATION STARTED")
    print("S = Save screenshot")
    print("Q / ESC = Exit")

    frame_number = 0
    previous_time = time.perf_counter()
    last_world_boxes = []

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None or frame.size == 0:
                print("Camera frame unavailable.")
                break

            frame_number += 1
            display = frame.copy()
            detections = Counter()

            # General YOLO26 predictions.
            general_results = general_model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=0.15,
                classes=list(general_ids.keys()),
                device="cpu",
                max_det=20,
                verbose=False,
            )

            for box in general_results[0].boxes or []:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                label = general_ids.get(class_id)

                if label is None:
                    continue

                if confidence < GENERAL_THRESHOLDS[label]:
                    continue

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy().astype(int)
                )

                color = COLORS[label]

                cv2.rectangle(
                    display, (x1, y1), (x2, y2), color, 2
                )

                cv2.putText(
                    display,
                    f"{label} {confidence:.2f}",
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

                detections[label] += 1

            # Run YOLO-World every third frame to reduce CPU load.
            # The last results are reused between inference frames.
            if frame_number % 3 == 1:
                last_world_boxes = []

                world_results = world_model.predict(
                    source=frame,
                    imgsz=WORLD_IMAGE_SIZE,
                    conf=0.08,
                    iou=0.45,
                    device="cpu",
                    max_det=15,
                    verbose=False,
                )

                for box in world_results[0].boxes or []:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    label = WORLD_LABELS.get(class_id)

                    if label is None:
                        continue

                    if confidence < WORLD_THRESHOLDS[label]:
                        continue

                    coords = (
                        box.xyxy[0].cpu().numpy().astype(int)
                    )

                    last_world_boxes.append(
                        (label, confidence, coords)
                    )

            for label, confidence, coords in last_world_boxes:
                x1, y1, x2, y2 = coords
                color = COLORS[label]

                cv2.rectangle(
                    display, (x1, y1), (x2, y2), color, 2
                )

                cv2.putText(
                    display,
                    f"{label} {confidence:.2f}",
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

                detections[label] += 1

            current_time = time.perf_counter()
            elapsed = current_time - previous_time
            previous_time = current_time
            fps = 1 / elapsed if elapsed > 0 else 0

            total = sum(detections.values())

            cv2.putText(
                display,
                "CAMPUS SENTINEL AI",
                (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                f"FPS: {fps:.1f} | Detections: {total}",
                (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            y = 82

            for label, count in sorted(detections.items()):
                cv2.putText(
                    display,
                    f"{label}: {count}",
                    (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    COLORS[label],
                    1,
                )
                y += 20

            cv2.imshow(
                "Campus Sentinel AI - Smart Object Detection",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                path = OUTPUT_DIR / f"teacher_demo_{timestamp}.jpg"
                cv2.imwrite(str(path), display)
                print("Saved screenshot:", path)

            elif key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        print("\nDemonstration interrupted.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nDemonstration finished.")
        print("Screenshots:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
