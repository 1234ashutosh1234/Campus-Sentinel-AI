
from pathlib import Path
import cv2
import time
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

# Low threshold to reveal weaker predictions.
RAW_CONFIDENCE = 0.05
IMAGE_SIZE = 512


def open_camera():
    for name, backend in [
        ("MSMF", cv2.CAP_MSMF),
        ("DSHOW", cv2.CAP_DSHOW),
    ]:
        print(f"Trying camera: {name}")
        camera = cv2.VideoCapture(0, backend)

        if not camera.isOpened():
            camera.release()
            continue

        for _ in range(5):
            try:
                ok, frame = camera.read()
                if ok and frame is not None and frame.size > 0:
                    print("Camera ready:", name)
                    return camera
            except cv2.error:
                pass

        camera.release()

    raise RuntimeError("Unable to open webcam.")


def main():
    print("=" * 55)
    print("CAMPUS SENTINEL AI - RAW PREDICTION DIAGNOSTIC")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = YOLO(str(MODEL_PATH))
    print("Model classes:", model.names)
    print("Raw confidence threshold:", RAW_CONFIDENCE)

    camera = open_camera()
    previous_time = time.perf_counter()

    try:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None or frame.size == 0:
                print("Camera frame unavailable.")
                break

            results = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=RAW_CONFIDENCE,
                iou=0.45,
                device="cpu",
                max_det=20,
                verbose=False,
            )

            display = frame.copy()
            boxes = results[0].boxes

            predictions = []

            if boxes is not None:
                for detection in boxes:
                    class_id = int(detection.cls[0].item())
                    confidence = float(detection.conf[0].item())

                    label = model.names[class_id]

                    x1, y1, x2, y2 = (
                        detection.xyxy[0]
                        .cpu().numpy().astype(int)
                    )

                    color = (
                        (0, 255, 0)
                        if class_id == 0
                        else (255, 255, 0)
                    )

                    cv2.rectangle(
                        display, (x1, y1), (x2, y2),
                        color, 2
                    )

                    cv2.putText(
                        display,
                        f"{label}: {confidence:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2
                    )

                    predictions.append(
                        (label, confidence)
                    )

            predictions.sort(
                key=lambda item: item[1],
                reverse=True
            )

            now = time.perf_counter()
            fps = 1 / max(now - previous_time, 0.001)
            previous_time = now

            cv2.putText(
                display,
                f"RAW TEST | FPS: {fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

            cv2.putText(
                display,
                "NO CLASS-SPECIFIC FILTERS",
                (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1
            )

            if predictions:
                summary = ", ".join(
                    f"{name} {confidence:.2f}"
                    for name, confidence in predictions[:3]
                )
            else:
                summary = "No prediction above 0.05"

            cv2.putText(
                display,
                summary[:90],
                (10, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1
            )

            cv2.imshow(
                "Campus Sentinel AI - Raw Diagnosis",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        print("Test interrupted.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera closed.")


if __name__ == "__main__":
    main()
