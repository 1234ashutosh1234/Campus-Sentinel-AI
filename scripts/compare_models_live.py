
from pathlib import Path
from datetime import datetime
import cv2
import time
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "V1": (
        ROOT / "runs" / "campus_sentinel"
        / "phone_watch_v1" / "weights" / "best.pt"
    ),
    "V2": (
        ROOT / "runs" / "campus_sentinel"
        / "phone_watch_v2" / "weights" / "best.pt"
    ),
}

OUTPUT = ROOT / "runs" / "campus_sentinel" / "live_comparison"

CONFIDENCE = 0.20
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

    raise RuntimeError("Cannot open webcam.")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("CAMPUS SENTINEL AI")
    print("LIVE VERSION 1 vs VERSION 2 COMPARISON")
    print("=" * 55)

    models = {}

    for version, path in MODELS.items():
        if not path.exists():
            raise FileNotFoundError(path)

        print(f"Loading {version}...")
        models[version] = YOLO(str(path))

        print("Classes:", models[version].names)

    active_version = "V1"
    camera = open_camera()

    previous_time = time.perf_counter()
    last_detections = []

    print("\nCONTROLS:")
    print("1 = Use Version 1")
    print("2 = Use Version 2")
    print("S = Save screenshot")
    print("Q = Exit")

    try:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None or frame.size == 0:
                print("Camera frame unavailable.")
                break

            model = models[active_version]

            results = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                iou=0.45,
                device="cpu",
                max_det=20,
                verbose=False,
            )

            display = results[0].plot()

            last_detections = []

            if results[0].boxes is not None:
                for box in results[0].boxes:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    class_name = model.names[class_id]

                    last_detections.append(
                        f"{class_name}: {confidence:.2f}"
                    )

            now = time.perf_counter()
            fps = 1 / max(now - previous_time, 0.001)
            previous_time = now

            cv2.putText(
                display,
                f"CAMPUS SENTINEL AI | MODEL {active_version}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                f"FPS: {fps:.1f} | Confidence: {CONFIDENCE}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            y = 82

            for detection in last_detections[:5]:
                cv2.putText(
                    display,
                    detection,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 255, 255),
                    1,
                )
                y += 22

            cv2.imshow(
                "Campus Sentinel AI - Model Comparison",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("1"):
                active_version = "V1"
                print("Switched to Version 1")

            elif key == ord("2"):
                active_version = "V2"
                print("Switched to Version 2")

            elif key == ord("s"):
                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                path = OUTPUT / (
                    f"{active_version}_{timestamp}.jpg"
                )

                cv2.imwrite(str(path), display)
                print("Screenshot saved:", path)

            elif key == ord("q") or key == 27:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Live comparison stopped.")


if __name__ == "__main__":
    main()
