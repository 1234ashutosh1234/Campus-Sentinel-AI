
import sys
import time
from pathlib import Path
from collections import deque

import cv2
import winsound


# ============================================================
# 1. PROJECT IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.campus_sentinel.detection.object_detector import (
    load_settings,
    load_models,
    detect_frame,
)

from src.campus_sentinel.alerts.alert_manager import (
    create_alert,
    init_db,
)


# ============================================================
# 2. OPEN A WORKING CAMERA
# ============================================================

def open_working_camera(source, width, height):
    """
    Open a local Windows camera or an explicitly authorized
    network camera stream.
    """

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, str):
        backends = [
            ("FFMPEG", cv2.CAP_FFMPEG),
            ("AUTO", cv2.CAP_ANY),
        ]

        candidates = [
            (source, name, backend)
            for name, backend in backends
        ]

    else:
        indexes = list(dict.fromkeys(
            [int(source), 0, 1, 2, 3]
        ))

        candidates = []

        for index in indexes:
            candidates.extend([
                (index, "MSMF", cv2.CAP_MSMF),
                (index, "DSHOW", cv2.CAP_DSHOW),
                (index, "AUTO", cv2.CAP_ANY),
            ])

    for camera_source, backend_name, backend in candidates:

        camera = None

        try:
            print(
                f"Trying source {camera_source} "
                f"with backend {backend_name}..."
            )

            camera = cv2.VideoCapture(
                camera_source,
                backend,
            )

            if not camera.isOpened():
                camera.release()
                continue

            if isinstance(camera_source, int):
                camera.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    width,
                )
                camera.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    height,
                )

            working = False

            for _ in range(8):
                success, frame = camera.read()

                if success and frame is not None:
                    working = True
                    break

                time.sleep(0.25)

            if working:
                print(
                    f"Camera ready: {camera_source}, "
                    f"backend={backend_name}"
                )

                return (
                    camera,
                    str(camera_source),
                    backend_name,
                )

        except cv2.error as error:
            print(f"Camera error: {error}")

        if camera is not None:
            camera.release()

    return None


# ============================================================
# 3. MAIN HYBRID CAMERA MONITOR
# ============================================================

def main():

    camera = None

    try:

        # ----------------------------------------------------
        # LOAD CONFIGURATION
        # ----------------------------------------------------

        settings = load_settings()

        camera_settings = settings.get(
            "camera", {}
        )

        detection_settings = settings.get(
            "detection", {}
        )

        alert_settings = settings.get(
            "alerts", {}
        )

        camera_source = camera_settings.get(
            "source", 0
        )

        camera_label = camera_settings.get(
            "label", "Exam Entrance"
        )

        width = int(
            camera_settings.get("width", 640)
        )

        height = int(
            camera_settings.get("height", 480)
        )

        review_classes = {
            str(name).strip().lower()
            for name in alert_settings.get(
                "manual_check_classes", []
            )
        }

        if not review_classes:
            raise ValueError(
                "No manual-check classes found in settings.yaml."
            )

        frame_window = max(
            1,
            int(alert_settings.get("frame_window", 5)),
        )

        min_hits = int(
            alert_settings.get("min_hits", 3)
        )

        rearm_seconds = float(
            alert_settings.get("rearm_after_seconds", 5)
        )

        if min_hits < 1 or min_hits > frame_window:
            raise ValueError(
                "min_hits must be between 1 and frame_window."
            )

        if rearm_seconds < 0:
            raise ValueError(
                "rearm_after_seconds cannot be negative."
            )

        # ----------------------------------------------------
        # INITIALIZE ALERT DATABASE
        # ----------------------------------------------------

        init_db()

        # ----------------------------------------------------
        # OPEN CAMERA
        # ----------------------------------------------------

        camera_result = open_working_camera(
            camera_source,
            width,
            height,
        )

        if camera_result is None:
            print("\nERROR: Could not open a working camera.")
            print("Check Windows camera permissions and connections.")
            return

        camera, actual_source, backend_name = camera_result

        print("\nCamera connection successful.")
        print("Camera:", actual_source)
        print("Backend:", backend_name)

        # ----------------------------------------------------
        # LOAD BOTH MODELS
        # ----------------------------------------------------

        models = load_models()

        print("\nHYBRID AI SYSTEM READY")

        print(
            "YOLO26:",
            "ACTIVE" if models["common"] is not None else "UNAVAILABLE"
        )

        print(
            "YOLO-World:",
            "ACTIVE" if models["world"] is not None else "UNAVAILABLE"
        )

        print("\nConfigured review categories:")

        for name in sorted(review_classes):
            print(" -", name)

        print("\nTemporal confirmation:")
        print(f"{min_hits} detections in {frame_window} frames")

        print(
            f"Rearm interval: {rearm_seconds} seconds absent"
        )

        print("\nCampus Sentinel hybrid monitoring started.")
        print("Press Q in the camera window to stop.")
        print("All alerts require human review.")

        # ----------------------------------------------------
        # ALERT TRACKING
        # ----------------------------------------------------

        frame_history = deque(
            maxlen=frame_window
        )

        alerted_classes = set()

        last_seen_time = {}

        latest_detection_by_class = {}

        consecutive_read_errors = 0

        # ====================================================
        # 4. LIVE CAMERA LOOP
        # ====================================================

        while True:

            success, frame = camera.read()

            if not success or frame is None:

                consecutive_read_errors += 1

                if consecutive_read_errors >= 15:
                    print(
                        "ERROR: Camera stopped returning frames."
                    )
                    break

                time.sleep(0.1)
                continue

            consecutive_read_errors = 0

            # ------------------------------------------------
            # RUN BOTH AI MODELS
            # ------------------------------------------------

            display_frame, detections = detect_frame(
                frame=frame,
                settings=settings,
            )

            now = time.monotonic()

            current_classes = {
                item["Object"]
                for item in detections
            }

            # ------------------------------------------------
            # STORE THE LATEST DETECTION PER CLASS
            # ------------------------------------------------

            for item in detections:
                latest_detection_by_class[
                    item["Object"]
                ] = item

            # ------------------------------------------------
            # UPDATE TEMPORAL HISTORY
            # ------------------------------------------------

            frame_history.append(current_classes)

            for name in current_classes:
                last_seen_time[name] = now

            # ------------------------------------------------
            # REARM AFTER THE OBJECT CLASS DISAPPEARS
            # ------------------------------------------------

            for name in list(alerted_classes):

                last_seen = last_seen_time.get(
                    name, now
                )

                if (
                    name not in current_classes
                    and now - last_seen >= rearm_seconds
                ):
                    alerted_classes.remove(name)

                    print(
                        f"Alert rearmed for category: {name}"
                    )

            # ------------------------------------------------
            # REQUIRE MULTIPLE FRAME CONFIRMATIONS
            # ------------------------------------------------

            stable_classes = set()

            for name in review_classes:

                hit_count = sum(
                    name in frame_classes
                    for frame_classes in frame_history
                )

                if hit_count >= min_hits:
                    stable_classes.add(name)

            # ------------------------------------------------
            # IDENTIFY NEW ALERTS
            # ------------------------------------------------

            new_classes = sorted(
                stable_classes - alerted_classes
            )

            if new_classes:

                alerted_classes.update(new_classes)

                print(
                    "\nMANUAL CHECK REQUIRED:",
                    ", ".join(new_classes),
                )

                # --------------------------------------------
                # SOUND ALERT
                # --------------------------------------------

                try:
                    winsound.MessageBeep(
                        winsound.MB_ICONEXCLAMATION
                    )

                except Exception as error:
                    print("Sound warning:", error)

                # --------------------------------------------
                # SAVE ALERT TO SQLITE
                # --------------------------------------------

                alert_items = [
                    latest_detection_by_class[name]
                    for name in new_classes
                    if name in latest_detection_by_class
                ]

                if alert_items:

                    try:
                        alert_id = create_alert(
                            source_name=(
                                f"{camera_label}: "
                                + ", ".join(new_classes)
                            ),
                            detections=alert_items,
                        )

                        print(
                            f"Alert #{alert_id} saved for review."
                        )

                    except Exception as error:
                        print(
                            f"Alert database error: {error}"
                        )

            # ------------------------------------------------
            # CAMERA WINDOW STATUS
            # ------------------------------------------------

            if stable_classes:

                visible_names = ", ".join(
                    sorted(stable_classes)
                )

                banner = (
                    f"MANUAL CHECK REQUIRED: {visible_names}"
                )

                banner_color = (0, 0, 255)

            elif current_classes:

                visible_names = ", ".join(
                    sorted(current_classes)
                )

                banner = f"VERIFYING: {visible_names}"

                banner_color = (0, 165, 255)

            else:

                banner = (
                    "MONITORING - NO CONFIGURED "
                    "ITEMS DETECTED"
                )

                banner_color = (0, 180, 0)

            cv2.rectangle(
                display_frame,
                (0, 0),
                (display_frame.shape[1], 45),
                (35, 35, 35),
                -1,
            )

            cv2.putText(
                display_frame,
                banner,
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                banner_color,
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(
                "Campus Sentinel - Hybrid AI Monitor",
                display_frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):

                print("\nMonitoring stopped by user.")
                break

    except KeyboardInterrupt:

        print("\nMonitoring interrupted by user.")

    except Exception as error:

        print(f"\nSYSTEM ERROR: {error}")

    finally:

        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()

        print("Camera released. Monitor stopped.")


# ============================================================
# 5. START APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
