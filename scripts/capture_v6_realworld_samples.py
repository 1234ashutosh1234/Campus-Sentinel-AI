"""
Campus Sentinel AI - Real-world smartwatch / watch-negative collection tool.

Purpose
-------
Capture real-camera frames into a separate raw collection. This script does NOT:
- train a model,
- create YOLO labels,
- alter any existing dataset,
- alter any model checkpoint.

Run from the project root:
    python scripts/capture_v6_realworld_samples.py

Keyboard controls in the camera window:
    1  Select a physically verified smartwatch
    2  Select a physically verified ordinary (non-smart) watch
    3  Select a negative / confusing scene with no watch or phone
    SPACE  Capture one frame in the selected category
    C  Clear the selected category
    Q  Quit

Important:
- Do not classify a watch as non-smart merely because it looks traditional.
- Confirm device type from the actual device/model/settings or owner knowledge.
- If you cannot confirm its electronics, do not capture it under category 1 or 2.
- Keep mobile phones out of category 3. If a phone is visible, it needs a class-0
  annotation before the image can be used in V5 training.
- Captures are raw samples, not yet approved training data.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    import cv2
except ImportError as exc:
    raise SystemExit(
        "OpenCV is not installed in this environment. Activate .venv and install "
        "the project's existing opencv-python dependency."
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
COLLECTION_ROOT = ROOT / "data" / "realworld_watch_collection_v1"
RAW_ROOT = COLLECTION_ROOT / "raw"
MANIFEST = COLLECTION_ROOT / "capture_manifest.csv"

CAMERA_INDEX = 0
WINDOW_NAME = "Campus Sentinel - Real-world Watch Collection"

CATEGORIES = {
    "1": {
        "key": "smartwatch",
        "folder": "smartwatch",
        "label": "PHYSICALLY VERIFIED SMARTWATCH",
    },
    "2": {
        "key": "ordinary_watch_verified",
        "folder": "ordinary_watch_verified",
        "label": "PHYSICALLY VERIFIED ORDINARY WATCH",
    },
    "3": {
        "key": "negative_scene",
        "folder": "negative_scene",
        "label": "NEGATIVE / CONFUSING SCENE (NO WATCH OR PHONE)",
    },
}


def ask_nonempty(prompt: str) -> str:
    while True:
        value = input(prompt).strip()
        if value:
            return value


def open_camera(index: int):
    """Open Windows MSMF camera first, then fall back to default backend."""
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if cap.isOpened():
        return cap, "MSMF"

    cap.release()
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        return cap, "DEFAULT"

    cap.release()
    raise RuntimeError(
        f"Could not open camera index {index}. Close other camera apps and "
        "check scripts/test_camera.py first."
    )


def draw_text(
    frame,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.58,
    thickness: int = 2,
):
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def ensure_manifest() -> None:
    COLLECTION_ROOT.mkdir(parents=True, exist_ok=True)
    for item in CATEGORIES.values():
        (RAW_ROOT / item["folder"]).mkdir(parents=True, exist_ok=True)

    if not MANIFEST.exists():
        with MANIFEST.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "filename",
                    "category",
                    "captured_at",
                    "session_id",
                    "camera_index",
                    "camera_backend",
                    "verification_note",
                    "review_status",
                ],
            )
            writer.writeheader()


def append_manifest(row: dict) -> None:
    with MANIFEST.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        writer.writerow(row)


def main() -> int:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - REAL-WORLD WATCH DATA COLLECTION")
    print("=" * 68)
    print("Collection folder:", COLLECTION_ROOT)
    print()
    print("Before recording, enter how you will physically verify each device.")
    print("Do not use visual appearance alone to decide if a watch is smart.")
    smartwatch_note = ask_nonempty(
        "Smartwatch verification source (or type NOT_AVAILABLE): "
    )
    ordinary_note = ask_nonempty(
        "Ordinary-watch verification source (or type NOT_AVAILABLE): "
    )

    notes = {
        "smartwatch": smartwatch_note,
        "ordinary_watch_verified": ordinary_note,
        "negative_scene": "No watch or mobile phone intentionally present; inspect manually",
    }

    ensure_manifest()

    cap, backend = open_camera(CAMERA_INDEX)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    sequence = 0
    selected: Optional[str] = None
    counts = {item["key"]: 0 for item in CATEGORIES.values()}

    print(f"\nCamera ready: index {CAMERA_INDEX}, backend {backend}")
    print("Select a category in the camera window, then press SPACE to capture.")
    print("Press Q to quit.")
    print("Camera resolution:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
          "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Warning: camera frame could not be read.")
                key = cv2.waitKey(100) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                continue

            display = frame.copy()
            draw_text(display, "CAMPUS SENTINEL - REAL-WORLD DATA COLLECTION",
                      (15, 28), (0, 255, 255), 0.62, 2)

            if selected is None:
                selected_text = "SELECT CATEGORY: 1 Smartwatch | 2 Ordinary watch | 3 Negative scene"
                draw_text(display, selected_text, (15, 62), (255, 255, 255), 0.48, 1)
            else:
                item = CATEGORIES[selected]
                draw_text(display, f"SELECTED: {item['label']}", (15, 62),
                          (0, 255, 0), 0.54, 2)
                draw_text(display, f"Verification/note: {notes[item['key']][:95]}",
                          (15, 91), (255, 255, 255), 0.42, 1)

            draw_text(display, "SPACE = CAPTURE | C = CLEAR | Q = QUIT",
                      (15, display.shape[0] - 20), (255, 255, 255), 0.52, 2)

            y = 122
            for category_key, count in counts.items():
                draw_text(display, f"{category_key}: {count} captured",
                          (15, y), (220, 220, 220), 0.43, 1)
                y += 24

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("c"), ord("C")):
                selected = None
            elif key in (ord("1"), ord("2"), ord("3")):
                selected = chr(key)
                print("Selected:", CATEGORIES[selected]["label"])
            elif key == 32:
                if selected is None:
                    print("Select category 1, 2, or 3 before capturing.")
                    continue

                item = CATEGORIES[selected]
                category = item["key"]
                verification_note = notes[category]

                # Explicitly mark samples unverified where no physical verification
                # method/source has been supplied.
                if category in {"smartwatch", "ordinary_watch_verified"}:
                    verified = verification_note.strip().upper() != "NOT_AVAILABLE"
                    review_status = (
                        "pending_visual_and_label_review"
                        if verified
                        else "UNVERIFIED_DO_NOT_TRAIN"
                    )
                else:
                    review_status = "pending_visual_and_label_review"

                sequence += 1
                captured_at = datetime.now()
                filename = (
                    f"{category}_{session_id}_{sequence:04d}_"
                    f"{captured_at.strftime('%H%M%S')}.jpg"
                )
                output_path = RAW_ROOT / item["folder"] / filename

                saved = cv2.imwrite(
                    str(output_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                if not saved:
                    print("ERROR: could not save", output_path)
                    continue

                append_manifest({
                    "filename": str(output_path.relative_to(COLLECTION_ROOT)),
                    "category": category,
                    "captured_at": captured_at.isoformat(timespec="seconds"),
                    "session_id": session_id,
                    "camera_index": CAMERA_INDEX,
                    "camera_backend": backend,
                    "verification_note": verification_note,
                    "review_status": review_status,
                })
                counts[category] += 1
                print(f"Saved: {output_path}")
                if review_status == "UNVERIFIED_DO_NOT_TRAIN":
                    print("WARNING: this sample is marked unverified; do not use it for training.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\n" + "=" * 68)
    print("COLLECTION SESSION FINISHED")
    print("=" * 68)
    for category, count in counts.items():
        print(f"{category}: {count} images")
    print("Manifest:", MANIFEST)
    print("Raw images:", RAW_ROOT)
    print("\nNo existing dataset or model checkpoint was modified.")
    print("Captured images still require manual review and bounding-box annotation.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCollection cancelled by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
