"""
Campus Sentinel AI - Real-world watch collection tool (safer prompt version).

Run from project root:
    python scripts\capture_v6_realworld_samples_v2.py

Keyboard controls:
    1 = physically verified smartwatch
    2 = physically verified ordinary (non-smart) watch
    3 = negative/confusing scene with NO watch and NO phone
    SPACE = capture one frame in selected category
    C = clear category
    Q = quit

The script only saves raw frames and a manifest. It does not label, train,
or modify any existing dataset/model.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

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
        "label": "PHYSICALLY VERIFIED ORDINARY (NON-SMART) WATCH",
    },
    "3": {
        "key": "negative_scene",
        "folder": "negative_scene",
        "label": "NEGATIVE SCENE - NO WATCH AND NO PHONE",
    },
}

FIELDNAMES = [
    "filename",
    "category",
    "captured_at",
    "session_id",
    "camera_index",
    "camera_backend",
    "verification_note",
    "review_status",
]


def ask_verification_source(prompt: str) -> tuple[str, bool]:
    """
    Returns (note, verified_source_provided).
    NOT_AVAILABLE explicitly marks the class as unverified.
    Numeric-only responses and very short ambiguous entries are rejected.
    """
    while True:
        value = input(prompt).strip()
        if value.upper() in {"NOT_AVAILABLE", "UNKNOWN", "UNSURE"}:
            return "NOT_AVAILABLE", False

        # Avoid accepting keyboard category numbers as a verification source.
        if len(value) < 8 or value.isdigit():
            print(
                "Please enter a descriptive verification source (at least 8 "
                "characters), or type NOT_AVAILABLE."
            )
            continue

        return value, True


def ensure_storage() -> None:
    COLLECTION_ROOT.mkdir(parents=True, exist_ok=True)
    for item in CATEGORIES.values():
        (RAW_ROOT / item["folder"]).mkdir(parents=True, exist_ok=True)

    if not MANIFEST.exists():
        with MANIFEST.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()


def append_manifest(row: dict) -> None:
    with MANIFEST.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writerow(row)


def open_camera(index: int):
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if cap.isOpened():
        return cap, "MSMF"
    cap.release()

    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        return cap, "DEFAULT"
    cap.release()

    raise RuntimeError(
        f"Could not open camera {index}. Close other camera apps and test "
        "scripts/test_camera.py."
    )


def draw_text(frame, text: str, y: int, color=(255, 255, 255), scale=0.52):
    cv2.putText(
        frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        color, 1, cv2.LINE_AA
    )


def main() -> int:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - REAL-WORLD WATCH DATA COLLECTION V2")
    print("=" * 68)
    print("Collection:", COLLECTION_ROOT)
    print()
    print("PHYSICAL VERIFICATION RULE:")
    print("- Smartwatch: use the actual device's About/model screen or companion app.")
    print("- Ordinary watch: verify it is genuinely non-smart, not just traditional-looking.")
    print("- If you cannot verify the device type, type NOT_AVAILABLE.")
    print("- Never guess from appearance alone.")
    print()

    smartwatch_note, smartwatch_verified = ask_verification_source(
        "Smartwatch verification source (e.g. model/About screen or companion app; "
        "or NOT_AVAILABLE): "
    )
    ordinary_note, ordinary_verified = ask_verification_source(
        "Ordinary-watch verification source (e.g. verified model/specification; "
        "or NOT_AVAILABLE): "
    )

    notes = {
        "smartwatch": smartwatch_note,
        "ordinary_watch_verified": ordinary_note,
        "negative_scene": (
            "No watch or phone intentionally present; requires manual review"
        ),
    }
    source_verified = {
        "smartwatch": smartwatch_verified,
        "ordinary_watch_verified": ordinary_verified,
        "negative_scene": False,
    }

    ensure_storage()
    cap, backend = open_camera(CAMERA_INDEX)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    counts = {item["key"]: 0 for item in CATEGORIES.values()}
    selected: Optional[str] = None

    print(f"\nCamera ready: index={CAMERA_INDEX}, backend={backend}")
    print("Select category in camera window; press SPACE to save a frame.")
    print("Category selection alone does NOT capture an image.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                key = cv2.waitKey(100) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                print("Warning: could not read a camera frame.")
                continue

            display = frame.copy()
            draw_text(
                display,
                "CAMPUS SENTINEL - REAL-WORLD COLLECTION",
                28,
                (0, 255, 255),
                0.58,
            )

            if selected is None:
                draw_text(
                    display,
                    "SELECT: 1 Smartwatch | 2 Ordinary watch | 3 Negative scene",
                    58,
                )
            else:
                item = CATEGORIES[selected]
                draw_text(display, f"SELECTED: {item['label']}", 58, (0, 255, 0), 0.48)
                if item["key"] in {"smartwatch", "ordinary_watch_verified"}:
                    state = (
                        "verification source entered"
                        if source_verified[item["key"]]
                        else "UNVERIFIED - DO NOT TRAIN"
                    )
                    draw_text(display, f"Source status: {state}", 86, (255, 255, 255), 0.42)

            y = 120
            for category, count in counts.items():
                draw_text(display, f"{category}: {count} saved", y, (230, 230, 230), 0.43)
                y += 23

            draw_text(
                display,
                "SPACE = SAVE FRAME | C = CLEAR CATEGORY | Q = QUIT",
                frame.shape[0] - 16,
                (255, 255, 255),
                0.45,
            )

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                selected = None
                continue
            if key in (ord("1"), ord("2"), ord("3")):
                selected = chr(key)
                print("Selected:", CATEGORIES[selected]["label"])
                continue

            if key == 32:
                if selected is None:
                    print("Select 1, 2, or 3 before pressing SPACE.")
                    continue

                item = CATEGORIES[selected]
                category = item["key"]
                verification_note = notes[category]

                if category in {"smartwatch", "ordinary_watch_verified"}:
                    status = (
                        "pending_visual_and_label_review"
                        if source_verified[category]
                        else "UNVERIFIED_DO_NOT_TRAIN"
                    )
                else:
                    status = "pending_visual_and_label_review"

                now = datetime.now()
                # Avoid overwriting existing captures across sessions.
                filename = (
                    f"{category}_{session_id}_{now.strftime('%H%M%S_%f')}.jpg"
                )
                output_path = RAW_ROOT / item["folder"] / filename

                if not cv2.imwrite(
                    str(output_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                ):
                    print("ERROR: failed to save:", output_path)
                    continue

                append_manifest({
                    "filename": str(output_path.relative_to(COLLECTION_ROOT)),
                    "category": category,
                    "captured_at": now.isoformat(timespec="seconds"),
                    "session_id": session_id,
                    "camera_index": CAMERA_INDEX,
                    "camera_backend": backend,
                    "verification_note": verification_note,
                    "review_status": status,
                })
                counts[category] += 1
                print("Saved:", output_path)
                if status == "UNVERIFIED_DO_NOT_TRAIN":
                    print(
                        "WARNING: this sample is unverified and must not enter "
                        "a training dataset."
                    )

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nCOLLECTION SESSION FINISHED")
    for category, count in counts.items():
        print(f"{category}: {count}")
    print("Manifest:", MANIFEST)
    print("No existing dataset or model checkpoint was modified.")
    print("All images still require visual review and YOLO bounding-box annotation.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCollection cancelled.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
