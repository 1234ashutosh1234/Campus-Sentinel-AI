"""
Campus Sentinel AI - Real-world watch collection tool V3.

Run from the project root:
    python scripts/capture_v6_realworld_samples_v3.py

Camera-window keyboard:
    1 = smartwatch category
    2 = physically verified ordinary-watch category
    3 = negative scene (no watch AND no phone)
    SPACE, S, or ENTER = save one frame
    C = clear category selection
    Q = quit

This captures RAW images only. It does not label, train, or modify any dataset
or model checkpoint. Captures remain pending manual review and annotation.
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
WINDOW_NAME = "Campus Sentinel - Real-world Watch Collection V3"

CATEGORIES = {
    "1": {
        "key": "smartwatch",
        "folder": "smartwatch",
        "label": "SMARTWATCH (device type must be physically verified)",
    },
    "2": {
        "key": "ordinary_watch_verified",
        "folder": "ordinary_watch_verified",
        "label": "ORDINARY NON-SMART WATCH (must be physically verified)",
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


def ask_source(prompt: str) -> tuple[str, bool]:
    while True:
        value = input(prompt).strip()
        if value.upper() in {"NOT_AVAILABLE", "UNKNOWN", "UNSURE"}:
            return "NOT_AVAILABLE", False
        if value.isdigit() or len(value) < 8:
            print(
                "Enter a descriptive source (at least 8 characters), "
                "or type NOT_AVAILABLE."
            )
            continue
        return value, True


def ensure_storage() -> None:
    COLLECTION_ROOT.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES.values():
        (RAW_ROOT / category["folder"]).mkdir(parents=True, exist_ok=True)

    if not MANIFEST.exists():
        with MANIFEST.open("w", newline="", encoding="utf-8-sig") as file:
            csv.DictWriter(file, fieldnames=FIELDNAMES).writeheader()


def append_manifest(row: dict) -> None:
    with MANIFEST.open("a", newline="", encoding="utf-8-sig") as file:
        csv.DictWriter(file, fieldnames=FIELDNAMES).writerow(row)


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
        f"Camera {index} could not be opened. Close other camera apps and "
        "check scripts/test_camera.py."
    )


def put_text(frame, text: str, x: int, y: int, color=(255, 255, 255),
             scale=0.50, thickness=1) -> None:
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        (0, 0, 0), thickness + 3, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        color, thickness, cv2.LINE_AA
    )


def normalise_key(raw_key: int) -> int:
    """
    waitKeyEx may return extended key codes. For printable keys use low byte;
    SPACE (32), ENTER (10/13), and ASCII S are handled below.
    """
    if raw_key < 0:
        return -1
    return raw_key & 0xFF


def main() -> int:
    print("=" * 68)
    print("CAMPUS SENTINEL AI - REAL-WORLD WATCH DATA COLLECTION V3")
    print("=" * 68)
    print("Collection:", COLLECTION_ROOT)
    print()
    print("For smartwatch, enter the real source used to identify the device,")
    print("such as its About/model screen or companion app.")
    print("For ordinary watches, verify it is actually non-smart.")
    print("A traditional appearance alone is NOT proof.")
    print("Type NOT_AVAILABLE when you cannot verify the device.")
    smartwatch_note, smartwatch_source_provided = ask_source(
        "\nSmartwatch verification source: "
    )
    ordinary_note, ordinary_source_provided = ask_source(
        "Ordinary-watch verification source: "
    )

    notes = {
        "smartwatch": smartwatch_note,
        "ordinary_watch_verified": ordinary_note,
        "negative_scene": "No watch or phone intentionally present; pending manual review",
    }
    source_provided = {
        "smartwatch": smartwatch_source_provided,
        "ordinary_watch_verified": ordinary_source_provided,
        "negative_scene": False,
    }

    ensure_storage()
    cap, backend = open_camera(CAMERA_INDEX)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    counts = {v["key"]: 0 for v in CATEGORIES.values()}
    selected: Optional[str] = None

    print(f"\nCamera ready: index={CAMERA_INDEX}, backend={backend}")
    print("\nIMPORTANT: click once INSIDE the camera preview window.")
    print("Then use keys in that preview window:")
    print("  1/2/3 = select category")
    print("  SPACE or S or ENTER = SAVE current frame")
    print("  C = clear category | Q = quit")
    print("Selecting a category does NOT save an image.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raw_key = cv2.waitKeyEx(50)
                if normalise_key(raw_key) in (ord("q"), ord("Q")):
                    break
                print("Warning: camera frame read failed.")
                continue

            display = frame.copy()
            put_text(display, "CAMPUS SENTINEL - REAL-WORLD COLLECTION V3",
                     12, 25, (0, 255, 255), 0.55, 2)

            if selected is None:
                put_text(display, "SELECT: 1 SMARTWATCH | 2 ORDINARY WATCH | 3 NEGATIVE",
                         12, 55, (255, 255, 255), 0.43, 1)
            else:
                item = CATEGORIES[selected]
                put_text(display, "SELECTED: " + item["label"],
                         12, 55, (0, 255, 0), 0.43, 1)
                category_key = item["key"]
                if category_key in {"smartwatch", "ordinary_watch_verified"}:
                    status_text = (
                        "SOURCE NOTE ENTERED - STILL NEEDS HUMAN REVIEW"
                        if source_provided[category_key]
                        else "UNVERIFIED - DO NOT TRAIN"
                    )
                    put_text(display, status_text, 12, 82, (255, 255, 255), 0.38, 1)

            y = 115
            for category, count in counts.items():
                put_text(display, f"{category}: {count} saved",
                         12, y, (230, 230, 230), 0.40, 1)
                y += 22

            put_text(display, "SAVE: SPACE / S / ENTER     CLEAR: C     QUIT: Q",
                     12, frame.shape[0] - 14, (255, 255, 255), 0.40, 1)

            cv2.imshow(WINDOW_NAME, display)
            raw_key = cv2.waitKeyEx(20)
            key = normalise_key(raw_key)

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("c"), ord("C")):
                selected = None
                print("Category cleared.")
                continue
            elif key in (ord("1"), ord("2"), ord("3")):
                selected = chr(key)
                print("Selected:", CATEGORIES[selected]["label"])
                continue
            elif key in (32, 10, 13, ord("s"), ord("S")):
                if selected is None:
                    print("SAVE ignored: select category 1, 2, or 3 first.")
                    continue

                item = CATEGORIES[selected]
                category = item["key"]

                if category in {"smartwatch", "ordinary_watch_verified"}:
                    review_status = (
                        "pending_visual_and_label_review_source_note_entered"
                        if source_provided[category]
                        else "UNVERIFIED_DO_NOT_TRAIN"
                    )
                else:
                    review_status = "pending_visual_and_label_review"

                now = datetime.now()
                filename = (
                    f"{category}_{session_id}_{now.strftime('%H%M%S_%f')}.jpg"
                )
                output_path = RAW_ROOT / item["folder"] / filename

                saved = cv2.imwrite(
                    str(output_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                if not saved:
                    print("ERROR: failed to save:", output_path)
                    continue

                append_manifest({
                    "filename": str(output_path.relative_to(COLLECTION_ROOT)),
                    "category": category,
                    "captured_at": now.isoformat(timespec="seconds"),
                    "session_id": session_id,
                    "camera_index": CAMERA_INDEX,
                    "camera_backend": backend,
                    "verification_note": notes[category],
                    "review_status": review_status,
                })
                counts[category] += 1
                print("SAVED:", output_path)
                print("Current session count:", category, counts[category])
                if review_status == "UNVERIFIED_DO_NOT_TRAIN":
                    print("WARNING: this image must not be used for training.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nCOLLECTION SESSION FINISHED")
    for category, count in counts.items():
        print(f"{category}: {count} saved")
    print("Manifest:", MANIFEST)
    print("No existing dataset or model checkpoint was modified.")
    print("All samples require manual image review and YOLO annotation.")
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
