"""Manually capture authorised camera frames for a YOLO person dataset.

Only saves a still image when the operator presses S. No video is recorded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import cv2
except ImportError as exc:  # pragma: no cover - depends on target machine
    raise SystemExit("OpenCV is missing. Install with: python -m pip install opencv-python") from exc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "person_eval"
MANIFEST_FIELDS = ["filename", "split", "session_id", "captured_at", "camera_index", "width", "height", "sha256", "scene_note"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confirm_authorised() -> None:
    print("\nPRIVACY / AUTHORISATION CHECK")
    print("Use only a camera and test scene you are authorised to record.")
    print("Use consenting test participants; avoid incidental people and private areas.")
    print("This tool saves still frames only when you press S; it does not record video.")
    answer = input("Type YES to confirm authorisation and consent: ").strip()
    if answer.casefold() != "yes":
        raise SystemExit("Capture cancelled. No images were saved.")
    print("Authorisation confirmation accepted. Camera capture will start.")


def open_camera(index: int, backend: str):
    if backend == "msmf":
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    elif backend == "dshow":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def read_existing_sessions(manifest: Path) -> dict[str, str]:
    sessions: dict[str, str] = {}
    if not manifest.exists():
        return sessions
    with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            sid, split = row.get("session_id", "").strip(), row.get("split", "").strip()
            if sid and split:
                previous = sessions.setdefault(sid, split)
                if previous != split:
                    raise ValueError(f"Manifest already has session {sid!r} in multiple splits: {previous}, {split}")
    return sessions


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture still images for a labelled YOLO person dataset.")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--session-id", required=True, help="Unique recording session ID, e.g. gate_day1_train.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--backend", choices=["msmf", "dshow", "default"], default="msmf")
    parser.add_argument("--min-save-gap", type=float, default=1.5, help="Minimum seconds between saved frames.")
    parser.add_argument("--scene-note", default="", help="Non-personal context such as indoor, corridor, backlit.")
    parser.add_argument("--authorised-test-scene", action="store_true", help="Skip interactive YES prompt after confirming authorisation.")
    args = parser.parse_args()

    if not args.session_id.strip() or any(ch in args.session_id for ch in "\\/:*?\"<>| "):
        parser.error("--session-id must be a short ID without spaces or path characters.")
    if args.width < 320 or args.height < 240 or args.min_save_gap < 0:
        parser.error("Use width >=320, height >=240 and a non-negative save gap.")

    dataset = args.dataset.resolve()
    images_dir = dataset / "images" / args.split
    labels_dir = dataset / "labels" / args.split
    manifest = dataset / "capture_manifest.csv"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    sessions = read_existing_sessions(manifest)
    existing_split = sessions.get(args.session_id)
    if existing_split and existing_split != args.split:
        raise SystemExit(f"Session {args.session_id!r} was already used in split {existing_split!r}. Use a new session ID.")

    if not args.authorised_test_scene:
        confirm_authorised()

    cap = open_camera(args.camera, args.backend)
    if cap is None:
        raise SystemExit(f"Could not open camera {args.camera} with backend {args.backend}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    manifest_exists = manifest.exists()
    saved = 0
    last_saved = 0.0
    window = "Campus Sentinel - Person Dataset Capture"
    print("\nControls: S = save current still frame | Q or ESC = quit | H = show help")
    print(f"Split: {args.split} | Session: {args.session_id} | Output: {images_dir}")
    print("IMPORTANT: capture different people, distances, camera angles, lighting and empty scenes.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera frame read failed; stopping capture.")
                break
            display = frame.copy()
            cv2.putText(display, f"S save | Q quit | {args.split.upper()} | {args.session_id}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 220, 40), 2, cv2.LINE_AA)
            cv2.putText(display, f"Saved this session: {saved}", (12, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (40, 220, 40), 2, cv2.LINE_AA)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("h"):
                print("S saves exactly one still frame. Q/Esc exits. Every person in the frame must be labelled.")
            elif key == ord("s"):
                now = time.monotonic()
                if now - last_saved < args.min_save_gap:
                    print(f"Skipped: wait {args.min_save_gap:.1f}s between saved frames to reduce near-duplicates.")
                    continue
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"{args.session_id}_{stamp}.jpg"
                image_path = images_dir / filename
                if not cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    print(f"Could not write {image_path}")
                    continue
                row = {
                    "filename": image_path.relative_to(dataset).as_posix(),
                    "split": args.split,
                    "session_id": args.session_id,
                    "captured_at": datetime.now().isoformat(timespec="seconds"),
                    "camera_index": args.camera,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                    "sha256": sha256_file(image_path),
                    "scene_note": args.scene_note,
                }
                with manifest.open("a", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
                    if not manifest_exists:
                        writer.writeheader()
                        manifest_exists = True
                    writer.writerow(row)
                saved += 1
                last_saved = now
                print(f"Saved: {image_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nCapture complete. Saved {saved} still frame(s) in split '{args.split}'.")
    print("Next: label each image with a person bounding box; create an empty .txt label for empty scenes.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCapture cancelled.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
