"""
Campus Sentinel AI - Teacher Progress Demo

Live demo:
- YOLO26n COCO: person and mobile-phone detections.
- Campus Sentinel V5: smartwatch candidate detections.
- Temporal confirmation, audible candidate alerts, snapshots and CSV events.
- Optional missing-person assistance: person sightings saved for HUMAN REVIEW.

No face recognition, biometric matching, or automated identity inference.

Run from project root:
    python scripts/teacher_progress_demo.py

Camera window keys:
    M = toggle person-sighting logging
    S = save manual snapshot
    H = show/hide help
    Q / ESC = quit
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
V5_MODEL = ROOT / "runs" / "campus_sentinel" / "phone_watch_v5" / "weights" / "best.pt"
COCO_MODEL = ROOT / "yolo26n.pt"

EVENT_ROOT = ROOT / "runs" / "campus_sentinel" / "teacher_demo_events"
SNAPSHOT_DIR = EVENT_ROOT / "snapshots"
EVENT_CSV = EVENT_ROOT / "events.csv"

COCO_PERSON_ID = 0
COCO_CELL_PHONE_ID = 67
V5_SMARTWATCH_ID = 1

PERSON_CONF = 0.45
PHONE_CONF = 0.50
SMARTWATCH_CONF = 0.55  # Experimental candidate threshold; not production-approved.

GENERAL_EVERY_N_FRAMES = 2
WATCH_EVERY_N_FRAMES = 4
GENERAL_IMGSZ = 416
WATCH_IMGSZ = 416

OBJECT_WINDOW = 5
OBJECT_HITS_REQUIRED = 3
PERSON_WINDOW = 3
PERSON_HITS_REQUIRED = 2
OBJECT_COOLDOWN = 12.0
PERSON_COOLDOWN = 20.0
STALE_SECONDS = 1.0

EVENT_FIELDS = [
    "timestamp", "event_type", "max_confidence", "snapshot",
    "review_status", "note"
]


def ensure_storage():
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if not EVENT_CSV.exists():
        with EVENT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=EVENT_FIELDS).writeheader()


def save_snapshot(frame, prefix):
    token = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = SNAPSHOT_DIR / f"{prefix}_{token}.jpg"
    if not cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RuntimeError(f"Could not save snapshot: {path}")
    return path


def log_event(event_type, confidence, snapshot, note):
    with EVENT_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=EVENT_FIELDS).writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "event_type": event_type,
            "max_confidence": f"{confidence:.4f}",
            "snapshot": str(snapshot.relative_to(ROOT)),
            "review_status": "PENDING_HUMAN_REVIEW",
            "note": note,
        })


def alert_sound():
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except Exception:
        pass


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    backend = "MSMF"
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
        backend = "DEFAULT"
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open camera {index}. Close other camera applications and "
            "check scripts/test_camera.py."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap, backend


def normalise_names(names):
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def get_detections(result, allowed_ids, source):
    detections = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections
    coords = boxes.xyxy.cpu().tolist()
    confs = boxes.conf.cpu().tolist()
    classes = boxes.cls.cpu().tolist()
    names = normalise_names(result.names)

    for xyxy, conf, cls_value in zip(coords, confs, classes):
        cls_id = int(cls_value)
        if cls_id not in allowed_ids:
            continue
        detections.append({
            "xyxy": [int(round(x)) for x in xyxy],
            "confidence": float(conf),
            "class_id": cls_id,
            "name": names.get(cls_id, str(cls_id)),
            "source": source,
        })
    return detections


def run_general(model, frame):
    result = model.predict(
        source=frame, imgsz=GENERAL_IMGSZ, conf=0.001, iou=0.60,
        classes=[COCO_PERSON_ID, COCO_CELL_PHONE_ID],
        device="cpu", verbose=False
    )[0]
    detections = get_detections(
        result, {COCO_PERSON_ID, COCO_CELL_PHONE_ID}, "COCO"
    )
    return [
        d for d in detections
        if (d["class_id"] == COCO_PERSON_ID and d["confidence"] >= PERSON_CONF)
        or (d["class_id"] == COCO_CELL_PHONE_ID and d["confidence"] >= PHONE_CONF)
    ]


def run_watch(model, frame):
    result = model.predict(
        source=frame, imgsz=WATCH_IMGSZ, conf=0.001, iou=0.60,
        classes=[V5_SMARTWATCH_ID], device="cpu", verbose=False
    )[0]
    detections = get_detections(result, {V5_SMARTWATCH_ID}, "V5")
    return [d for d in detections if d["confidence"] >= SMARTWATCH_CONF]


def max_conf(detections, class_id=None):
    values = [
        d["confidence"] for d in detections
        if class_id is None or d["class_id"] == class_id
    ]
    return max(values, default=0.0)


def draw_boxes(frame, detections):
    out = frame.copy()
    for d in detections:
        if d["source"] == "V5":
            label, color = "SMARTWATCH", (0, 220, 0)
        elif d["class_id"] == COCO_PERSON_ID:
            label, color = "PERSON", (255, 180, 0)
        else:
            label, color = "MOBILE PHONE", (0, 80, 255)

        x1, y1, x2, y2 = d["xyxy"]
        text = f"{label} {d['confidence']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        y = max(20, y1 - 8)
        cv2.putText(out, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, color, 2, cv2.LINE_AA)
    return out


def hud(frame, lines):
    y = 22
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (255, 255, 255), 1, cv2.LINE_AA)
        y += 21


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--general-every", type=int, default=GENERAL_EVERY_N_FRAMES)
    parser.add_argument("--watch-every", type=int, default=WATCH_EVERY_N_FRAMES)
    parser.add_argument("--v5-model", type=Path, default=V5_MODEL)
    parser.add_argument("--coco-model", type=Path, default=COCO_MODEL)
    args = parser.parse_args()

    if args.general_every < 1 or args.watch_every < 1:
        raise ValueError("Frame intervals must be at least 1.")
    if not args.v5_model.is_file():
        raise FileNotFoundError(f"V5 checkpoint missing: {args.v5_model}")

    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass

    print("=" * 70)
    print("CAMPUS SENTINEL AI - TEACHER PROGRESS DEMO")
    print("=" * 70)
    print("Person + phone: YOLO26n COCO model")
    print("Smartwatch: Campus Sentinel V5 model")
    print("Missing-person mode: person sightings for HUMAN REVIEW only.")
    print("No face recognition or automated identity matching.")
    print("Smartwatch candidate confidence:", SMARTWATCH_CONF)
    print("Person/phone model:", args.coco_model)
    print("V5 model:", args.v5_model)

    ensure_storage()
    if args.coco_model.is_file():
        general_model = YOLO(str(args.coco_model))
    else:
        print("yolo26n.pt not found locally; Ultralytics will try to download it.")
        general_model = YOLO("yolo26n.pt")
    watch_model = YOLO(str(args.v5_model))

    cap, backend = open_camera(args.camera)
    print(f"Camera ready: index={args.camera}, backend={backend}")
    print("Press M in the camera window to enable person-sighting logging.")
    print("Press S to save a manual snapshot. Press Q to quit.")

    frame_no = 0
    general_dets, watch_dets = [], []
    general_time = watch_time = 0.0
    person_hits = deque(maxlen=PERSON_WINDOW)
    phone_hits = deque(maxlen=OBJECT_WINDOW)
    watch_hits = deque(maxlen=OBJECT_WINDOW)
    last_alert = {
        "person": 0.0, "phone": 0.0, "watch": 0.0
    }
    assistance = False
    show_help = True
    fps = 0.0
    fps_count = 0
    fps_timer = time.time()
    status = ""
    status_until = 0.0
    last_frame = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera frame read failed.")
                break
            frame_no += 1
            now = time.time()

            if frame_no % args.general_every == 0:
                general_dets = run_general(general_model, frame)
                general_time = now
                person_hits.append(any(d["class_id"] == COCO_PERSON_ID for d in general_dets))
                phone_hits.append(any(d["class_id"] == COCO_CELL_PHONE_ID for d in general_dets))

            if frame_no % args.watch_every == 0:
                watch_dets = run_watch(watch_model, frame)
                watch_time = now
                watch_hits.append(bool(watch_dets))

            if now - general_time > STALE_SECONDS:
                general_dets = []
            if now - watch_time > STALE_SECONDS:
                watch_dets = []

            all_dets = general_dets + watch_dets

            if (assistance and len(person_hits) == PERSON_WINDOW
                    and sum(person_hits) >= PERSON_HITS_REQUIRED
                    and now - last_alert["person"] >= PERSON_COOLDOWN):
                conf = max_conf(general_dets, COCO_PERSON_ID)
                snap = save_snapshot(frame, "person_sighting_review")
                log_event(
                    "PERSON_SIGHTING_FOR_REVIEW", conf, snap,
                    "Generic person detection only; NOT a missing-person identity match."
                )
                last_alert["person"] = now
                status = "PERSON SIGHTING SAVED - HUMAN REVIEW ONLY"
                status_until = now + 3.5
                print("[PERSON REVIEW] Saved:", snap)

            if (len(phone_hits) == OBJECT_WINDOW
                    and sum(phone_hits) >= OBJECT_HITS_REQUIRED
                    and now - last_alert["phone"] >= OBJECT_COOLDOWN):
                conf = max_conf(general_dets, COCO_CELL_PHONE_ID)
                snap = save_snapshot(frame, "mobile_phone_candidate")
                log_event(
                    "MOBILE_PHONE_REVIEW_ALERT", conf, snap,
                    "Candidate detection; verify manually against campus policy."
                )
                last_alert["phone"] = now
                status = "PHONE CANDIDATE - HUMAN REVIEW"
                status_until = now + 3.5
                alert_sound()
                print("[PHONE REVIEW ALERT] Saved:", snap)

            if (len(watch_hits) == OBJECT_WINDOW
                    and sum(watch_hits) >= OBJECT_HITS_REQUIRED
                    and now - last_alert["watch"] >= OBJECT_COOLDOWN):
                conf = max_conf(watch_dets)
                snap = save_snapshot(frame, "smartwatch_candidate")
                log_event(
                    "SMARTWATCH_REVIEW_ALERT", conf, snap,
                    "V5 candidate at experimental confidence 0.55; human review required."
                )
                last_alert["watch"] = now
                status = "SMARTWATCH CANDIDATE - HUMAN REVIEW"
                status_until = now + 3.5
                alert_sound()
                print("[SMARTWATCH REVIEW ALERT] Saved:", snap)

            fps_count += 1
            elapsed = now - fps_timer
            if elapsed >= 1.0:
                fps = fps_count / elapsed
                fps_count = 0
                fps_timer = now

            display = draw_boxes(frame, all_dets)
            mode = "ON" if assistance else "OFF"
            lines = [
                f"Campus Sentinel AI | FPS: {fps:.1f}",
                f"Missing-person assistance / sighting log: {mode}",
                f"Person {sum(person_hits)}/{len(person_hits)} | Phone {sum(phone_hits)}/{len(phone_hits)} | Watch {sum(watch_hits)}/{len(watch_hits)}",
            ]
            if show_help:
                lines += [
                    "M: person sighting mode | S: manual snapshot | H: help | Q: quit",
                    "Person = sighting only. No face recognition or identity matching."
                ]
            hud(display, lines)

            if now < status_until:
                cv2.rectangle(display, (5, display.shape[0] - 42),
                              (display.shape[1] - 5, display.shape[0] - 5),
                              (25, 25, 25), -1)
                cv2.putText(display, status, (12, display.shape[0] - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (0, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Campus Sentinel AI - Teacher Demo", display)
            last_frame = frame
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                assistance = not assistance
                person_hits.clear()
                status = "PERSON SIGHTING LOGGING " + ("ENABLED" if assistance else "DISABLED")
                status_until = time.time() + 3.0
                print(status)
            elif key in (ord("h"), ord("H")):
                show_help = not show_help
            elif key in (ord("s"), ord("S")):
                snap = save_snapshot(last_frame, "manual_demo_snapshot")
                log_event("MANUAL_DEMO_SNAPSHOT", 0.0, snap, "Manual demonstration snapshot.")
                status = "MANUAL SNAPSHOT SAVED"
                status_until = time.time() + 3.0
                print("[SNAPSHOT] Saved:", snap)

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nDEMO FINISHED")
    print("Event log:", EVENT_CSV)
    print("Snapshots:", SNAPSHOT_DIR)
    print("No training/dataset files were changed.")
    print("Every detection requires human review; person detection is not identity matching.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
