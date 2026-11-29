from __future__ import annotations

import csv
import json
import threading
import time
from collections import deque
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Any

import av
import cv2
import pandas as pd
import streamlit as st
import torch
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "yolo26n.pt"
EVENT_ROOT = ROOT / "runs" / "campus_sentinel" / "teacher_demo_events"
SNAPSHOT_DIR = EVENT_ROOT / "snapshots"
EVENT_CSV = EVENT_ROOT / "events.csv"
METRICS_JSON = ROOT / "runs" / "campus_sentinel" / "person_detector_eval" / "person_detector_metrics.json"
ASSISTANCE_DIR = ROOT / "data" / "missing_person_assistance"
REPORTS_CSV = ASSISTANCE_DIR / "reports.csv"
REVIEWS_CSV = ASSISTANCE_DIR / "sighting_reviews.csv"

EVENT_FIELDS = ["timestamp", "event_type", "max_confidence", "snapshot", "review_status", "note"]
REPORT_FIELDS = ["created_at", "case_reference", "last_seen_at", "last_seen_location", "visual_description", "clothing_description", "authorised_report"]
REVIEW_FIELDS = ["reviewed_at", "reviewer_reference", "case_reference", "sighting_timestamp", "snapshot", "decision", "review_note"]

MODEL_LOCK = threading.Lock()
CSV_LOCK = threading.Lock()

st.set_page_config(page_title="Campus Sentinel AI | Teacher Dashboard", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading YOLO26n person detector...")
def load_person_model(model_path: str) -> YOLO:
    torch.set_num_threads(2)
    return YOLO(model_path)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_csv_safe(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns or [])
    try:
        return pd.read_csv(path).fillna("")
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return pd.DataFrame(columns=columns or [])


def append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    ensure_parent(path)
    with CSV_LOCK:
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)


def save_person_sighting(frame_bgr, confidence: float) -> Path:
    ensure_parent(EVENT_CSV)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = SNAPSHOT_DIR / f"person_sighting_review_{stamp}.jpg"
    ok = cv2.imwrite(str(image_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("OpenCV could not save the person-sighting snapshot.")
    append_csv(EVENT_CSV, EVENT_FIELDS, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event_type": "PERSON_SIGHTING_FOR_REVIEW",
        "max_confidence": f"{confidence:.4f}",
        "snapshot": str(image_path.relative_to(ROOT)),
        "review_status": "PENDING_HUMAN_REVIEW",
        "note": "Generic person detection only; not an identity match. Human review required.",
    })
    return image_path


def build_frame_callback(model: YOLO, stats: dict, stats_lock: threading.Lock,
                         imgsz: int, confidence: float, infer_interval: float,
                         save_sightings: bool):
    callback_state = {
        "last_inference": 0.0,
        "last_alert": 0.0,
        "recent_person_flags": deque(maxlen=3),
        "last_boxes": [],
        "frame_counter": 0,
        "fps_window_start": time.perf_counter(),
        "fps_frames": 0,
        "infer_window_start": time.perf_counter(),
        "infer_count": 0,
        "latencies": deque(maxlen=20),
    }

    def video_frame_callback(video_frame: av.VideoFrame) -> av.VideoFrame:
        frame_bgr = video_frame.to_ndarray(format="bgr24")
        now = time.perf_counter()
        state = callback_state
        state["frame_counter"] += 1
        state["fps_frames"] += 1

        if now - state["fps_window_start"] >= 1.0:
            measured_fps = state["fps_frames"] / max(now - state["fps_window_start"], 1e-6)
            with stats_lock:
                stats["camera_fps"] = measured_fps
            state["fps_frames"] = 0
            state["fps_window_start"] = now

        should_infer = (now - state["last_inference"] >= infer_interval)
        if should_infer:
            start = time.perf_counter()
            try:
                with MODEL_LOCK:
                    result = model.predict(
                        source=frame_bgr,
                        imgsz=imgsz,
                        conf=confidence,
                        classes=[0],
                        max_det=20,
                        device="cpu",
                        verbose=False,
                        augment=False,
                    )[0]
                boxes_now = []
                if result.boxes is not None and len(result.boxes) > 0:
                    xyxy = result.boxes.xyxy.cpu().tolist()
                    confs = result.boxes.conf.cpu().tolist()
                    for coords, conf in zip(xyxy, confs):
                        boxes_now.append((
                            [int(round(v)) for v in coords], float(conf)
                        ))
                state["last_boxes"] = boxes_now
                state["recent_person_flags"].append(bool(boxes_now))
                state["last_inference"] = now
                latency_ms = (time.perf_counter() - start) * 1000.0
                state["latencies"].append(latency_ms)
                state["infer_count"] += 1
                elapsed = time.perf_counter() - state["infer_window_start"]
                if elapsed >= 1.0:
                    infer_fps = state["infer_count"] / max(elapsed, 1e-6)
                    state["infer_count"] = 0
                    state["infer_window_start"] = time.perf_counter()
                else:
                    infer_fps = None

                with stats_lock:
                    stats["last_latency_ms"] = latency_ms
                    stats["avg_latency_ms"] = sum(state["latencies"]) / len(state["latencies"])
                    stats["last_person_count"] = len(boxes_now)
                    stats["last_person_confidence"] = max((b[1] for b in boxes_now), default=0.0)
                    stats["inference_updates_per_sec"] = infer_fps if infer_fps is not None else stats.get("inference_updates_per_sec", 0.0)
                    stats["last_inference_at"] = datetime.now().strftime("%H:%M:%S")

                # Two positive person-presence inference windows among the latest three
                # create a review record. This is not tracking the same individual.
                if (save_sightings and len(state["recent_person_flags"]) == 3
                        and sum(state["recent_person_flags"]) >= 2
                        and time.time() - state["last_alert"] >= 20.0):
                    confidence_value = max((b[1] for b in boxes_now), default=0.0)
                    if confidence_value > 0:
                        saved = save_person_sighting(frame_bgr, confidence_value)
                        state["last_alert"] = time.time()
                        with stats_lock:
                            stats["sightings_saved"] = int(stats.get("sightings_saved", 0)) + 1
                            stats["last_sighting_path"] = str(saved)
            except Exception as exc:
                with stats_lock:
                    stats["last_error"] = str(exc)
                state["last_inference"] = now

        annotated = frame_bgr.copy()
        for coords, conf in state["last_boxes"]:
            x1, y1, x2, y2 = coords
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 210, 120), 2)
            label = f"PERSON {conf:.2f} | review only"
            cv2.putText(annotated, label, (x1, max(18, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(annotated, label, (x1, max(18, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 150), 1, cv2.LINE_AA)

        cv2.putText(annotated, f"Campus Sentinel | inference {imgsz}px | CPU",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, f"Campus Sentinel | inference {imgsz}px | CPU",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    return video_frame_callback


def render_live_stats(stats: dict, stats_lock: threading.Lock, playing: bool) -> None:
    with stats_lock:
        snapshot = dict(stats)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Camera stream FPS", f"{snapshot.get('camera_fps', 0.0):.1f}")
    c2.metric("Inference updates / sec", f"{snapshot.get('inference_updates_per_sec', 0.0):.1f}")
    c3.metric("Average inference latency", f"{snapshot.get('avg_latency_ms', 0.0):.0f} ms")
    c4.metric("Persons in latest inference", int(snapshot.get("last_person_count", 0)))
    if playing:
        st.caption(f"Last inference: {snapshot.get('last_inference_at', 'waiting')} | Latest person confidence: {snapshot.get('last_person_confidence', 0.0):.3f} | Sighting events saved: {snapshot.get('sightings_saved', 0)}")
    if snapshot.get("last_error"):
        st.error(f"Last camera/model error: {snapshot['last_error']}")


@st.fragment(run_every=1.0)
def refresh_camera_stats(stats: dict, stats_lock: threading.Lock, playing: bool) -> None:
    render_live_stats(stats, stats_lock, playing)


def show_metric_card(label: str, value: Any, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


st.title("🛡️ Campus Sentinel AI")
st.subheader("Teacher Progress Dashboard — Person Detection & Missing-Person Assistance")
st.warning("Human-review prototype only. Person detection does not identify a missing person, track identity, or verify whether someone is authorised to be on campus.")

if not MODEL_PATH.exists():
    st.error(f"YOLO26n model not found: {MODEL_PATH}. Place yolo26n.pt in the project root.")
    st.stop()

try:
    person_model = load_person_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load person detector: {exc}")
    st.stop()

# Existing event file from teacher_progress_demo.py is reused.
all_events = read_csv_safe(EVENT_CSV, EVENT_FIELDS)
if not all_events.empty and "event_type" in all_events.columns:
    counts = all_events["event_type"].value_counts().to_dict()
else:
    counts = {}
person_count = int(counts.get("PERSON_SIGHTING_FOR_REVIEW", 0))
phone_count = int(counts.get("MOBILE_PHONE_REVIEW_ALERT", 0))
watch_count = int(counts.get("SMARTWATCH_REVIEW_ALERT", 0))

summary_cols = st.columns(4)
summary_cols[0].metric("Person sightings saved", person_count)
summary_cols[1].metric("Phone review alerts", phone_count)
summary_cols[2].metric("Smartwatch review alerts", watch_count)
summary_cols[3].metric("All review events", int(len(all_events)))

camera_tab, assistance_tab, metrics_tab, event_tab = st.tabs([
    "📷 Live Person Camera", "🧭 Missing-Person Assistance", "📊 Accuracy & Speed", "🗂️ Event Log"
])

with camera_tab:
    st.markdown("#### Real-time person detector")
    st.write("This page runs one detector (YOLO26n person class) instead of running person, phone and smartwatch models together. The default 320-pixel inference size and frame interval are selected to reduce CPU load.")
    settings1, settings2, settings3 = st.columns(3)
    with settings1:
        selected_imgsz = st.select_slider("Inference image size", options=[320, 416, 512], value=320)
    with settings2:
        selected_conf = st.slider("Person confidence threshold", 0.25, 0.90, 0.45, 0.05)
    with settings3:
        selected_interval = st.slider("Minimum time between detections (seconds)", 0.10, 0.80, 0.20, 0.05)
    save_sightings = st.checkbox("Save confirmed person sightings for authorised human review", value=False)
    if save_sightings:
        st.info("Sighting snapshots and timestamps will be appended to the existing teacher demo event log. Keep this dashboard on a restricted local machine.")

    live_stats = {
        "camera_fps": 0.0,
        "inference_updates_per_sec": 0.0,
        "avg_latency_ms": 0.0,
        "last_latency_ms": 0.0,
        "last_person_count": 0,
        "last_person_confidence": 0.0,
        "last_inference_at": "waiting",
        "sightings_saved": 0,
        "last_sighting_path": "",
        "last_error": "",
    }
    live_stats_lock = threading.Lock()
    callback = build_frame_callback(
        person_model, live_stats, live_stats_lock,
        int(selected_imgsz), float(selected_conf), float(selected_interval), bool(save_sightings)
    )
    rtc = webrtc_streamer(
        key=f"campus-person-camera-{selected_imgsz}-{selected_conf:.2f}-{selected_interval:.2f}-{int(save_sightings)}",
        video_frame_callback=callback,
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 24}},
            "audio": False,
        },
        async_processing=True,
    )
    is_playing = bool(rtc.state.playing)
    refresh_camera_stats(live_stats, live_stats_lock, is_playing)
    if not is_playing:
        st.caption("Press START above and allow browser camera permission. For best performance, use the local address http://localhost:8502.")
    st.caption("Camera FPS is the incoming browser video rate. Inference updates/sec and latency describe the YOLO detector, not the entire application.")

with assistance_tab:
    st.markdown("#### Authorised missing-person report register")
    st.write("Use an approved case reference and concise visual details for a staff-led review. Do not enter face templates, biometric identifiers, private contact information, or unnecessary personal data.")
    with st.form("missing_person_report_form", clear_on_submit=True):
        case_ref = st.text_input("Case reference (required)", placeholder="Example: CAMPUS-CASE-001")
        last_seen_location = st.text_input("Last-seen campus area", placeholder="Example: Main library entrance")
        last_seen_date = st.date_input("Last-seen date")
        last_seen_time = st.time_input("Approximate last-seen time", value=dt_time(12, 0))
        visual_description = st.text_area("Non-identifying visual description", placeholder="Brief details relevant to a visual human review; avoid names or sensitive attributes.")
        clothing_description = st.text_area("Clothing / carried-item description", placeholder="Example: dark blue jacket, light trousers, red backpack")
        authorised = st.checkbox("I am authorised to record this case for campus safety review.", value=False)
        report_submit = st.form_submit_button("Save authorised case")
    if report_submit:
        if not case_ref.strip() or not visual_description.strip() or not authorised:
            st.error("Enter a case reference and visual description, and confirm that you are authorised.")
        else:
            existing_reports = read_csv_safe(REPORTS_CSV, REPORT_FIELDS)
            if not existing_reports.empty and case_ref.strip() in existing_reports["case_reference"].astype(str).values:
                st.error("That case reference already exists. Use the existing case record or a new approved reference.")
            else:
                last_seen_at = datetime.combine(last_seen_date, last_seen_time).isoformat(timespec="minutes")
                append_csv(REPORTS_CSV, REPORT_FIELDS, {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "case_reference": case_ref.strip(),
                    "last_seen_at": last_seen_at,
                    "last_seen_location": last_seen_location.strip(),
                    "visual_description": visual_description.strip(),
                    "clothing_description": clothing_description.strip(),
                    "authorised_report": "YES",
                })
                st.success("Case record saved. It is not automatically matched to any person sighting.")
                st.rerun()

    reports = read_csv_safe(REPORTS_CSV, REPORT_FIELDS)
    st.markdown("#### Saved cases")
    if reports.empty:
        st.info("No case records yet. Create an authorised case above to enable the manual review workflow.")
    else:
        st.dataframe(reports.tail(15), use_container_width=True, hide_index=True)

    st.markdown("#### Human review of person sightings")
    person_events = all_events[all_events.get("event_type", pd.Series(dtype=str)).astype(str).eq("PERSON_SIGHTING_FOR_REVIEW")].copy() if not all_events.empty else pd.DataFrame()
    if reports.empty or person_events.empty:
        st.info("A case and at least one saved person-sighting event are needed before a reviewer can record a manual review decision.")
    else:
        person_events = person_events.reset_index(drop=True)
        case_options = reports["case_reference"].astype(str).tolist()
        event_options = list(range(len(person_events)))
        with st.form("sighting_review_form"):
            chosen_case = st.selectbox("Case reference to review", case_options)
            chosen_event_index = st.selectbox(
                "Person sighting event",
                event_options,
                format_func=lambda ix: f"{person_events.loc[ix, 'timestamp']} | {Path(str(person_events.loc[ix, 'snapshot'])).name}",
            )
            decision = st.selectbox("Reviewer decision", [
                "NEEDS_FURTHER_REVIEW",
                "POSSIBLE_RELEVANT_SIGHTING",
                "NOT_RELEVANT_TO_CASE",
            ])
            reviewer_reference = st.text_input("Reviewer initials / staff reference")
            review_note = st.text_area("Human review notes", placeholder="Explain the reason for the decision. Do not state that the model identified the person.")
            review_submit = st.form_submit_button("Save human review decision")
        if review_submit:
            if not reviewer_reference.strip():
                st.error("Enter a reviewer initials or staff reference for the audit trail.")
            else:
                event = person_events.loc[int(chosen_event_index)]
                append_csv(REVIEWS_CSV, REVIEW_FIELDS, {
                    "reviewed_at": datetime.now().isoformat(timespec="seconds"),
                    "reviewer_reference": reviewer_reference.strip(),
                    "case_reference": chosen_case,
                    "sighting_timestamp": event.get("timestamp", ""),
                    "snapshot": event.get("snapshot", ""),
                    "decision": decision,
                    "review_note": review_note.strip(),
                })
                st.success("Human review decision saved to the audit log.")
                st.rerun()

    reviews = read_csv_safe(REVIEWS_CSV, REVIEW_FIELDS)
    st.markdown("#### Review audit log")
    if reviews.empty:
        st.caption("No human review decisions have been recorded yet.")
    else:
        st.dataframe(reviews.tail(20), use_container_width=True, hide_index=True)

with metrics_tab:
    st.markdown("#### Person detector test-set evaluation")
    st.write("A confidence score is not model accuracy. These metrics are populated only after running the evaluator against a labelled, held-out test split from your own camera environment.")
    if METRICS_JSON.exists():
        try:
            metric_data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
            m = metric_data.get("metrics", {})
            metric_cols = st.columns(4)
            for col, label, key in zip(metric_cols, ["Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95"], ["precision", "recall", "map50", "map50_95"]):
                val = m.get(key)
                col.metric(label, f"{float(val) * 100:.1f}%" if val is not None else "N/A")
            speed_data = metric_data.get("speed_ms_per_image", {})
            st.caption(f"Model: {metric_data.get('model_path', 'unknown')} | Split: {metric_data.get('split', 'unknown')} | Image size: {metric_data.get('imgsz', 'unknown')} px")
            st.write("Validation timing (ms/image):", speed_data)
            st.write("Evaluation output:", metric_data.get("evaluation_directory", ""))
        except Exception as exc:
            st.error(f"Could not read evaluation metrics JSON: {exc}")
    else:
        st.warning("No person detector evaluation has been run yet. The dashboard deliberately does not invent an accuracy percentage.")

    st.markdown("#### Live camera performance")
    st.write("Start the camera in the Live Person Camera tab. Its measured stream FPS, inference update rate and latency are displayed there. Compare 320 px / 0.20 s with 416 px / 0.20 s after restarting the stream to assess the speed-quality trade-off.")
    st.markdown("#### Recommended evaluation dataset")
    st.code("""path: F:/Campus-Sentinel-AI/datasets/person_eval
train: images/train
val: images/val
test: images/test
names:
  0: person""", language="yaml")
    st.info("Keep test images separate from training and validation. Include different campus viewpoints, lighting, distances, partially occluded people, and empty scenes with empty YOLO label files. Split by recording session/location where possible to prevent near-identical frames leaking across splits.")

with event_tab:
    st.markdown("#### Existing teacher-demo event log")
    refreshed_events = read_csv_safe(EVENT_CSV, EVENT_FIELDS)
    if refreshed_events.empty:
        st.info("No event records found yet. Run the teacher demo or start the live person camera with sighting saving enabled.")
    else:
        st.dataframe(refreshed_events.tail(100), use_container_width=True, hide_index=True)
        pending = refreshed_events[refreshed_events.get("review_status", pd.Series(dtype=str)).astype(str).eq("PENDING_HUMAN_REVIEW")]
        st.caption(f"{len(pending)} events are currently marked pending human review.")
        if st.button("Refresh event log"):
            st.rerun()

st.divider()
st.caption("Prototype build | Local-first camera processing | Human review required | No facial recognition or automated identity matching")
