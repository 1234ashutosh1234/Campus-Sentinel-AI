from __future__ import annotations

import csv
import threading
import time
from collections import deque
from datetime import date, datetime, time as dt_time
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
BASELINE_MODEL_PATH = ROOT / "yolo26n.pt"
TRAINED_MODELS_DIR = ROOT / "runs" / "campus_sentinel" / "person_training"
MONITOR_ROOT = ROOT / "runs" / "campus_sentinel" / "person_monitoring"
SNAPSHOT_DIR = MONITOR_ROOT / "snapshots"
EVENT_CSV = MONITOR_ROOT / "person_sightings.csv"
METRICS_JSON = ROOT / "runs" / "campus_sentinel" / "person_detector_eval" / "person_detector_metrics.json"
ASSISTANCE_DIR = ROOT / "data" / "missing_person_assistance"
REPORTS_CSV = ASSISTANCE_DIR / "reports.csv"
REVIEWS_CSV = ASSISTANCE_DIR / "sighting_reviews.csv"

EVENT_FIELDS = ["sighting_id", "timestamp", "person_count", "max_confidence", "snapshot", "review_status", "source", "note"]
REPORT_FIELDS = ["created_at", "case_reference", "last_seen_at", "last_seen_location", "visual_description", "clothing_description", "authorised_report"]
REVIEW_FIELDS = ["reviewed_at", "reviewer_reference", "case_reference", "sighting_id", "sighting_timestamp", "snapshot", "decision", "review_note"]

MODEL_LOCK = threading.Lock()
CSV_LOCK = threading.Lock()

st.set_page_config(page_title="Campus Sentinel AI | Person Monitoring", page_icon="🛡️", layout="wide")

# Baseline stays the default. A fine-tuned model becomes selectable only after
# its checkpoint exists; the user should choose it only after test-set comparison.
model_options: dict[str, Path] = {"Pretrained baseline — yolo26n.pt": BASELINE_MODEL_PATH}
if TRAINED_MODELS_DIR.exists():
    for candidate in sorted(TRAINED_MODELS_DIR.glob("*/weights/best.pt")):
        model_options[f"Campus fine-tuned — {candidate.parent.parent.name}"] = candidate
selected_model_label = st.sidebar.selectbox("Person detector checkpoint", list(model_options.keys()), index=0)
MODEL_PATH = model_options[selected_model_label]
st.sidebar.caption("Choose a campus-trained checkpoint only after comparing its precision, recall and mAP on the held-out test set.")


@st.cache_resource(show_spinner="Loading person detector...")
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


def save_person_sighting(frame_bgr, person_boxes: list[tuple[list[int], float]]) -> Path:
    ensure_parent(EVENT_CSV)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = SNAPSHOT_DIR / f"person_sighting_{stamp}.jpg"
    ok = cv2.imwrite(str(image_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("OpenCV could not save the person-sighting snapshot.")
    sighting_id = f"PS-{stamp}"
    append_csv(EVENT_CSV, EVENT_FIELDS, {
        "sighting_id": sighting_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "person_count": len(person_boxes),
        "max_confidence": f"{max((item[1] for item in person_boxes), default=0.0):.4f}",
        "snapshot": str(image_path.relative_to(ROOT)),
        "review_status": "PENDING_HUMAN_REVIEW",
        "source": "STREAMLIT_LIVE_CAMERA",
        "note": "Generic person-presence detection only. Not a missing-person identity match.",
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
        "fps_window_start": time.perf_counter(),
        "fps_frames": 0,
        "infer_times": deque(maxlen=30),
        "latencies": deque(maxlen=30),
    }

    def video_frame_callback(video_frame: av.VideoFrame) -> av.VideoFrame:
        frame_bgr = video_frame.to_ndarray(format="bgr24")
        now = time.perf_counter()
        state = callback_state
        state["fps_frames"] += 1

        fps_elapsed = now - state["fps_window_start"]
        if fps_elapsed >= 1.0:
            measured_fps = state["fps_frames"] / max(fps_elapsed, 1e-6)
            with stats_lock:
                stats["camera_fps"] = measured_fps
            state["fps_frames"] = 0
            state["fps_window_start"] = now

        if now - state["last_inference"] >= infer_interval:
            started = time.perf_counter()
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

                boxes_now: list[tuple[list[int], float]] = []
                if result.boxes is not None and len(result.boxes) > 0:
                    coordinates = result.boxes.xyxy.cpu().tolist()
                    confidences = result.boxes.conf.cpu().tolist()
                    for coords, conf in zip(coordinates, confidences):
                        boxes_now.append(([int(round(v)) for v in coords], float(conf)))

                state["last_boxes"] = boxes_now
                state["recent_person_flags"].append(bool(boxes_now))
                state["last_inference"] = now
                latency_ms = (time.perf_counter() - started) * 1000.0
                state["latencies"].append(latency_ms)
                state["infer_times"].append(time.perf_counter())
                if len(state["infer_times"]) >= 2:
                    span = state["infer_times"][-1] - state["infer_times"][0]
                    infer_rate = (len(state["infer_times"]) - 1) / max(span, 1e-6)
                else:
                    infer_rate = 0.0

                with stats_lock:
                    stats["last_latency_ms"] = latency_ms
                    stats["avg_latency_ms"] = sum(state["latencies"]) / len(state["latencies"])
                    stats["inference_updates_per_sec"] = infer_rate
                    stats["last_person_count"] = len(boxes_now)
                    stats["last_person_confidence"] = max((item[1] for item in boxes_now), default=0.0)
                    stats["last_inference_at"] = datetime.now().strftime("%H:%M:%S")
                    stats["detector_status"] = "PERSON DETECTED" if boxes_now else "NO PERSON DETECTED IN LATEST INFERENCE"

                # Save a generic sighting only after presence is observed in 2 of 3
                # inference windows. This does not track whether it is the same person.
                if (save_sightings and len(state["recent_person_flags"]) == 3
                        and sum(state["recent_person_flags"]) >= 2
                        and boxes_now
                        and time.time() - state["last_alert"] >= 20.0):
                    saved = save_person_sighting(frame_bgr, boxes_now)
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
            label = f"PERSON DETECTED {conf:.2f} | NOT ID MATCH"
            cv2.putText(annotated, label, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(annotated, label, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 150), 1, cv2.LINE_AA)
        overlay = f"PERSON PRESENCE ONLY | {imgsz}px | CPU"
        cv2.putText(annotated, overlay, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, overlay, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    return video_frame_callback


def render_live_stats(stats: dict, stats_lock: threading.Lock, playing: bool) -> None:
    with stats_lock:
        snapshot = dict(stats)
    columns = st.columns(4)
    columns[0].metric("Incoming camera FPS", f"{snapshot.get('camera_fps', 0.0):.1f}")
    columns[1].metric("YOLO inference / sec", f"{snapshot.get('inference_updates_per_sec', 0.0):.1f}")
    columns[2].metric("Average YOLO latency", f"{snapshot.get('avg_latency_ms', 0.0):.0f} ms")
    columns[3].metric("People in latest inference", int(snapshot.get("last_person_count", 0)))
    if playing:
        st.caption(
            f"Last inference: {snapshot.get('last_inference_at', 'waiting')} | "
            f"Highest current confidence: {snapshot.get('last_person_confidence', 0.0):.3f} | "
            f"New sightings saved this run: {snapshot.get('sightings_saved', 0)}"
        )
    if snapshot.get("last_error"):
        st.error(f"Camera/model error: {snapshot['last_error']}")


@st.fragment(run_every=1.0)
def refresh_camera_stats(stats: dict, stats_lock: threading.Lock, playing: bool) -> None:
    render_live_stats(stats, stats_lock, playing)


def safe_snapshot_path(relative_path: str) -> Path | None:
    candidate = (ROOT / str(relative_path)).resolve()
    try:
        candidate.relative_to(ROOT.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


# ------------------------------- Page shell ---------------------------------
st.title("🛡️ Campus Sentinel AI")
st.subheader("Person Detection & Missing-Person Case Assistance")
st.error(
    "IMPORTANT: This system does NOT detect whether someone is missing. "
    "YOLO detects generic people in the camera view. It cannot recognise a named person "
    "or automatically match a sighting to a missing-person case. Staff must review every snapshot manually."
)
st.caption(f"Person-presence prototype | Model: {selected_model_label} | Local camera processing | No face recognition or automated identity matching")

if not MODEL_PATH.exists():
    st.error(f"Person model not found: {MODEL_PATH}. Put yolo26n.pt in the project root.")
    st.stop()

try:
    person_model = load_person_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load person detector: {exc}")
    st.stop()

all_events = read_csv_safe(EVENT_CSV, EVENT_FIELDS)
reports = read_csv_safe(REPORTS_CSV, REPORT_FIELDS)
reviews = read_csv_safe(REVIEWS_CSV, REVIEW_FIELDS)
pending_count = 0
if not all_events.empty and "review_status" in all_events.columns:
    pending_count = int(all_events["review_status"].astype(str).eq("PENDING_HUMAN_REVIEW").sum())

summary = st.columns(4)
summary[0].metric("Person sightings", len(all_events))
summary[1].metric("Authorised cases", len(reports))
summary[2].metric("Pending human review", pending_count)
summary[3].metric("Review decisions", len(reviews))

camera_tab, assistance_tab, metrics_tab, events_tab = st.tabs([
    "📷 Live Person Camera", "🧭 Case Assistance", "📊 Accuracy & Speed", "🗂️ Person Sightings"
])

# -------------------------------- Camera ------------------------------------
with camera_tab:
    st.markdown("### Live person-presence detector")
    st.write(
        "The camera runs the YOLO26n COCO person class only. A box means a person-like object "
        "was detected in that frame; it does not mean the person is missing or belongs to a case."
    )
    set1, set2, set3 = st.columns(3)
    with set1:
        selected_imgsz = st.select_slider("Inference image size", options=[320, 416, 512, 640], value=320)
    with set2:
        selected_conf = st.slider("Detection confidence threshold", 0.20, 0.85, 0.35, 0.05,
                                  help="Lower values may detect more people but can also increase false detections. This is not an accuracy setting.")
    with set3:
        selected_interval = st.slider("Minimum interval between YOLO runs (seconds)", 0.10, 0.80, 0.20, 0.05)

    st.info("Start with 320 px for speed. Compare 416 or 640 px if people are small or far away. Larger images usually take longer on CPU.")
    save_sightings = st.checkbox("Save confirmed generic person sightings for authorised manual review", value=False)
    if save_sightings:
        st.warning("Snapshots will be saved to the new person-monitoring folder. Use only an approved camera and restricted local device.")

    live_stats = {
        "camera_fps": 0.0, "inference_updates_per_sec": 0.0, "avg_latency_ms": 0.0,
        "last_latency_ms": 0.0, "last_person_count": 0, "last_person_confidence": 0.0,
        "last_inference_at": "waiting", "sightings_saved": 0, "last_sighting_path": "",
        "last_error": "", "detector_status": "Waiting for camera",
    }
    live_stats_lock = threading.Lock()
    frame_callback = build_frame_callback(
        person_model, live_stats, live_stats_lock, int(selected_imgsz), float(selected_conf),
        float(selected_interval), bool(save_sightings)
    )
    rtc = webrtc_streamer(
        key=f"person-camera-v2-{selected_imgsz}-{selected_conf:.2f}-{selected_interval:.2f}-{int(save_sightings)}",
        video_frame_callback=frame_callback,
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 24}},
            "audio": False,
        },
        async_processing=True,
    )
    playing = bool(rtc.state.playing)
    refresh_camera_stats(live_stats, live_stats_lock, playing)
    if not playing:
        st.caption("Press START above and allow the browser camera permission. Close other camera applications first if access fails.")
    st.caption("Incoming camera FPS measures browser video frames. YOLO inference/sec and latency measure the detector only.")

# ------------------------ Missing-person case assistance --------------------
with assistance_tab:
    st.markdown("### Authorised missing-person case register")
    st.write(
        "This is a case-record and manual-review workflow, not an AI missing-person detector. "
        "A staff member creates an authorised case, opens generic person-sighting snapshots, "
        "and records a human decision. The software does not compare identities."
    )
    with st.form("person_case_form", clear_on_submit=True):
        case_ref = st.text_input("Approved case reference", placeholder="Example: CAMPUS-CASE-001")
        last_seen_location = st.text_input("Last-seen campus area", placeholder="Example: Main library entrance")
        last_seen_date = st.date_input("Last-seen date", value=date.today())
        last_seen_time = st.time_input("Approximate last-seen time", value=dt_time(12, 0))
        visual_description = st.text_area("Brief visual description for staff review", placeholder="Use only details needed for a human review.")
        clothing_description = st.text_area("Clothing / carried items", placeholder="Example: dark jacket, light trousers, backpack")
        authorised = st.checkbox("I am authorised to record this case for campus safety review.", value=False)
        submit_case = st.form_submit_button("Save authorised case")
    if submit_case:
        if not case_ref.strip() or not visual_description.strip() or not authorised:
            st.error("Enter a case reference and visual description, and confirm authorisation.")
        else:
            current_reports = read_csv_safe(REPORTS_CSV, REPORT_FIELDS)
            if not current_reports.empty and case_ref.strip() in current_reports["case_reference"].astype(str).values:
                st.error("That case reference already exists.")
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
                st.success("Case saved. No person has been automatically identified or matched.")
                st.rerun()

    current_reports = read_csv_safe(REPORTS_CSV, REPORT_FIELDS)
    st.markdown("#### Saved authorised cases")
    if current_reports.empty:
        st.info("No case records yet. Add an authorised case only when there is a real, approved requirement.")
    else:
        st.dataframe(current_reports.tail(20), use_container_width=True, hide_index=True)

    st.markdown("#### Human review of generic person sightings")
    person_events = read_csv_safe(EVENT_CSV, EVENT_FIELDS)
    if current_reports.empty or person_events.empty:
        st.info("A case record and at least one saved person sighting are required before a review decision can be recorded.")
    else:
        person_events = person_events.reset_index(drop=True)
        case_options = current_reports["case_reference"].astype(str).tolist()
        event_indices = list(range(len(person_events)))
        with st.form("person_sighting_review_form"):
            chosen_case = st.selectbox("Case to review", case_options)
            chosen_index = st.selectbox(
                "Generic person sighting",
                event_indices,
                format_func=lambda ix: f"{person_events.loc[ix, 'timestamp']} | {person_events.loc[ix, 'sighting_id']}",
            )
            selected_event = person_events.loc[int(chosen_index)]
            review_snapshot = safe_snapshot_path(str(selected_event.get("snapshot", "")))
            if review_snapshot:
                st.image(str(review_snapshot), caption="Generic person sighting — manual visual review only", use_container_width=True)
            else:
                st.warning("The snapshot file for this sighting could not be found.")
            decision = st.selectbox("Manual reviewer decision", [
                "NEEDS_FURTHER_REVIEW",
                "POSSIBLE_RELEVANT_SIGHTING",
                "NOT_RELEVANT_TO_CASE",
                "INSUFFICIENT_VISUAL_EVIDENCE",
            ])
            reviewer_reference = st.text_input("Authorised reviewer reference / initials")
            review_note = st.text_area("Review rationale", placeholder="Record why this sighting may or may not be relevant. Do not claim AI identification.")
            submit_review = st.form_submit_button("Save human review decision")
        if submit_review:
            if not reviewer_reference.strip():
                st.error("Enter an authorised reviewer reference for the audit trail.")
            else:
                chosen = person_events.loc[int(chosen_index)]
                append_csv(REVIEWS_CSV, REVIEW_FIELDS, {
                    "reviewed_at": datetime.now().isoformat(timespec="seconds"),
                    "reviewer_reference": reviewer_reference.strip(),
                    "case_reference": chosen_case,
                    "sighting_id": chosen.get("sighting_id", ""),
                    "sighting_timestamp": chosen.get("timestamp", ""),
                    "snapshot": chosen.get("snapshot", ""),
                    "decision": decision,
                    "review_note": review_note.strip(),
                })
                st.success("Manual review decision saved. This is not an AI identity match or confirmation.")
                st.rerun()

    current_reviews = read_csv_safe(REVIEWS_CSV, REVIEW_FIELDS)
    st.markdown("#### Human review audit trail")
    if current_reviews.empty:
        st.caption("No manual review decisions recorded yet.")
    else:
        st.dataframe(current_reviews.tail(30), use_container_width=True, hide_index=True)

# ------------------------------- Evaluation ---------------------------------
with metrics_tab:
    st.markdown("### Measured person-detector performance")
    st.write(
        "A live confidence value (for example 0.91) is the model's confidence for one detection. "
        "It is NOT 91% accuracy. Precision, recall and mAP require human-labelled bounding boxes in a separate test set."
    )
    if METRICS_JSON.exists():
        try:
            import json
            payload = __import__("json").loads(METRICS_JSON.read_text(encoding="utf-8"))
            metrics = payload.get("metrics", {})
            cols = st.columns(4)
            for col, label, key in zip(cols, ["Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95"], ["precision", "recall", "map50", "map50_95"]):
                value = metrics.get(key)
                col.metric(label, f"{float(value) * 100:.1f}%" if value is not None else "N/A")
            st.caption(f"Evaluated: {payload.get('evaluated_at', 'unknown')} | Model: {payload.get('model_path', 'unknown')} | Split: {payload.get('split', 'unknown')} | Image size: {payload.get('imgsz', 'unknown')} px")
            st.write("Evaluation inference timing (ms/image):", payload.get("speed_ms_per_image", {}))
            st.caption(payload.get("interpretation_note", "Metrics apply only to the labelled evaluation split."))
        except Exception as exc:
            st.error(f"Could not read person evaluation metrics: {exc}")
    else:
        st.warning("Not evaluated yet: no person accuracy percentage is available. Do not use live confidence as accuracy.")

    st.markdown("### Recommended local-camera test dataset")
    st.code(
        "path: F:/Campus-Sentinel-AI/datasets/person_eval\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person",
        language="yaml",
    )
    st.write("For every image, create a YOLO label file with the same filename. Label every visible person with a bounding box. If no person is present, create an empty label file. Keep video bursts/near-identical frames in the same split.")
    st.info("Start with a small pilot set, then expand across camera locations, indoor/outdoor light, near/far distances, partial occlusion and empty scenes. Use a held-out test split only once for final reporting.")
    st.markdown("### Measured camera benchmark results")
    st.write("These results come from the separate camera benchmark script. They measure speed only; they do not measure detection accuracy.")
    benchmark_root = ROOT / "runs" / "campus_sentinel" / "person_detector_eval"
    benchmark_files = [
        ("320 px", benchmark_root / "camera_benchmark.json"),
        ("416 px", benchmark_root / "camera_benchmark_416.json"),
        ("640 px", benchmark_root / "camera_benchmark_640.json"),
    ]
    benchmark_rows = []
    for label, benchmark_path in benchmark_files:
        if benchmark_path.exists():
            try:
                benchmark = __import__("json").loads(benchmark_path.read_text(encoding="utf-8"))
                benchmark_rows.append({
                    "Image size": label,
                    "Model": Path(str(benchmark.get("model", "unknown"))).name,
                    "Stream FPS": benchmark.get("stream_fps"),
                    "Inference updates/sec": benchmark.get("inference_updates_per_second"),
                    "Average latency (ms)": benchmark.get("average_inference_ms"),
                    "P95 latency (ms)": benchmark.get("p95_inference_ms"),
                    "Confidence threshold": benchmark.get("confidence_threshold"),
                })
            except Exception as exc:
                st.warning(f"Could not read {benchmark_path.name}: {exc}")
    if benchmark_rows:
        st.dataframe(pd.DataFrame(benchmark_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No camera benchmark files yet. Run the 320, 416 and 640 px benchmark commands from the accuracy kit to populate this table.")

    st.markdown("### Camera speed tuning")
    st.write("Compare 320, 416 and 640 px at the same camera position, model, confidence threshold, interval and lighting. Lower image size and longer intervals can improve responsiveness, but may reduce detection of small/distant people. Do not compare FPS from different laptops or camera settings as if they were accuracy scores.")

# ---------------------------------- Logs ------------------------------------
with events_tab:
    st.markdown("### Person sightings recorded by this dashboard")
    fresh_events = read_csv_safe(EVENT_CSV, EVENT_FIELDS)
    if fresh_events.empty:
        st.info("No person sightings saved yet. Start the live camera and enable the authorised human-review save option.")
    else:
        st.dataframe(fresh_events.tail(100), use_container_width=True, hide_index=True)
        csv_bytes = fresh_events.to_csv(index=False).encode("utf-8")
        st.download_button("Download person-sighting CSV", csv_bytes, file_name="campus_sentinel_person_sightings.csv", mime="text/csv")
        if st.button("Refresh person sightings"):
            st.rerun()
    st.caption(f"Person-only data folder: {MONITOR_ROOT}")
