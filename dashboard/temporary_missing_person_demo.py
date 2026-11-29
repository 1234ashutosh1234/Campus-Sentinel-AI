from __future__ import annotations

import csv
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import av
import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import RTCConfiguration, webrtc_streamer


# -----------------------------------------------------------------------------
# Temporary, clearly labelled demonstration only.
# Person detection + human comparison of descriptive notes. No face recognition.
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "runs" / "campus_sentinel" / "temporary_missing_person_demo"
SNAPSHOT_DIR = DEMO_ROOT / "snapshots"
CASES_CSV = DEMO_ROOT / "demo_cases.csv"
SIGHTINGS_CSV = DEMO_ROOT / "demo_person_sightings.csv"
REVIEWS_CSV = DEMO_ROOT / "demo_manual_reviews.csv"
MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"

for folder in (DEMO_ROOT, SNAPSHOT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

CASE_FIELDS = [
    "case_id", "case_type", "last_seen_area", "last_seen_time",
    "clothing_description", "additional_description", "created_at",
]
SIGHTING_FIELDS = [
    "sighting_id", "timestamp", "person_count", "max_confidence",
    "snapshot", "review_status",
]
REVIEW_FIELDS = [
    "review_id", "reviewed_at", "case_id", "sighting_id",
    "observed_clothing", "decision", "reviewer_note",
]


def ensure_csv(path: Path, fields: list[str]) -> None:
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    ensure_csv(path, fields)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writerow({k: row.get(k, "") for k in fields})


def read_csv(path: Path, fields: list[str]) -> pd.DataFrame:
    ensure_csv(path, fields)
    try:
        return pd.read_csv(path).fillna("")
    except (pd.errors.EmptyDataError, UnicodeDecodeError):
        return pd.DataFrame(columns=fields)


def seed_demo_case() -> None:
    """Insert one obviously fictional record so the teacher can see the flow."""
    df = read_csv(CASES_CSV, CASE_FIELDS)
    if df.empty:
        append_csv(CASES_CSV, CASE_FIELDS, {
            "case_id": "DEMO-001",
            "case_type": "SIMULATED TRAINING CASE — NOT A REAL PERSON",
            "last_seen_area": "Demo corridor (fictional)",
            "last_seen_time": "Demo time only",
            "clothing_description": "Blue shirt; dark trousers; backpack",
            "additional_description": "Fictional case used to demonstrate manual review.",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        })


class PersonDemoEngine:
    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")
        self.model = YOLO(str(MODEL_PATH))
        self.lock = threading.RLock()
        self.imgsz = 416
        self.conf = 0.35
        self.every_n_frames = 3
        self.save_sightings = True
        self.frame_index = 0
        self.frame_times: deque[float] = deque(maxlen=60)
        self.inference_times: deque[float] = deque(maxlen=30)
        self.recent_presence: deque[bool] = deque(maxlen=5)
        self.last_save_monotonic = 0.0
        self.latest = {
            "person_count": 0,
            "max_confidence": 0.0,
            "inference_ms": 0.0,
            "stream_fps": 0.0,
            "inference_per_sec": 0.0,
            "last_inference": "Not started",
            "status": "Waiting for camera",
        }

    def set_config(self, imgsz: int, conf: float, save_sightings: bool) -> None:
        with self.lock:
            self.imgsz = int(imgsz)
            self.conf = float(conf)
            self.save_sightings = bool(save_sightings)

    @staticmethod
    def _rate(times: deque[float]) -> float:
        if len(times) < 2:
            return 0.0
        elapsed = times[-1] - times[0]
        return (len(times) - 1) / elapsed if elapsed > 0 else 0.0

    def _save_sighting(self, image, person_count: int, max_confidence: float) -> None:
        now_mono = time.monotonic()
        if now_mono - self.last_save_monotonic < 10.0:
            return
        self.last_save_monotonic = now_mono
        stamp = datetime.now()
        sighting_id = "DEMO-PS-" + stamp.strftime("%Y%m%d-%H%M%S-%f")
        filename = f"{sighting_id}.jpg"
        destination = SNAPSHOT_DIR / filename
        if not cv2.imwrite(str(destination), image):
            return
        rel_snapshot = str(destination.relative_to(PROJECT_ROOT))
        append_csv(SIGHTINGS_CSV, SIGHTING_FIELDS, {
            "sighting_id": sighting_id,
            "timestamp": stamp.isoformat(timespec="seconds"),
            "person_count": person_count,
            "max_confidence": f"{max_confidence:.4f}",
            "snapshot": rel_snapshot,
            "review_status": "PENDING_MANUAL_REVIEW",
        })

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        now = time.monotonic()
        with self.lock:
            self.frame_times.append(now)
            self.frame_index += 1
            do_inference = self.frame_index % self.every_n_frames == 0
            imgsz = self.imgsz
            conf = self.conf
            save_enabled = self.save_sightings

        drawn = image.copy()
        count = 0
        max_confidence = 0.0
        inference_ms = 0.0

        if do_inference:
            start = time.perf_counter()
            result = self.model.predict(
                image, imgsz=imgsz, conf=conf, classes=[0], device="cpu", verbose=False
            )[0]
            inference_ms = (time.perf_counter() - start) * 1000.0
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                coords = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()
                count = len(scores)
                max_confidence = float(max(scores))
                for (x1, y1, x2, y2), score in zip(coords, scores):
                    p1 = (int(x1), int(y1))
                    p2 = (int(x2), int(y2))
                    cv2.rectangle(drawn, p1, p2, (50, 220, 70), 2)
                    cv2.putText(
                        drawn, f"PERSON {float(score):.2f} | NOT ID MATCH",
                        (p1[0], max(24, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (50, 220, 70), 2, cv2.LINE_AA,
                    )

            with self.lock:
                self.inference_times.append(time.monotonic())
                self.recent_presence.append(count > 0)
                self.latest.update({
                    "person_count": count,
                    "max_confidence": max_confidence,
                    "inference_ms": inference_ms,
                    "stream_fps": self._rate(self.frame_times),
                    "inference_per_sec": self._rate(self.inference_times),
                    "last_inference": datetime.now().strftime("%H:%M:%S"),
                    "status": "PERSON DETECTED — GENERIC PRESENCE ONLY" if count else "No person detected in latest inference",
                })
                confirmed = len(self.recent_presence) == 5 and sum(self.recent_presence) >= 3

            if save_enabled and confirmed:
                self._save_sighting(drawn, count, max_confidence)

        # Persistent disclaimer on the displayed feed.
        cv2.rectangle(drawn, (0, 0), (drawn.shape[1], 34), (20, 20, 20), -1)
        cv2.putText(
            drawn, "PERSON PRESENCE ONLY | NO FACE / ID MATCHING",
            (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
        return av.VideoFrame.from_ndarray(drawn, format="bgr24")


@st.cache_resource
    # Streamlit keeps one model/engine instance across reruns.
def get_engine() -> PersonDemoEngine:
    return PersonDemoEngine()


st.set_page_config(page_title="Campus Sentinel AI", page_icon="🛡️", layout="wide")
seed_demo_case()

st.title("🛡️ Campus Sentinel AI — Person Detection & Case Assistance")
st.error(
    "DEMO MODE ONLY. This page detects generic people and saves snapshots. "
    "It does NOT recognise faces, identify a named person, track identity, "
    "or automatically match a sighting to a missing-person case. Clothing notes are "
    "manually recorded and reviewed by a human. DEMO-001 is fictional."
)
st.caption("Separate temporary app · Uses yolo26n.pt · Writes only to runs/campus_sentinel/temporary_missing_person_demo/")

try:
    engine = get_engine()
except Exception as exc:
    st.exception(exc)
    st.stop()

img_col, conf_col, save_col = st.columns([1, 1, 1])
with img_col:
    image_size = st.selectbox("Inference image size", [320, 416, 640], index=1)
with conf_col:
    confidence = st.slider("Person confidence threshold", 0.10, 0.90, 0.35, 0.05)
with save_col:
    save_enabled = st.toggle("Save confirmed person sightings", value=True)
engine.set_config(image_size, confidence, save_enabled)

live_tab, cases_tab, review_tab, log_tab = st.tabs([
    "📷 Live Person Camera", "🧭 Fictional Case Register", "📝 Manual Visual Review", "🗂️ Person Sightings"
])

with live_tab:
    st.subheader("Live person-presence detection")
    st.write("A green box indicates a YOLO26n person-class detection. The label deliberately says NOT ID MATCH.")
    rtc_config = RTCConfiguration({"iceServers": []})
    webrtc_streamer(
        key="campus-sentinel-temporary-person-demo",
        video_frame_callback=engine.recv,
        rtc_configuration=rtc_config,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    @st.fragment(run_every="1s")
    def show_live_metrics():
        with engine.lock:
            values = dict(engine.latest)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("People in latest inference", values["person_count"])
        m2.metric("Max detection confidence", f'{values["max_confidence"]:.2f}')
        m3.metric("YOLO inference rate", f'{values["inference_per_sec"]:.2f}/sec')
        m4.metric("Last inference latency", f'{values["inference_ms"]:.0f} ms')
        st.caption(f'Stream FPS: {values["stream_fps"]:.1f} · Last inference: {values["last_inference"]} · {values["status"]}')
    show_live_metrics()
    st.info("Sighting saving requires person detections in at least 3 of the last 5 inference cycles and has a 10-second cooldown.")

with cases_tab:
    st.subheader("Fictional missing-person training case")
    st.warning("Use fictional details only in this temporary demonstration. Do not enter real person's personal or biometric data.")
    cases_df = read_csv(CASES_CSV, CASE_FIELDS)
    st.dataframe(cases_df, use_container_width=True, hide_index=True)
    with st.form("new_demo_case_form", clear_on_submit=True):
        st.markdown("**Add another fictional case**")
        case_id = st.text_input("Demo case reference", placeholder="DEMO-002")
        last_seen_area = st.text_input("Fictional last-seen area", placeholder="Demo library entrance")
        last_seen_time = st.text_input("Fictional last-seen time", placeholder="10:30 AM")
        clothing = st.text_input("Reported clothing description", placeholder="Blue shirt, dark trousers, backpack")
        extra = st.text_area("Additional non-sensitive description", placeholder="Training note only")
        authorised = st.checkbox("I confirm this is fictional training data and I am authorised to use the demo")
        submitted = st.form_submit_button("Save fictional demo case")
    if submitted:
        if not authorised:
            st.error("Please confirm the fictional training-data notice.")
        elif not case_id.strip() or not clothing.strip():
            st.error("Enter a case reference and clothing description.")
        else:
            existing = read_csv(CASES_CSV, CASE_FIELDS)
            if case_id.strip() in existing.get("case_id", pd.Series(dtype=str)).astype(str).tolist():
                st.error("That demo case reference already exists.")
            else:
                append_csv(CASES_CSV, CASE_FIELDS, {
                    "case_id": case_id.strip(),
                    "case_type": "SIMULATED TRAINING CASE — NOT A REAL PERSON",
                    "last_seen_area": last_seen_area.strip(),
                    "last_seen_time": last_seen_time.strip(),
                    "clothing_description": clothing.strip(),
                    "additional_description": extra.strip(),
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                })
                st.success("Fictional case saved.")
                st.rerun()

with review_tab:
    st.subheader("Human comparison of clothing notes and saved snapshots")
    st.info("This is a manual review aid. The app does not calculate identity similarity or determine that a person is the missing subject.")
    cases_df = read_csv(CASES_CSV, CASE_FIELDS)
    sightings_df = read_csv(SIGHTINGS_CSV, SIGHTING_FIELDS)
    if cases_df.empty or sightings_df.empty:
        st.warning("Create a demo case and save at least one person sighting from the camera first.")
    else:
        case_ids = cases_df["case_id"].astype(str).tolist()
        sighting_ids = sightings_df["sighting_id"].astype(str).tolist()
        selected_case = st.selectbox("Select fictional case", case_ids)
        selected_sighting = st.selectbox("Select saved person sighting", sighting_ids)
        case_row = cases_df[cases_df["case_id"].astype(str) == selected_case].iloc[0]
        sighting_row = sightings_df[sightings_df["sighting_id"].astype(str) == selected_sighting].iloc[0]
        left, right = st.columns(2)
        with left:
            st.markdown("**Case description (fictional)**")
            st.write(f'Case: {case_row["case_id"]}')
            st.write(f'Area: {case_row["last_seen_area"]}')
            st.write(f'Clothing reported: {case_row["clothing_description"]}')
            st.write(f'Additional note: {case_row["additional_description"]}')
        with right:
            st.markdown("**Saved generic person sighting**")
            st.write(f'Time: {sighting_row["timestamp"]}')
            st.write(f'Person count: {sighting_row["person_count"]}')
            st.write(f'Detector confidence: {sighting_row["max_confidence"]}')
            snapshot_path = PROJECT_ROOT / str(sighting_row["snapshot"])
            if snapshot_path.exists():
                st.image(str(snapshot_path), caption="Person-presence snapshot — not an identity match", use_container_width=True)
            else:
                st.warning("Snapshot file not found.")
        with st.form("manual_review_form", clear_on_submit=True):
            observed_clothing = st.text_input("Reviewer-observed clothing / visible items", placeholder="Example: appears to wear a blue top; image unclear")
            decision = st.selectbox("Manual review decision", [
                "POSSIBLE_VISUAL_DESCRIPTION_OVERLAP — FOLLOW UP MANUALLY",
                "NO_OBVIOUS_DESCRIPTION_OVERLAP",
                "INCONCLUSIVE — NEEDS BETTER EVIDENCE",
            ])
            reviewer_note = st.text_area("Reviewer note", placeholder="Describe uncertainty; do not infer identity from appearance.")
            confirmed_review = st.checkbox("I understand this is a human observation, not identity verification")
            review_submit = st.form_submit_button("Save manual review decision")
        if review_submit:
            if not confirmed_review:
                st.error("Please confirm the human-review notice.")
            else:
                review_id = "DEMO-RV-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                append_csv(REVIEWS_CSV, REVIEW_FIELDS, {
                    "review_id": review_id,
                    "reviewed_at": datetime.now().isoformat(timespec="seconds"),
                    "case_id": selected_case,
                    "sighting_id": selected_sighting,
                    "observed_clothing": observed_clothing,
                    "decision": decision,
                    "reviewer_note": reviewer_note,
                })
                st.success("Manual review saved as a demo review. This is not a confirmed identity match.")
                st.rerun()

with log_tab:
    st.subheader("Person sightings and review log")
    sightings_df = read_csv(SIGHTINGS_CSV, SIGHTING_FIELDS)
    reviews_df = read_csv(REVIEWS_CSV, REVIEW_FIELDS)
    cases_df = read_csv(CASES_CSV, CASE_FIELDS)
    a, b, c = st.columns(3)
    a.metric("Demo person sightings", len(sightings_df))
    b.metric("Fictional cases", len(cases_df))
    c.metric("Manual review decisions", len(reviews_df))
    if sightings_df.empty:
        st.info("No demo sightings yet. Start the camera and enable saving.")
    else:
        st.dataframe(sightings_df, use_container_width=True, hide_index=True)
        st.download_button("Download demo sightings CSV", sightings_df.to_csv(index=False), "demo_person_sightings.csv", "text/csv")
    if not reviews_df.empty:
        st.markdown("**Manual review history**")
        st.dataframe(reviews_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Temporary demonstration build. All records are stored separately from the regular dashboard. "
    "Delete this demo script and its temporary data folder after the presentation if you no longer need them."
)
