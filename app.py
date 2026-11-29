
import hashlib
import json
from datetime import datetime
from io import BytesIO

import tempfile
from pathlib import Path

from src.campus_sentinel.video.camera import analyze_video
import pandas as pd
import streamlit as st
from PIL import Image

from src.campus_sentinel.detection.object_detector import detect_image
from src.campus_sentinel.alerts.alert_manager import (
    create_alert,
    get_alerts,
    init_db,
    update_alert,
)


st.set_page_config(
    page_title="Campus Sentinel AI",
    page_icon="🛡️",
    layout="wide",
)

init_db()

STATUS_OPTIONS = [
    "Pending Review",
    "Follow-up Requested",
    "Dismissed",
]


def detection_summary(detections_json):
    """Create a readable summary of stored model predictions."""
    try:
        items = json.loads(detections_json)

        return ", ".join(
            f"{item['Object']} ({item['Confidence (%)']}%)"
            for item in items
        )

    except (ValueError, TypeError, KeyError):
        return "Detection details unavailable"


with st.sidebar:
    st.title("🛡️ Campus Sentinel")

    page = st.radio(
        "Navigation",
       [
    "Dashboard",
    "Image Review",
    "Video Review",
    "Alert Management",
    "About Project",
]
    )

    st.divider()
    st.caption("Development version 0.3.0")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":
    st.title("🛡️ Campus Sentinel AI")
    st.caption(
        "Intelligent Campus Safety, Threat Detection "
        "and Missing Person Assistance System"
    )

    alerts = get_alerts()

    pending_count = sum(
        alert["status"] == "Pending Review"
        for alert in alerts
    )

    follow_up_count = sum(
        alert["status"] == "Follow-up Requested"
        for alert in alerts
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Camera Sources", "Not connected")
    col2.metric("Pending Reviews", pending_count)
    col3.metric("Follow-up Requested", follow_up_count)
    col4.metric("Total Alerts", len(alerts))

    st.subheader("System Modules")

    left, right = st.columns(2)

    with left:
        st.markdown("### 📹 Video Input")
        st.write("Live camera integration is not active yet.")

        st.markdown("### 🔍 Object Detection")
        st.write("Upload an image to run the pretrained detector.")

    with right:
        st.markdown("### 🚨 Alert Management")
        st.write(
            "Submit detection results and record human review decisions."
        )

        st.markdown("### 🧑‍💼 Missing-Person Assistance")
        st.write(
            "Authorized case registration and candidate review "
            "will be added in a later stage."
        )

    st.info(
        "Detection results are predictions. A person or object "
        "being detected does not establish criminality or intent."
    )


# --------------------------------------------------
# IMAGE REVIEW
# --------------------------------------------------

elif page == "Image Review":
    st.title("🔍 AI Image Review")

    st.write(
        "Upload an image, run object detection, and submit "
        "the result for human review when appropriate."
    )

    uploaded_file = st.file_uploader(
        "Choose a JPG or PNG image",
        type=["jpg", "jpeg", "png"],
    )

    confidence = st.slider(
        "Detection confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        try:
            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded image",
                use_container_width=True,
            )

            if st.button(
                "Run AI Detection",
                type="primary",
                key="run_detection",
            ):
                with st.spinner(
                    "Loading the model and analyzing the image..."
                ):
                    annotated_image, detections = detect_image(
                        image,
                        confidence,
                    )

                st.session_state["last_analysis"] = {
                    "image_hash": image_hash,
                    "filename": uploaded_file.name,
                    "annotated_image": annotated_image,
                    "detections": detections,
                }

        except Exception as error:
            st.error(f"Could not process this image: {error}")

        analysis = st.session_state.get("last_analysis")

        if (
            analysis is not None
            and analysis["image_hash"] == image_hash
        ):
            st.divider()
            st.subheader("Detection Results")

            result_col, details_col = st.columns(2)

            with result_col:
                st.image(
                    analysis["annotated_image"],
                    caption="Model-generated annotations",
                    use_container_width=True,
                )

            detections = analysis["detections"]

            with details_col:
                st.metric("Objects Detected", len(detections))

                if detections:
                    st.dataframe(
                        pd.DataFrame(detections),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info(
                        "No objects were detected above the selected "
                        "threshold. This does not prove that no relevant "
                        "objects are present."
                    )

            st.warning(
                "The model's predictions are not verified findings. "
                "This general-purpose model is not a validated weapon "
                "detector."
            )

            # Submit only when the user explicitly requests review.
            if detections:
                submitted_key = f"submitted_{image_hash}"

                already_submitted = st.session_state.get(
                    submitted_key,
                    False,
                )

                if st.button(
                    "Submit Result for Human Review",
                    type="secondary",
                    key=f"submit_{image_hash}",
                    disabled=already_submitted,
                ):
                    alert_id = create_alert(
                        source_name=analysis["filename"],
                        detections=detections,
                    )

                    st.session_state[submitted_key] = True

                    st.success(
                        f"Alert #{alert_id} saved as Pending Review. "
                        "Open Alert Management to review it."
                    )

                if already_submitted:
                    st.info(
                        "This image result has already been submitted "
                        "during this session."
                    )


# --------------------------------------------------
# ALERT MANAGEMENT
# --------------------------------------------------

elif page == "Alert Management":
    
    st.title("🚨 Alert Management")

    st.write(
        "Review saved detection results and record a decision. "
        "No status is automatically assigned from the object's identity."
    )

    alerts = get_alerts()

    if not alerts:
        st.info(
            "No alerts yet. Go to Image Review, run detection, "
            "and submit a result for human review."
        )

    else:
        table_rows = []

        for alert in alerts:
            table_rows.append({
                "Alert ID": alert["id"],
                "Created At": alert["created_at"],
                "Source": alert["source_name"],
                "Detections": detection_summary(
                    alert["detections_json"]
                ),
                "Status": alert["status"],
            })

        st.subheader("Saved Alerts")

        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("Review an Alert")

        for alert in alerts:
            title = (
                f"Alert #{alert['id']} — "
                f"{alert['status']} — {alert['source_name']}"
            )

            with st.expander(title):
                st.write("Created:", alert["created_at"])

                st.markdown("**Recorded model predictions**")

                try:
                    recorded_detections = json.loads(
                        alert["detections_json"]
                    )

                    if recorded_detections:
                        st.dataframe(
                            pd.DataFrame(recorded_detections),
                            use_container_width=True,
                            hide_index=True,
                        )

                except (ValueError, TypeError):
                    st.write("Detection details could not be loaded.")

                st.caption(
                    "These predictions are for review, not proof "
                    "that a person has done anything wrong."
                )

                current_status = alert["status"]

                if current_status not in STATUS_OPTIONS:
                    current_status = "Pending Review"

                decision = st.selectbox(
                    "Review decision",
                    STATUS_OPTIONS,
                    index=STATUS_OPTIONS.index(current_status),
                    key=f"status_{alert['id']}",
                )

                note = st.text_area(
                    "Reviewer note (optional)",
                    value=alert["reviewer_note"],
                    key=f"note_{alert['id']}",
                    placeholder=(
                        "Record the reason for the decision "
                        "or any follow-up needed."
                    ),
                )

                if st.button(
                    "Save Review Decision",
                    key=f"save_{alert['id']}",
                ):
                    try:
                        update_alert(
                            alert_id=alert["id"],
                            status=decision,
                            reviewer_note=note,
                        )

                        st.success(
                            f"Review decision saved for alert "
                            f"#{alert['id']}."
                        )

                        st.rerun()

                    except (ValueError, OSError) as error:
                        st.error(f"Could not save the decision: {error}")

                        
elif page == "Video Review":
    st.title("🎥 Video Review")

    st.write(
        "Upload an authorized video to analyze selected frames. "
        "This version processes a limited number of frames from "
        "the beginning of the video."
    )

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "mov", "avi", "mkv"],
        key="video_upload",
    )

    confidence = st.slider(
        "Detection confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        key="video_confidence",
    )

    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()

        import hashlib

        video_hash = hashlib.sha256(
            video_bytes
        ).hexdigest()

        if st.button(
            "Analyze Video",
            type="primary",
            key="analyze_video",
        ):
            temp_path = None

            try:
                suffix = (
                    Path(uploaded_video.name).suffix or ".mp4"
                )

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False,
                ) as temp_file:
                    temp_file.write(video_bytes)
                    temp_path = temp_file.name

                with st.spinner(
                    "Analyzing selected video frames..."
                ):
                    samples, detections = analyze_video(
                        temp_path,
                        confidence=confidence,
                        sample_every_seconds=2,
                        max_samples=12,
                    )

                st.session_state["video_analysis"] = {
                    "video_hash": video_hash,
                    "filename": uploaded_video.name,
                    "samples": samples,
                    "detections": detections,
                }

            except Exception as error:
                st.error(
                    f"Video analysis failed: {error}"
                )

            finally:
                if temp_path is not None:
                    Path(temp_path).unlink(
                        missing_ok=True
                    )

        analysis = st.session_state.get(
            "video_analysis"
        )

        if (
            analysis is not None
            and analysis["video_hash"] == video_hash
        ):
            st.divider()
            st.subheader("Analysis Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Frames Analyzed",
                len(analysis["samples"]),
            )

            col2.metric(
                "Object Predictions",
                len(analysis["detections"]),
            )

            st.subheader("Sampled Frames")

            for start in range(
                0,
                len(analysis["samples"]),
                2,
            ):
                columns = st.columns(2)

                for offset, column in enumerate(columns):
                    index = start + offset

                    if index >= len(analysis["samples"]):
                        continue

                    sample = analysis["samples"][index]

                    with column:
                        st.image(
                            sample["image"],
                            caption=(
                                f"Video time: "
                                f"{sample['time_seconds']} seconds"
                            ),
                            use_container_width=True,
                        )

            detections = analysis["detections"]

            st.subheader("Detection Details")

            if detections:
                st.dataframe(
                    __import__("pandas").DataFrame(
                        detections
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

                submitted_key = (
                    f"video_submitted_{video_hash}"
                )

                if st.button(
                    "Submit Video Results for Human Review",
                    disabled=st.session_state.get(
                        submitted_key, False
                    ),
                    key="submit_video_results",
                ):
                    alert_id = create_alert(
                        source_name=analysis["filename"],
                        detections=detections,
                    )

                    st.session_state[submitted_key] = True

                    st.success(
                        f"Video results saved as alert "
                        f"#{alert_id}. Open Alert Management "
                        f"to review the results."
                    )

                if st.session_state.get(submitted_key, False):
                    st.info(
                        "These video results have already been "
                        "submitted during this session."
                    )

            else:
                st.info(
                    "No objects were detected in the sampled "
                    "frames above the selected threshold."
                )

            st.warning(
                "The results are model predictions, not verified "
                "security findings. This general-purpose model is "
                "not a validated weapon detector."
            )



# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "About Project":
    st.title("About Campus Sentinel AI")

    st.write(
        """
        Campus Sentinel AI is a student project designed to assist
        campus safety staff with image analysis, reviewable alerts,
        and authorized missing-person assistance.
        """
    )

    st.markdown("### Technology Stack")

    st.markdown(
        """
        - Python
        - Streamlit
        - Ultralytics YOLO
        - OpenCV
        - SQLite
        - Pandas
        - Pillow
        - Pytest
        """
    )

    st.markdown("### Current Capabilities")
    st.write(
        "Image-based object detection, persistent alert records, "
        "and manual review decisions."
    )

    st.markdown("### Not Yet Implemented")
    st.write(
        "Live camera integration, validated weapon detection, "
        "and missing-person case matching."
    )

    st.markdown("### Privacy and Safety")
    st.write(
        "Use authorized images and records, restrict access to "
        "personal information, and require human assessment "
        "before escalating safety concerns."
    )


st.divider()

st.caption(
    "Campus Sentinel AI | Local Development | "
    f"{datetime.now().strftime('%d %b %Y, %I:%M %p')}"
)
