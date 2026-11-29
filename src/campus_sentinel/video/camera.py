
import cv2

from src.campus_sentinel.detection.object_detector import load_model


def analyze_video(
    video_path,
    confidence=0.25,
    sample_every_seconds=2,
    max_samples=12,
):
    """
    Analyze up to max_samples frames from the beginning
    of an uploaded video.

    Returns:
        samples: annotated frames with timestamps
        detections: object predictions from sampled frames
    """
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(
            "Unable to open this video. Try an MP4 file."
        )

    fps = capture.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25.0

    frame_interval = max(
        1,
        int(fps * sample_every_seconds),
    )

    samples = []
    detections = []
    frame_index = 0
    sample_count = 0

    try:
        model = load_model()

        while sample_count < max_samples:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % frame_interval == 0:
                results = model.predict(
                    source=frame,
                    conf=confidence,
                    imgsz=640,
                    verbose=False,
                )

                result = results[0]
                timestamp = round(frame_index / fps, 1)

                # Convert annotated BGR output to RGB.
                annotated_frame = cv2.cvtColor(
                    result.plot(),
                    cv2.COLOR_BGR2RGB,
                )

                samples.append({
                    "time_seconds": timestamp,
                    "image": annotated_frame,
                })

                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls[0].item())
                        score = float(box.conf[0].item())

                        detections.append({
                            "Object": result.names[class_id],
                            "Confidence (%)": round(
                                score * 100, 2
                            ),
                            "Frame (s)": timestamp,
                        })

                sample_count += 1

            frame_index += 1

    finally:
        capture.release()

    if not samples:
        raise ValueError(
            "No frames could be read from this video."
        )

    return samples, detections
