
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from PIL import Image
from ultralytics import YOLO, YOLOWorld


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONFIG_PATH = (
    PROJECT_ROOT / "config" / "settings.yaml"
)


# ============================================================
# 2. MODEL 1: STANDARD COCO OBJECT DETECTION
# ============================================================

# COCO labels are mapped to the names used by Campus Sentinel.
COCO_LABELS = {
    "cell phone": "mobile phone",
    "laptop": "laptop",
    "backpack": "backpack",
    "handbag": "handbag",
    "suitcase": "suitcase",
    "book": "book",
    "knife": "knife",
    "scissors": "scissors",
}


# ============================================================
# 3. MODEL 2: YOLO-WORLD CUSTOM PROMPTS
# ============================================================

# Keep the initial vocabulary focused on exam-related items.
# Do not add "mobile phone" here: YOLO26 handles that class.

WORLD_PROMPT_TO_LABEL = {
    "a smartwatch with a digital screen worn on a wrist":
        "smartwatch",

    "a traditional analog wristwatch with visible clock hands":
        "traditional wristwatch",

    "a fitness tracker band worn on a wrist":
        "fitness tracker",

    "a handheld calculator":
        "calculator",

    "wireless earbuds":
        "wireless earbuds",

    "over-ear headphones":
        "headphones",

    "a USB flash drive":
        "USB flash drive",

    "a portable power bank":
        "power bank",

    "neckband earphones":
        "neckband",

    "an electronic pen or digital stylus":
        "electronic pen",

    "a pager device":
        "pager",

    "a small loose paper slip":
        "paper slip",

    "handwritten notes on a small piece of paper":
        "handwritten notes",

    "a digital camera":
        "digital camera",
}

WORLD_PROMPTS = list(WORLD_PROMPT_TO_LABEL.keys())


# ============================================================
# 4. LOAD SETTINGS
# ============================================================

def load_settings():
    """Read the Campus Sentinel configuration."""

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Settings file not found: {CONFIG_PATH}"
        )

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        settings = yaml.safe_load(file)

    if not isinstance(settings, dict):
        raise ValueError("Invalid settings.yaml file.")

    return settings


# ============================================================
# 5. LOAD BOTH PRETRAINED MODELS ONLY ONCE
# ============================================================

@lru_cache(maxsize=1)
def load_models():
    """
    Load the standard YOLO model and YOLO-World model.

    Custom training is not required for this version.
    """

    print("\nLoading Hybrid AI Detection System...")

    # Model 1: Common COCO objects.
    print("Loading YOLO26 common-object detector...")

    common_model = YOLO("yolo26n.pt")

    # Model 2: Additional exam-item categories.
    world_model = None

    try:
        print("Loading YOLO-World detector...")

        world_model = YOLOWorld(
            "yolov8s-worldv2.pt"
        )

        world_model.set_classes(WORLD_PROMPTS)

        print(
            f"YOLO-World ready: {len(WORLD_PROMPTS)} prompts."
        )

    except Exception as error:
        print(
            "\nWARNING: YOLO-World could not be loaded."
        )
        print(f"Reason: {error}")
        print(
            "Common-object detection will still be available."
        )

    print("\nHybrid models initialized.")

    return {
        "common": common_model,
        "world": world_model,
    }


# ============================================================
# 6. GET A MODEL CLASS NAME SAFELY
# ============================================================

def get_class_name(names, class_id):
    """Handle model names stored as either lists or dictionaries."""

    if isinstance(names, dict):
        return str(names[class_id])

    return str(names[class_id])


# ============================================================
# 7. COMMON DETECTION HELPER
# ============================================================

def add_detection(
    detections,
    class_name,
    confidence,
    source,
    allowed_classes,
    class_thresholds,
    box,
):
    """Apply class-specific thresholds before retaining a prediction."""

    class_name = class_name.strip().lower()

    # Only categories enabled in the exam configuration are retained.
    if class_name not in allowed_classes:
        return

    minimum = float(
        class_thresholds.get(class_name, 0.30)
    )

    if confidence < minimum:
        return

    x1, y1, x2, y2 = box

    detections.append({
        "Object": class_name,
        "Confidence (%)": round(confidence * 100, 2),
        "Source": source,
        "_box": (x1, y1, x2, y2),
    })


# ============================================================
# 8. RUN BOTH DETECTORS ON ONE FRAME
# ============================================================

def detect_frame(
    frame,
    settings=None,
    confidence_override=None,
):
    """
    Run standard YOLO and YOLO-World on the same frame.

    Returns:
        annotated_frame
        detections
    """

    if settings is None:
        settings = load_settings()

    detection_settings = settings.get(
        "detection", {}
    )

    alert_settings = settings.get(
        "alerts", {}
    )

    allowed_classes = {
        str(name).strip().lower()
        for name in alert_settings.get(
            "manual_check_classes", []
        )
    }

    if not allowed_classes:
        raise ValueError(
            "Add classes to alerts.manual_check_classes "
            "in settings.yaml."
        )

    general_confidence = float(
        detection_settings.get("confidence", 0.20)
    )

    world_confidence = float(
        detection_settings.get("world_confidence", 0.15)
    )

    image_size = int(
        detection_settings.get("image_size", 640)
    )

    class_thresholds = {
        str(name).strip().lower(): float(value)
        for name, value in detection_settings.get(
            "class_min_confidence", {}
        ).items()
    }

    if confidence_override is not None:
        general_confidence = float(confidence_override)
        world_confidence = min(
            world_confidence,
            general_confidence,
        )

    models = load_models()

    common_model = models["common"]
    world_model = models["world"]

    detections = []

    # ========================================================
    # MODEL 1: YOLO26 - COMMON OBJECTS
    # ========================================================

    common_results = common_model.predict(
        source=frame,
        conf=general_confidence,
        imgsz=image_size,
        max_det=40,
        verbose=False,
    )

    common_result = common_results[0]

    if common_result.boxes is not None:

        for box in common_result.boxes:

            class_id = int(box.cls[0].item())

            score = float(box.conf[0].item())

            original_name = get_class_name(
                common_result.names,
                class_id,
            ).lower()

            canonical_name = COCO_LABELS.get(
                original_name
            )

            if canonical_name is None:
                continue

            coordinates = tuple(
                int(value)
                for value in box.xyxy[0].tolist()
            )

            add_detection(
                detections=detections,
                class_name=canonical_name,
                confidence=score,
                source="YOLO26",
                allowed_classes=allowed_classes,
                class_thresholds=class_thresholds,
                box=coordinates,
            )

    # ========================================================
    # MODEL 2: YOLO-WORLD - CUSTOM EXAM OBJECTS
    # ========================================================

    if world_model is not None:

        try:
            world_results = world_model.predict(
                source=frame,
                conf=world_confidence,
                imgsz=image_size,
                max_det=40,
                verbose=False,
            )

            world_result = world_results[0]

            if world_result.boxes is not None:

                for box in world_result.boxes:

                    class_id = int(box.cls[0].item())

                    score = float(box.conf[0].item())

                    prompt = get_class_name(
                        world_result.names,
                        class_id,
                    )

                    canonical_name = (
                        WORLD_PROMPT_TO_LABEL.get(prompt)
                    )

                    if canonical_name is None:
                        continue

                    coordinates = tuple(
                        int(value)
                        for value in box.xyxy[0].tolist()
                    )

                    add_detection(
                        detections=detections,
                        class_name=canonical_name,
                        confidence=score,
                        source="YOLO-World",
                        allowed_classes=allowed_classes,
                        class_thresholds=class_thresholds,
                        box=coordinates,
                    )

        except Exception as error:
            print(
                f"YOLO-World frame detection failed: {error}"
            )

    # ========================================================
    # 9. DRAW DETECTIONS
    # ========================================================

    display_frame = frame.copy()

    for item in detections:

        x1, y1, x2, y2 = item["_box"]

        if item["Source"] == "YOLO26":
            box_color = (0, 220, 0)
        else:
            box_color = (0, 165, 255)

        cv2.rectangle(
            display_frame,
            (x1, y1),
            (x2, y2),
            box_color,
            2,
        )

        label = (
            f"{item['Object']} "
            f"{item['Confidence (%)']:.1f}%"
        )

        cv2.putText(
            display_frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            box_color,
            2,
            cv2.LINE_AA,
        )

    # Remove internal coordinates before storing detections.
    clean_detections = [
        {
            "Object": item["Object"],
            "Confidence (%)": item["Confidence (%)"],
            "Source": item["Source"],
        }
        for item in detections
    ]

    return display_frame, clean_detections


# ============================================================
# 10. STREAMLIT IMAGE REVIEW COMPATIBILITY
# ============================================================

def detect_image(
    image: Image.Image,
    confidence: float = 0.25,
):
    """
    Keep compatibility with the existing Streamlit dashboard.

    Accepts a PIL image and returns:
        RGB annotated image
        Detection list
    """

    image = image.convert("RGB")

    rgb_array = np.array(image)

    bgr_frame = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2BGR,
    )

    annotated_bgr, detections = detect_frame(
        frame=bgr_frame,
        confidence_override=confidence,
    )

    annotated_rgb = cv2.cvtColor(
        annotated_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return annotated_rgb, detections
