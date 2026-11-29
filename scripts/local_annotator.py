
import cv2
import shutil
from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "exam_items" / "raw"

OUTPUT_DIR = ROOT / "data" / "exam_items_manual"

IMAGE_DIR = OUTPUT_DIR / "images"
LABEL_DIR = OUTPUT_DIR / "labels"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ==================================================
# 2. FOUR OBJECT CLASSES
# ==================================================

CLASSES = {
    0: "mobile phone",
    1: "smartwatch",
    2: "traditional wristwatch",
    3: "fitness tracker",
}

# Default class based on the source folder.
# Mixed and negative scenes require manual selection.

FOLDER_CLASSES = {
    "mobile_phone": 0,
    "smartwatch": 1,
    "traditional_wristwatch": 2,
    "fitness_tracker": 3,
}


# ==================================================
# 3. COLLECT IMAGES
# ==================================================

def collect_images():
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw image folder not found: {RAW_DIR}"
        )

    images = sorted(
        path for path in RAW_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    return images


# ==================================================
# 4. LOCAL ANNOTATION WINDOW
# ==================================================

def annotate_image(image_path, index, total):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        return "skip", []

    height, width = image.shape[:2]

    # Resize for the display, but keep original coordinates
    # for saving annotation labels.
    scale = min(
        1.0,
        1100 / width,
        700 / height,
    )

    display_width = max(1, int(width * scale))
    display_height = max(1, int(height * scale))

    state = {
        "boxes": [],
        "selected_class": FOLDER_CLASSES.get(
            image_path.parent.name.lower()
        ),
        "drawing": False,
        "start": None,
        "current": None,
    }

    def mouse_callback(event, x, y, flags, parameter):

        x = max(0, min(x, display_width - 1))
        y = max(0, min(y, display_height - 1))

        if event == cv2.EVENT_LBUTTONDOWN:

            state["drawing"] = True
            state["start"] = (x, y)
            state["current"] = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:

            if state["drawing"]:
                state["current"] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:

            if not state["drawing"]:
                return

            state["drawing"] = False
            state["current"] = (x, y)

            sx, sy = state["start"]

            x1 = int(min(sx, x) / scale)
            y1 = int(min(sy, y) / scale)
            x2 = int(max(sx, x) / scale)
            y2 = int(max(sy, y) / scale)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            if (
                x2 - x1 >= 5
                and y2 - y1 >= 5
                and state["selected_class"] is not None
            ):
                state["boxes"].append({
                    "class_id": state["selected_class"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                })

            else:
                print(
                    "Select a class and draw a larger box."
                )

    window_name = "Campus Sentinel - Local Annotation"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    cv2.setMouseCallback(
        window_name,
        mouse_callback,
    )

    print("\nImage:", image_path.name)

    while True:

        display = cv2.resize(
            image,
            (display_width, display_height),
        )

        # Draw saved bounding boxes.
        for box in state["boxes"]:

            class_id = box["class_id"]
            name = CLASSES[class_id]

            x1 = int(box["x1"] * scale)
            y1 = int(box["y1"] * scale)
            x2 = int(box["x2"] * scale)
            y2 = int(box["y2"] * scale)

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                name,
                (x1, max(y1 - 7, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        # Draw the box currently being dragged.
        if state["drawing"] and state["current"]:

            cv2.rectangle(
                display,
                state["start"],
                state["current"],
                (0, 255, 255),
                2,
            )

        selected = state["selected_class"]

        selected_name = (
            CLASSES[selected]
            if selected is not None
            else "NONE - PRESS 1, 2, 3 OR 4"
        )

        instructions = (
            f"Image {index}/{total} | "
            f"Class: {selected_name}"
        )

        cv2.rectangle(
            display,
            (0, 0),
            (display_width, 65),
            (35, 35, 35),
            -1,
        )

        cv2.putText(
            display,
            instructions,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
        )

        help_text = (
            "1 Phone | 2 Smartwatch | 3 Traditional | "
            "4 Fitness | S Save | U Undo | C Clear | "
            "N Skip | Q Quit"
        )

        cv2.putText(
            display,
            help_text,
            (10, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 255, 255),
            1,
        )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(20) & 0xFF

        # Select classes.
        if key == ord("1"):
            state["selected_class"] = 0

        elif key == ord("2"):
            state["selected_class"] = 1

        elif key == ord("3"):
            state["selected_class"] = 2

        elif key == ord("4"):
            state["selected_class"] = 3

        # Undo latest box.
        elif key == ord("u"):
            if state["boxes"]:
                state["boxes"].pop()
                print("Last box removed.")

        # Clear all boxes on current image.
        elif key == ord("c"):
            state["boxes"].clear()
            print("All boxes cleared.")

        # Save image and labels.
        elif key == ord("s"):

            cv2.destroyWindow(window_name)

            return "save", state["boxes"]

        # Skip current image without saving.
        elif key == ord("n"):

            cv2.destroyWindow(window_name)

            return "skip", []

        # Stop the annotation session.
        elif key == ord("q"):

            cv2.destroyWindow(window_name)

            return "quit", []


# ==================================================
# 5. SAVE YOLO DETECTION LABELS
# ==================================================

def save_annotation(image_path, boxes):

    relative_path = image_path.relative_to(RAW_DIR)

    # Include source-folder name to avoid filename collisions.
    output_name = "__".join(
        relative_path.with_suffix("").parts
    )

    output_image = IMAGE_DIR / (
        output_name + image_path.suffix.lower()
    )

    output_label = LABEL_DIR / (
        output_name + ".txt"
    )

    shutil.copy2(
        image_path,
        output_image,
    )

    height_width_image = cv2.imread(
        str(image_path)
    )

    if height_width_image is None:
        raise ValueError(
            f"Cannot read source image: {image_path}"
        )

    height, width = height_width_image.shape[:2]

    lines = []

    for box in boxes:

        class_id = box["class_id"]

        x1 = box["x1"]
        y1 = box["y1"]
        x2 = box["x2"]
        y2 = box["y2"]

        # YOLO normalized centre-based format.
        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height

        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height

        lines.append(
            f"{class_id} "
            f"{center_x:.6f} "
            f"{center_y:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

    # Empty files are valid for negative/background images.
    output_label.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )

    print(
        f"Saved: {output_image.name} | "
        f"Objects: {len(boxes)}"
    )


# ==================================================
# 6. MAIN PROGRAM
# ==================================================

def main():

    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the exact class mapping.
    (OUTPUT_DIR / "classes.txt").write_text(
        "\n".join(
            f"{class_id}: {name}"
            for class_id, name in CLASSES.items()
        ),
        encoding="utf-8",
    )

    images = collect_images()

    if not images:
        print("No training images found.")
        return

    # Avoid processing images already saved.
    pending_images = []

    for image_path in images:

        relative_path = image_path.relative_to(RAW_DIR)

        output_name = "__".join(
            relative_path.with_suffix("").parts
        )

        label_path = LABEL_DIR / (
            output_name + ".txt"
        )

        if not label_path.exists():
            pending_images.append(image_path)

    if not pending_images:
        print("All source images have already been annotated.")
        return

    print("\nCAMPUS SENTINEL LOCAL ANNOTATOR")
    print("=" * 50)
    print("Total images:", len(pending_images))
    print("\nClass shortcuts:")

    for class_id, name in CLASSES.items():
        print(f"{class_id + 1}: {name}")

    print("\nMouse: Draw a box around the device.")
    print("S: Save and next image")
    print("U: Undo last box")
    print("C: Clear all boxes")
    print("N: Skip image")
    print("Q: Quit")

    saved = 0
    skipped = 0

    total = len(pending_images)

    for index, image_path in enumerate(
        pending_images,
        start=1,
    ):

        action, boxes = annotate_image(
            image_path,
            index,
            total,
        )

        if action == "quit":
            break

        elif action == "skip":
            skipped += 1
            continue

        elif action == "save":
            save_annotation(
                image_path,
                boxes,
            )
            saved += 1

    print("\nANNOTATION SESSION FINISHED")
    print("Images saved:", saved)
    print("Images skipped:", skipped)
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
