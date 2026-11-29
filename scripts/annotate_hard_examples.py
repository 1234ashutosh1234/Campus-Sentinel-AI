
from pathlib import Path
import shutil
import cv2

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "hard_examples" / "raw"
OUTPUT = ROOT / "data" / "hard_examples" / "verified_v2"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASS_NAMES = {
    0: "mobile_phone",
    1: "smartwatch",
}

MAX_WIDTH = 1100
MAX_HEIGHT = 720

WINDOW = "Campus Sentinel AI - Manual Annotation"

items = []
index = 0

image = None
scale = 1.0
boxes = []

selected_class = 0
drawing = False
start_point = None
preview_point = None


def get_source_images():
    collected = []

    for category in ["mobile_phone", "smartwatch", "negative"]:

        folder = SOURCE / category

        if not folder.exists():
            raise FileNotFoundError(folder)

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for path in files:
            collected.append((path, category))

    return collected


def output_paths(path):
    image_path = OUTPUT / "images" / path.name
    label_path = OUTPUT / "labels" / f"{path.stem}.txt"
    return image_path, label_path


def load_annotations(path):
    _, label_path = output_paths(path)

    if not label_path.exists():
        return []

    loaded = []

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            class_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])

            if class_id not in CLASS_NAMES:
                continue

            if not all(0 <= value <= 1 for value in (cx, cy, w, h)):
                continue

            loaded.append([class_id, cx, cy, w, h])

        except ValueError:
            continue

    return loaded


def save_current():
    path, category = items[index]

    image_path, label_path = output_paths(path)

    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        shutil.copy2(path, image_path)

    lines = []

    for class_id, cx, cy, w, h in boxes:
        lines.append(
            f"{class_id} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}"
        )

    # Negative images receive an empty annotation file.
    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(
        f"Saved {path.name} | "
        f"Category: {category} | "
        f"Boxes: {len(boxes)}"
    )


def load_current():
    global image, boxes, selected_class
    global scale, drawing, start_point, preview_point

    path, category = items[index]

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot open image: {path}")

    boxes = load_annotations(path)

    if category == "mobile_phone":
        selected_class = 0
    elif category == "smartwatch":
        selected_class = 1
    else:
        selected_class = 0

    drawing = False
    start_point = None
    preview_point = None

    h, w = image.shape[:2]

    scale = min(
        MAX_WIDTH / w,
        MAX_HEIGHT / h,
        1.0
    )

    print(
        f"\nImage {index + 1}/{len(items)}: "
        f"{path.name} [{category}]"
    )


def mouse_callback(event, x, y, flags, userdata):
    global drawing, start_point, preview_point, boxes

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)
        preview_point = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        preview_point = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        preview_point = (x, y)

        x1, y1 = start_point
        x2, y2 = preview_point

        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])

        # Ignore accidental tiny clicks.
        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            return

        original_x1 = max(0, min(int(x1 / scale), image.shape[1]))
        original_y1 = max(0, min(int(y1 / scale), image.shape[0]))
        original_x2 = max(0, min(int(x2 / scale), image.shape[1]))
        original_y2 = max(0, min(int(y2 / scale), image.shape[0]))

        cx = ((original_x1 + original_x2) / 2) / image.shape[1]
        cy = ((original_y1 + original_y2) / 2) / image.shape[0]

        w = (original_x2 - original_x1) / image.shape[1]
        h = (original_y2 - original_y1) / image.shape[0]

        boxes.append([
            selected_class,
            cx, cy, w, h
        ])

        print("Added:", CLASS_NAMES[selected_class])


def render():
    display = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    for class_id, cx, cy, w, h in boxes:

        x1 = int((cx - w / 2) * image.shape[1] * scale)
        y1 = int((cy - h / 2) * image.shape[0] * scale)
        x2 = int((cx + w / 2) * image.shape[1] * scale)
        y2 = int((cy + h / 2) * image.shape[0] * scale)

        color = (0, 255, 0) if class_id == 0 else (255, 255, 0)

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            display,
            CLASS_NAMES[class_id],
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    if drawing and start_point and preview_point:
        x1, y1 = start_point
        x2, y2 = preview_point

        color = (0, 255, 0) if selected_class == 0 else (255, 255, 0)

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

    category = items[index][1]

    header = (
        f"Image {index + 1}/{len(items)} | "
        f"Category: {category} | "
        f"Boxes: {len(boxes)}"
    )

    selected = CLASS_NAMES[selected_class]

    instructions = (
        f"Selected: {selected} | "
        "1 Phone | 2 Watch | U Undo | C Clear"
    )

    footer = "Mouse drag: Draw | N: Next | P: Previous | Q: Save & Quit"

    cv2.putText(
        display, header, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
    )

    cv2.putText(
        display, instructions, (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2
    )

    cv2.putText(
        display, footer, (10, display.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1
    )

    return display


def main():
    global index, selected_class, boxes

    OUTPUT.mkdir(parents=True, exist_ok=True)

    items.extend(get_source_images())

    if not items:
        print("No source images found.")
        return

    # Restore the last annotation session where possible.
    for path, _ in items:
        _, label_path = output_paths(path)

        if not label_path.exists():
            continue

        # A saved label file indicates this image has been visited.
        pass

    print("=" * 55)
    print("CAMPUS SENTINEL AI - MANUAL ANNOTATOR")
    print("=" * 55)

    print("Images:", len(items))
    print("\n1 = Mobile phone")
    print("2 = Smartwatch")
    print("Mouse drag = Draw bounding box")
    print("U = Undo")
    print("C = Clear boxes")
    print("N = Save and next")
    print("P = Save and previous")
    print("Q = Save and quit")
    print("\nNegative images should have NO boxes.")

    load_current()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, mouse_callback)

    try:
        while True:
            cv2.imshow(WINDOW, render())

            key = cv2.waitKey(30) & 0xFF

            if key == ord("1"):
                selected_class = 0
                print("Selected mobile_phone")

            elif key == ord("2"):
                selected_class = 1
                print("Selected smartwatch")

            elif key == ord("u"):
                if boxes:
                    boxes.pop()
                    print("Last box removed.")

            elif key == ord("c"):
                boxes.clear()
                print("All boxes cleared.")

            elif key == ord("n"):
                save_current()

                if index < len(items) - 1:
                    index += 1
                    load_current()
                else:
                    print("This is the last image.")

            elif key == ord("p"):
                save_current()

                if index > 0:
                    index -= 1
                    load_current()
                else:
                    print("This is the first image.")

            elif key == ord("s"):
                save_current()

            elif key == ord("q") or key == 27:
                save_current()
                break

    finally:
        cv2.destroyAllWindows()

    print("\nANNOTATION SESSION FINISHED")
    print("Images:", OUTPUT / "images")
    print("Labels:", OUTPUT / "labels")
    print("Resume by running this script again.")


if __name__ == "__main__":
    main()
