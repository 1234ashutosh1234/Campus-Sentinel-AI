
from pathlib import Path
from datetime import datetime

import cv2


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "exam_items" / "raw"

CATEGORIES = {
    "1": "mobile_phone",
    "2": "smartwatch",
    "3": "traditional_wristwatch",
    "4": "fitness_tracker",
    "5": "negative_scene",
    "6": "mixed_scene",
}


def main():
    print("\nCampus Sentinel - Training Image Collector\n")

    for key, category in CATEGORIES.items():
        print(f"{key}. {category}")

    choice = input("\nChoose the category to collect: ").strip()

    if choice not in CATEGORIES:
        print("Invalid selection.")
        return

    category = CATEGORIES[choice]
    output_dir = RAW_DIR / category
    output_dir.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open camera 0.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    count = 0

    print(f"\nSaving images in:\n{output_dir}")
    print("S = save current frame")
    print("Q = quit")
    print("Change the object's angle or position between captures.")

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("Could not read a frame.")
                break

            display = frame.copy()

            cv2.putText(
                display,
                f"Category: {category}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                "S: Save image | Q: Quit",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

            cv2.imshow(
                "Campus Sentinel - Image Collection",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                filename = (
                    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    + ".jpg"
                )

                output_path = output_dir / filename

                if cv2.imwrite(str(output_path), frame):
                    count += 1
                    print(f"Saved image {count}: {filename}")
                else:
                    print("ERROR: Could not save image.")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"\nCollection finished. Saved {count} images.")
    print(f"Folder: {output_dir}")


if __name__ == "__main__":
    main()
