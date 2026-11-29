
from pathlib import Path
import cv2
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data" / "hard_examples" / "raw"

CATEGORIES = {
    ord("p"): "mobile_phone",
    ord("w"): "smartwatch",
    ord("n"): "negative",
}


def open_camera():
    for name, backend in [
        ("MSMF", cv2.CAP_MSMF),
        ("DSHOW", cv2.CAP_DSHOW),
    ]:
        print(f"Trying camera using {name}...")

        camera = cv2.VideoCapture(0, backend)

        if not camera.isOpened():
            camera.release()
            continue

        for _ in range(5):
            try:
                success, frame = camera.read()

                if (
                    success
                    and frame is not None
                    and frame.size > 0
                ):
                    print("Camera ready:", name)
                    return camera

            except cv2.error:
                pass

        camera.release()

    raise RuntimeError("Could not open webcam.")


def main():
    print("=" * 55)
    print("CAMPUS SENTINEL AI")
    print("HARD EXAMPLE IMAGE COLLECTION")
    print("=" * 55)

    for category in CATEGORIES.values():
        (OUTPUT / category).mkdir(
            parents=True,
            exist_ok=True
        )

    counts = Counter()

    for category in CATEGORIES.values():
        counts[category] = len(
            list((OUTPUT / category).glob("*.jpg"))
        )

    camera = open_camera()

    print("\nKEYBOARD CONTROLS:")
    print("P = Save mobile phone image")
    print("W = Save smartwatch image")
    print("N = Save negative example")
    print("Q = Exit")

    print("\nKeep one object category in view at a time.")

    try:
        while True:
            success, frame = camera.read()

            if (
                not success
                or frame is None
                or frame.size == 0
            ):
                print("Camera frame unavailable.")
                break

            display = frame.copy()

            cv2.putText(
                display,
                "CAMPUS SENTINEL - DATA COLLECTION",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                f"P: Phone ({counts['mobile_phone']})",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                f"W: Smartwatch ({counts['smartwatch']})",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )

            cv2.putText(
                display,
                f"N: Negative ({counts['negative']})",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2,
            )

            cv2.putText(
                display,
                "Q: Exit",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            cv2.imshow(
                "Campus Sentinel - Collect Training Images",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in CATEGORIES:
                category = CATEGORIES[key]

                counts[category] += 1

                filename = (
                    f"{category}_{counts[category]:04d}.jpg"
                )

                destination = OUTPUT / category / filename

                if cv2.imwrite(str(destination), frame):
                    print(
                        f"Saved {category}: {filename}"
                    )
                else:
                    counts[category] -= 1
                    print("Could not save image.")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nCOLLECTION SUMMARY")

    for category, count in counts.items():
        print(f"{category}: {count} images")

    print("\nSaved in:", OUTPUT)


if __name__ == "__main__":
    main()
