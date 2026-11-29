
from pathlib import Path
from shutil import copy2
from PIL import Image
from ultralytics import YOLO
import yaml

ROOT = Path(__file__).resolve().parents[1]

VERIFIED = ROOT / "data" / "hard_examples" / "verified_v2"
RAW_NEGATIVE = ROOT / "data" / "hard_examples" / "raw" / "negative"

OUTPUT = ROOT / "data" / "hard_examples" / "v1_unseen_eval"

MODEL_PATH = (
    ROOT / "runs" / "campus_sentinel"
    / "phone_watch_v1" / "weights" / "best.pt"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("VERSION 1 - REAL WEBCAM EVALUATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not VERIFIED.exists():
        raise FileNotFoundError(VERIFIED)

    if not RAW_NEGATIVE.exists():
        raise FileNotFoundError(RAW_NEGATIVE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Evaluation dataset already exists: {OUTPUT}\n"
            "Do not overwrite it automatically."
        )

    images_dir = VERIFIED / "images"
    labels_dir = VERIFIED / "labels"

    test_images = OUTPUT / "test" / "images"
    test_labels = OUTPUT / "test" / "labels"

    test_images.mkdir(parents=True, exist_ok=True)
    test_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    positives = 0
    negatives = 0

    print("\nCopying reviewed webcam images...")

    for image_path in sorted(images_dir.iterdir()):
        if (
            not image_path.is_file()
            or image_path.suffix.lower() not in EXTENSIONS
        ):
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        # Verify every image is readable.
        with Image.open(image_path) as image:
            image.verify()

        # Preserve verified image and annotations.
        copy2(
            image_path,
            test_images / image_path.name
        )

        copy2(
            label_path,
            test_labels / label_path.name
        )

        label_lines = [
            line for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if label_lines:
            positives += 1
        else:
            negatives += 1

        copied += 1

    print("Reviewed images copied:", copied)

    print("\nAdding ten additional negative images...")

    for number in range(27, 37):
        filename = f"negative_{number:04d}.jpg"
        source = RAW_NEGATIVE / filename

        if not source.exists():
            raise FileNotFoundError(source)

        with Image.open(source) as image:
            image.verify()

        target_name = f"extra_{filename}"

        copy2(
            source,
            test_images / target_name
        )

        # No target object exists in these negative images.
        (test_labels / f"{Path(target_name).stem}.txt").write_text(
            "",
            encoding="utf-8"
        )

        negatives += 1
        copied += 1

    # Test-only data configuration.
    config = {
        "path": OUTPUT.as_posix(),
        "train": "test/images",
        "val": "test/images",
        "test": "test/images",
        "names": {
            0: "mobile_phone",
            1: "smartwatch",
        },
    }

    yaml_path = OUTPUT / "data.yaml"

    with yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    print("\nDATASET PREPARATION COMPLETE")
    print("Total images:", copied)
    print("Positive annotated images:", positives)
    print("Negative images:", negatives)
    print("Dataset:", OUTPUT)

    print("\nLoading Version 1...")
    model = YOLO(str(MODEL_PATH))

    print("\nEvaluating on webcam images...")
    results = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,
        plots=True,
        project=str(ROOT / "runs" / "campus_sentinel"),
        name="v1_webcam_evaluation",
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("VERSION 1 - WEBCAM TEST RESULTS")
    print("=" * 60)

    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall:    {results.box.mr:.4f}")
    print(f"mAP50:     {results.box.map50:.4f}")
    print(f"mAP50-95:  {results.box.map:.4f}")

    print("\nResults:")
    print(
        ROOT / "runs" / "campus_sentinel"
        / "v1_webcam_evaluation"
    )

    print("\nWEBCAM EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
