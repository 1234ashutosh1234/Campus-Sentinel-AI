
from pathlib import Path
from shutil import copy2
from PIL import Image
import csv

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "hard_examples" / "raw"
OUTPUT = ROOT / "data" / "hard_examples" / "roboflow_upload_v1"
MANIFEST = ROOT / "data" / "hard_examples" / "upload_manifest.csv"

CATEGORIES = {
    "mobile_phone": "phone",
    "smartwatch": "watch",
    "negative": "negative",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = []
    counts = {}

    print("=" * 55)
    print("CAMPUS SENTINEL AI")
    print("HARD EXAMPLE UPLOAD PREPARATION")
    print("=" * 55)

    for category, prefix in CATEGORIES.items():

        source_folder = SOURCE / category

        if not source_folder.exists():
            raise FileNotFoundError(
                f"Source folder missing: {source_folder}"
            )

        images = sorted(
            path for path in source_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        )

        counts[category] = 0

        for index, image_path in enumerate(images, start=1):

            try:
                with Image.open(image_path) as image:
                    image.verify()

                new_name = (
                    f"{prefix}_{index:04d}"
                    f"{image_path.suffix.lower()}"
                )

                destination = OUTPUT / new_name

                copy2(image_path, destination)

                rows.append({
                    "filename": new_name,
                    "source_category": category,
                    "source_file": str(image_path),
                })

                counts[category] += 1

            except Exception as error:
                print(f"Skipped {image_path.name}: {error}")

    with MANIFEST.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "source_category",
                "source_file",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nUPLOAD SUMMARY")

    for category, count in counts.items():
        print(f"{category}: {count} images")

    print("Total:", sum(counts.values()))
    print("\nUpload folder:", OUTPUT)
    print("Manifest:", MANIFEST)
    print("\nPreparation completed.")


if __name__ == "__main__":
    main()
