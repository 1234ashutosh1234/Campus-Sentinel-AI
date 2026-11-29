
from pathlib import Path
from zipfile import ZipFile
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ZIP_FILES = [
    PROJECT_ROOT / "datasets" / "public" / "mobile_phone.zip.zip",
    PROJECT_ROOT / "datasets" / "public" / "smartwatch.zip.zip",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_class_names(data):
    names = data.get("names", {})

    if isinstance(names, list):
        return {i: str(name) for i, name in enumerate(names)}

    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}

    return {}


def inspect_zip(zip_path):
    print("\n" + "=" * 65)
    print("DATASET:", zip_path.name)
    print("=" * 65)

    if not zip_path.exists():
        print("ERROR: ZIP file not found:", zip_path)
        return

    try:
        with ZipFile(zip_path, "r") as archive:
            files = [
                name for name in archive.namelist()
                if not name.endswith("/")
            ]

            yaml_files = [
                name for name in files
                if Path(name).name.lower() in ("data.yaml", "data.yml")
            ]

            if not yaml_files:
                print("ERROR: No data.yaml found inside ZIP.")
                return

            yaml_name = yaml_files[0]

            with archive.open(yaml_name) as file:
                config = yaml.safe_load(file)

            print("\nYAML FILE:", yaml_name)
            print("CLASS NAMES:")

            class_names = get_class_names(config)

            for class_id, name in sorted(class_names.items()):
                print(f"  {class_id}: {name}")

            print("\nIMAGE AND LABEL COUNTS:")

            for split in ("train", "valid", "val", "test"):
                image_count = sum(
                    1 for name in files
                    if Path(name).suffix.lower() in IMAGE_EXTENSIONS
                    and split in Path(name).parts
                    and "images" in Path(name).parts
                )

                label_count = sum(
                    1 for name in files
                    if Path(name).suffix.lower() == ".txt"
                    and split in Path(name).parts
                    and "labels" in Path(name).parts
                )

                if image_count or label_count:
                    print(
                        f"  {split}: "
                        f"{image_count} images, "
                        f"{label_count} label files"
                    )

            print("\nANNOTATION CHECK:")

            label_files = [
                name for name in files
                if Path(name).suffix.lower() == ".txt"
                and "labels" in Path(name).parts
            ]

            total_objects = 0
            invalid_lines = 0
            class_counts = {class_id: 0 for class_id in class_names}

            for label_name in label_files:
                content = archive.read(label_name).decode(
                    "utf-8", errors="replace"
                )

                for line in content.splitlines():
                    line = line.strip()

                    if not line:
                        continue

                    parts = line.split()

                    if len(parts) != 5:
                        invalid_lines += 1
                        continue

                    try:
                        class_id = int(parts[0])
                        coordinates = [float(x) for x in parts[1:]]

                        if class_id not in class_names:
                            invalid_lines += 1
                            continue

                        if not all(0 <= x <= 1 for x in coordinates):
                            invalid_lines += 1
                            continue

                        class_counts[class_id] += 1
                        total_objects += 1

                    except ValueError:
                        invalid_lines += 1

            for class_id, count in class_counts.items():
                print(f"  {class_names[class_id]}: {count} objects")

            print("Total objects:", total_objects)
            print("Invalid annotation lines:", invalid_lines)

    except Exception as error:
        print("ERROR:", error)


if __name__ == "__main__":
    for zip_file in ZIP_FILES:
        inspect_zip(zip_file)

    print("\nDATASET INSPECTION FINISHED")
