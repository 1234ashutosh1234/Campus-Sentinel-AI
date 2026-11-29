
from pathlib import Path
from zipfile import ZipFile
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

ZIP_FILES = [
    ROOT / "datasets/public/mobile_phone.zip.zip",
    ROOT / "datasets/public/smartwatch.zip.zip",
]


def inspect_dataset(zip_path):
    print("\n" + "=" * 65)
    print("DATASET:", zip_path.name)
    print("=" * 65)

    if not zip_path.exists():
        print("ZIP FILE NOT FOUND")
        return

    with ZipFile(zip_path, "r") as archive:
        label_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".txt")
            and "labels" in Path(name).parts
        ]

        field_counts = Counter()
        examples = []
        bbox_rows = 0
        polygon_candidates = 0
        malformed_rows = 0
        total_rows = 0

        for label_file in label_files:
            content = archive.read(label_file).decode(
                "utf-8", errors="replace"
            )

            for line_number, line in enumerate(
                content.splitlines(), start=1
            ):
                line = line.strip()

                if not line:
                    continue

                total_rows += 1
                parts = line.split()
                field_counts[len(parts)] += 1

                try:
                    class_id = int(parts[0])
                    values = [float(x) for x in parts[1:]]

                    if len(parts) == 5:
                        if all(0 <= x <= 1 for x in values):
                            bbox_rows += 1
                        else:
                            malformed_rows += 1

                    elif (
                        len(parts) > 5
                        and len(values) >= 6
                        and len(values) % 2 == 0
                        and all(0 <= x <= 1 for x in values)
                    ):
                        polygon_candidates += 1

                    else:
                        malformed_rows += 1

                except (ValueError, IndexError):
                    malformed_rows += 1

                    if len(examples) < 5:
                        examples.append(
                            (label_file, line_number, line[:250])
                        )

                if len(parts) != 5 and len(examples) < 5:
                    if not any(
                        item[0] == label_file
                        and item[1] == line_number
                        for item in examples
                    ):
                        examples.append(
                            (label_file, line_number, line[:250])
                        )

        print("\nTOTAL LABEL FILES:", len(label_files))
        print("TOTAL ANNOTATION ROWS:", total_rows)

        print("\nNUMBER OF FIELDS PER ROW:")
        for count, number in sorted(field_counts.items()):
            print(f"  {count} fields: {number} rows")

        print("\nPOSSIBLE STANDARD YOLO BOXES:", bbox_rows)
        print("POSSIBLE SEGMENTATION POLYGONS:", polygon_candidates)
        print("OTHER/MALFORMED ROWS:", malformed_rows)

        print("\nSAMPLE NON-STANDARD ANNOTATIONS:")

        for filename, line_no, sample in examples:
            print(f"\nFile: {filename}")
            print(f"Line: {line_no}")
            print(f"Content: {sample}")


if __name__ == "__main__":
    for file in ZIP_FILES:
        inspect_dataset(file)

    print("\nDIAGNOSTIC COMPLETED")
