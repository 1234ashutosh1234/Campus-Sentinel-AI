
from pathlib import Path
import csv
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datasets" / "custom_exam_detector_v2" / "data.yaml"
)

OUTPUT = (
    ROOT / "runs" / "campus_sentinel" / "model_comparison"
)

MODELS = {
    "Version_1": (
        ROOT / "runs" / "campus_sentinel"
        / "phone_watch_v1" / "weights" / "best.pt"
    ),
    "Version_2": (
        ROOT / "runs" / "campus_sentinel"
        / "phone_watch_v2" / "weights" / "best.pt"
    ),
}


def main():
    print("=" * 60)
    print("CAMPUS SENTINEL AI")
    print("VERSION 1 vs VERSION 2 - TEST COMPARISON")
    print("=" * 60)

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    results_table = []

    for version, model_path in MODELS.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"{version} model not found: {model_path}"
            )

        print("\n" + "-" * 50)
        print("Evaluating:", version)
        print("Weights:", model_path)
        print("-" * 50)

        model = YOLO(str(model_path))

        metrics = model.val(
            data=str(DATASET),
            split="test",
            imgsz=512,
            batch=4,
            device="cpu",
            workers=0,
            plots=True,
            project=str(OUTPUT),
            name=version,
            exist_ok=True,
            verbose=True,
        )

        row = {
            "Model": version,
            "Precision": round(float(metrics.box.mp), 4),
            "Recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
        }

        results_table.append(row)

        print("\n", version, "TEST RESULTS")

        for key, value in row.items():
            if key != "Model":
                print(f"{key}: {value:.4f}")

    # Save comparison report.
    report_path = OUTPUT / "comparison.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Model",
                "Precision",
                "Recall",
                "mAP50",
                "mAP50_95",
            ],
        )

        writer.writeheader()
        writer.writerows(results_table)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    for row in results_table:
        print(
            f"{row['Model']}: "
            f"P={row['Precision']:.4f}, "
            f"R={row['Recall']:.4f}, "
            f"mAP50={row['mAP50']:.4f}, "
            f"mAP50-95={row['mAP50_95']:.4f}"
        )

    print("\nComparison report:", report_path)
    print("\nTEST COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
