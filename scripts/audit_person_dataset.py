"""Audit a one-class YOLO person dataset before training/evaluation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_yaml(yaml_path: Path) -> tuple[dict, Path]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    root_value = cfg.get("path", ".")
    root = Path(root_value)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    return cfg, root


def audit_label(label_path: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    if not label_path.exists():
        return 0, [f"missing label file: {label_path}"]
    text = label_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return 0, []  # Valid empty-scene negative.
    count = 0
    for line_number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path}:{line_number}: expected 5 YOLO fields, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"{label_path}:{line_number}: non-numeric label value")
            continue
        if cls != 0:
            errors.append(f"{label_path}:{line_number}: class id must be 0 (person), got {cls}")
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            errors.append(f"{label_path}:{line_number}: coordinates must be normalised 0..1 and width/height > 0")
            continue
        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            errors.append(f"{label_path}:{line_number}: bounding box extends outside image")
            continue
        count += 1
    return count, errors


def run_audit(yaml_path: Path, allow_incomplete: bool = False) -> tuple[bool, dict]:
    cfg, root = read_yaml(yaml_path)
    names = cfg.get("names")
    if isinstance(names, dict):
        name_values = [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    elif isinstance(names, list):
        name_values = [str(x) for x in names]
    else:
        name_values = []
    if name_values != ["person"]:
        raise ValueError(f"Expected exactly one class named person (id 0); found {name_values!r}")

    all_errors: list[str] = []
    split_stats: dict[str, dict] = {}
    hashes: dict[str, tuple[str, Path]] = {}
    manifest_path = root / "capture_manifest.csv"
    session_splits: dict[str, set[str]] = defaultdict(set)
    manifest_paths: set[str] = set()
    if manifest_path.exists():
        with manifest_path.open("r", newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rel = row.get("filename", "").replace("\\", "/")
                manifest_paths.add(rel)
                if row.get("session_id") and row.get("split"):
                    session_splits[row["session_id"]].add(row["split"])
        for sid, splits in session_splits.items():
            if len(splits) > 1:
                all_errors.append(f"recording session {sid!r} appears in multiple splits: {sorted(splits)}")

    for split in ("train", "val", "test"):
        split_entry = cfg.get(split)
        if not split_entry:
            if not allow_incomplete:
                all_errors.append(f"dataset YAML has no '{split}' path")
            split_stats[split] = {"images": 0, "persons": 0, "empty_negatives": 0, "sessions": 0}
            continue
        split_images_dir = Path(split_entry)
        if not split_images_dir.is_absolute():
            split_images_dir = (root / split_images_dir).resolve()
        files = image_files(split_images_dir) if split_images_dir.exists() else []
        if not files and not allow_incomplete:
            all_errors.append(f"no images found for split '{split}' at {split_images_dir}")
        total_persons = 0
        empty_negatives = 0
        split_sessions: set[str] = set()
        for image_path in files:
            try:
                rel = image_path.relative_to(root).as_posix()
            except ValueError:
                rel = image_path.name
            label_path = root / "labels" / split / f"{image_path.stem}.txt"
            person_count, label_errors = audit_label(label_path)
            all_errors.extend(label_errors)
            total_persons += person_count
            if label_path.exists() and label_path.read_text(encoding="utf-8-sig").strip() == "":
                empty_negatives += 1
            digest = sha256(image_path)
            prior = hashes.get(digest)
            if prior and prior[0] != split:
                all_errors.append(f"exact duplicate image crosses splits: {prior[1]} and {image_path}")
            hashes[digest] = (split, image_path)
            if rel in manifest_paths:
                # Session count calculated from manifest below.
                pass
        for sid, splits in session_splits.items():
            if split in splits:
                split_sessions.add(sid)
        split_stats[split] = {
            "images": len(files), "persons": total_persons,
            "empty_negatives": empty_negatives, "sessions": len(split_sessions),
        }

    if not manifest_path.exists():
        all_errors.append("capture_manifest.csv not found; session-level leakage could not be checked")
    report = {"dataset_root": str(root), "splits": split_stats, "errors": all_errors}
    return not all_errors, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit YOLO person labels, splits, duplicates and sessions.")
    parser.add_argument("--data", type=Path, default=Path("datasets/person_eval/person_eval.yaml"))
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow not-yet-created splits during data collection.")
    args = parser.parse_args()
    yaml_path = args.data.resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    ok, report = run_audit(yaml_path, allow_incomplete=args.allow_incomplete)
    print("=" * 64)
    print("CAMPUS SENTINEL - PERSON DATASET AUDIT")
    print("=" * 64)
    print("Dataset:", report["dataset_root"])
    for split, stats in report["splits"].items():
        print(f"{split:5} | images={stats['images']:4} | person_boxes={stats['persons']:4} | empty_negatives={stats['empty_negatives']:3} | sessions={stats['sessions']:3}")
    if report["errors"]:
        print("\nAUDIT ISSUES:")
        for err in report["errors"][:100]:
            print(" -", err)
        print(f"Total issues: {len(report['errors'])}")
    else:
        print("\nAUDIT PASSED: YOLO labels and split checks are valid.")
    print("Note: an audit pass checks file/label structure, not annotation correctness.")
    return 0 if ok else 2

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
