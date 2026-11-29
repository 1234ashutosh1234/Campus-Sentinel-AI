from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locally annotate person bounding boxes in YOLO format (class 0 = person)."
    )
    parser.add_argument(
        "--images", default="datasets/person_eval/images/test",
        help="Image folder (default: datasets/person_eval/images/test)",
    )
    parser.add_argument(
        "--labels", default="datasets/person_eval/labels/test",
        help="YOLO label output folder (default: datasets/person_eval/labels/test)",
    )
    parser.add_argument("--max-width", type=int, default=1100)
    parser.add_argument("--max-height", type=int, default=760)
    return parser.parse_args()


class PersonLabeler:
    def __init__(self, image_path: Path, label_path: Path, max_width: int, max_height: int):
        self.image_path = image_path
        self.label_path = label_path
        self.image = cv2.imread(str(image_path))
        if self.image is None:
            raise ValueError(f"Could not read image: {image_path}")
        self.height, self.width = self.image.shape[:2]
        scale = min(max_width / self.width, max_height / self.height, 1.0)
        self.preview_w = max(1, int(round(self.width * scale)))
        self.preview_h = max(1, int(round(self.height * scale)))
        self.scale_x = self.width / self.preview_w
        self.scale_y = self.height / self.preview_h
        self.boxes: list[tuple[int, int, int, int]] = []
        self.drag_start: tuple[int, int] | None = None
        self.drag_end: tuple[int, int] | None = None
        self.window = "Campus Sentinel - Person Labeler"
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.label_path.exists():
            return
        try:
            for line in self.label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, bw, bh = map(float, parts)
                if int(cls) != 0:
                    continue
                x1 = int((xc - bw / 2) * self.width)
                y1 = int((yc - bh / 2) * self.height)
                x2 = int((xc + bw / 2) * self.width)
                y2 = int((yc + bh / 2) * self.height)
                self.boxes.append(self._clamp_box((x1, y1, x2, y2)))
        except (OSError, ValueError):
            print(f"Warning: couldn't parse existing label file: {self.label_path}")

    def _clamp_box(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        x1, x2 = sorted((max(0, min(self.width - 1, x1)), max(0, min(self.width - 1, x2))))
        y1, y2 = sorted((max(0, min(self.height - 1, y1)), max(0, min(self.height - 1, y2))))
        return x1, y1, x2, y2

    def _preview_point(self, x: int, y: int) -> tuple[int, int]:
        ox = int(round(x * self.scale_x))
        oy = int(round(y * self.scale_y))
        return max(0, min(self.width - 1, ox)), max(0, min(self.height - 1, oy))

    def mouse(self, event: int, x: int, y: int, flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.drag_end = (x, y)
            x1, y1 = self._preview_point(*self.drag_start)
            x2, y2 = self._preview_point(*self.drag_end)
            box = self._clamp_box((x1, y1, x2, y2))
            if abs(box[2] - box[0]) >= 4 and abs(box[3] - box[1]) >= 4:
                self.boxes.append(box)
            self.drag_start = None
            self.drag_end = None

    def render(self) -> None:
        preview = cv2.resize(self.image, (self.preview_w, self.preview_h), interpolation=cv2.INTER_AREA)
        for idx, (x1, y1, x2, y2) in enumerate(self.boxes, start=1):
            p1 = (int(x1 / self.scale_x), int(y1 / self.scale_y))
            p2 = (int(x2 / self.scale_x), int(y2 / self.scale_y))
            cv2.rectangle(preview, p1, p2, (40, 220, 40), 2)
            cv2.putText(preview, f"person {idx}", (p1[0], max(20, p1[1] - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 40), 2, cv2.LINE_AA)
        if self.drag_start is not None and self.drag_end is not None:
            cv2.rectangle(preview, self.drag_start, self.drag_end, (0, 210, 255), 2)
        return preview

    def save(self, empty: bool = False) -> None:
        self.label_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        if not empty:
            for x1, y1, x2, y2 in self.boxes:
                bw = (x2 - x1) / self.width
                bh = (y2 - y1) / self.height
                xc = (x1 + x2) / (2 * self.width)
                yc = (y1 + y2) / (2 * self.height)
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        self.label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    args = parse_args()
    image_dir = Path(args.images).resolve()
    label_dir = Path(args.labels).resolve()
    if not image_dir.exists():
        print(f"Image folder not found: {image_dir}")
        return 2
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images found in: {image_dir}")
        return 2

    print("PERSON ANNOTATION - LOCAL ONLY")
    print("Draw one rectangle around EVERY visible person in each image.")
    print("Keys: S=save labels and next | E=confirm empty scene | U=undo | R=clear boxes | N=skip | Q=quit")
    print("YOLO output uses class 0 = person. Do not mark an image empty if a person is visible.")
    label_dir.mkdir(parents=True, exist_ok=True)
    saved = skipped = 0
    cv2.namedWindow("Campus Sentinel - Person Labeler", cv2.WINDOW_NORMAL)

    for index, image_path in enumerate(images, start=1):
        label_path = label_dir / f"{image_path.stem}.txt"
        try:
            annotator = PersonLabeler(image_path, label_path, args.max_width, args.max_height)
        except ValueError as exc:
            print(exc)
            skipped += 1
            continue
        cv2.setMouseCallback(annotator.window, annotator.mouse)
        while True:
            frame = annotator.render()
            header = f"Image {index}/{len(images)}: {image_path.name} | boxes: {len(annotator.boxes)}"
            cv2.putText(frame, header, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(annotator.window, frame)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord('q'), 27):
                cv2.destroyAllWindows()
                print("Stopped by user.")
                print(f"Saved/confirmed labels: {saved}; skipped: {skipped}")
                return 0
            if key == ord('u'):
                if annotator.boxes:
                    annotator.boxes.pop()
            elif key == ord('r'):
                annotator.boxes.clear()
            elif key == ord('n'):
                skipped += 1
                break
            elif key == ord('e'):
                if annotator.boxes:
                    print("This image already has boxes. Press R to clear them before marking it empty.")
                    continue
                annotator.save(empty=True)
                saved += 1
                print(f"Saved EMPTY-scene label: {label_path}")
                break
            elif key == ord('s'):
                if not annotator.boxes:
                    print("No boxes drawn. If this is genuinely an empty scene, press E; otherwise draw people first.")
                    continue
                annotator.save(empty=False)
                saved += 1
                print(f"Saved {len(annotator.boxes)} person box(es): {label_path}")
                break

    cv2.destroyAllWindows()
    print("Annotation complete.")
    print(f"Saved/confirmed labels: {saved}; skipped: {skipped}")
    print(f"Label folder: {label_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
        print("\nCancelled.")
        raise SystemExit(130)
