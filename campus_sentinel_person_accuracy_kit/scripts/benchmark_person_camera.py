"""Measure webcam throughput and YOLO inference latency for a person model."""
from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark live person detection speed; not an accuracy test.")
    parser.add_argument("--model", type=Path, default=Path("yolo26n.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=["msmf", "dshow", "default"], default="msmf")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--interval-ms", type=int, default=200)
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("runs/campus_sentinel/person_detector_eval/camera_benchmark.json"))
    args = parser.parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if args.imgsz < 160 or not 0.0 < args.conf < 1.0 or args.interval_ms < 0 or args.seconds < 5:
        raise ValueError("Invalid imgsz/conf/interval/seconds values")

    backend = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "default": None}[args.backend]
    cap = cv2.VideoCapture(args.camera) if backend is None else cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera index {args.camera} using {args.backend}")
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    except Exception:
        pass

    print("Loading model:", model_path)
    model = YOLO(str(model_path))
    latencies: list[float] = []
    frames = 0
    inference_runs = 0
    frames_with_person = 0
    last_boxes = []
    last_infer = 0.0
    start = time.perf_counter()
    deadline = start + args.seconds
    window = "Campus Sentinel - Person Camera Benchmark"
    print("Press Q or ESC to stop early. Test is speed measurement only, not accuracy.")

    try:
        while time.perf_counter() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera frame read failed; stopping.")
                break
            frames += 1
            now = time.perf_counter()
            if (now - last_infer) * 1000 >= args.interval_ms:
                infer_start = time.perf_counter()
                result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=[0], device=args.device, verbose=False)[0]
                latency_ms = (time.perf_counter() - infer_start) * 1000
                latencies.append(latency_ms)
                inference_runs += 1
                last_infer = time.perf_counter()
                last_boxes = []
                if result.boxes is not None:
                    for box in result.boxes:
                        xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                        confidence = float(box.conf[0].item())
                        last_boxes.append((xyxy, confidence))
                if last_boxes:
                    frames_with_person += 1

            display = frame.copy()
            for (x1, y1, x2, y2), confidence in last_boxes:
                cv2.rectangle(display, (x1, y1), (x2, y2), (40, 220, 40), 2)
                cv2.putText(display, f"PERSON {confidence:.2f} | NOT ID MATCH", (max(5, x1), max(24, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2, cv2.LINE_AA)
            elapsed = max(time.perf_counter() - start, 1e-6)
            stream_fps = frames / elapsed
            infer_fps = inference_runs / elapsed
            cv2.putText(display, f"Stream {stream_fps:.1f} FPS | Inference {infer_fps:.1f}/s", (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(display, f"YOLO {args.imgsz}px | conf {args.conf:.2f} | latency {latencies[-1]:.0f} ms" if latencies else "Starting inference...",
                        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - start, 1e-6)
    payload = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(model_path), "camera_index": args.camera, "backend": args.backend,
        "device": args.device, "imgsz": args.imgsz, "confidence_threshold": args.conf,
        "inference_interval_ms": args.interval_ms, "elapsed_seconds": round(elapsed, 3),
        "camera_frames": frames, "stream_fps": round(frames / elapsed, 3),
        "inference_runs": inference_runs, "inference_updates_per_second": round(inference_runs / elapsed, 3),
        "average_inference_ms": round(float(np.mean(latencies)), 3) if latencies else None,
        "p50_inference_ms": round(percentile(latencies, 50), 3) if latencies else None,
        "p95_inference_ms": round(percentile(latencies, 95), 3) if latencies else None,
        "inference_cycles_with_person": frames_with_person,
        "warning": "Speed benchmark only. Detection counts are not precision, recall or accuracy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nCAMERA BENCHMARK SUMMARY")
    for key in ("stream_fps", "inference_updates_per_second", "average_inference_ms", "p50_inference_ms", "p95_inference_ms", "inference_cycles_with_person"):
        print(f"{key}: {payload[key]}")
    print("JSON report:", args.output.resolve())
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nBenchmark interrupted.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
