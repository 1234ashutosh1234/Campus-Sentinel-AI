# Campus Sentinel AI — Person Monitoring Dashboard v2

This version removes teacher-demo wording and no longer reads the old `teacher_demo_events` log. It uses a fresh person-only event store:

- `runs/campus_sentinel/person_monitoring/person_sightings.csv`
- `runs/campus_sentinel/person_monitoring/snapshots/`

The old `runs/campus_sentinel/teacher_demo_events/` files are left untouched and ignored. Phone and smartwatch events from the earlier demonstration are not displayed.

## Important system capability

YOLO26n COCO class `person` detects generic people in a camera frame. It does not tell whether a person is missing, know a person's name, or match a sighting to a missing-person case. The case workflow is manual: authorised staff review a saved image and record their own decision. There is no face recognition, face template, biometric matching or person re-identification.

## Install / launch

From `F:\Campus-Sentinel-AI` with the `.venv` activated:

```powershell
python -m pip install "streamlit>=1.51" "streamlit-webrtc>=0.79.1" "av>=15.1.0" "PyYAML>=6.0"
python -m streamlit run dashboard\campus_sentinel_person_dashboard.py --server.port 8502
```

Open `http://localhost:8502`.

## Copy

Copy `dashboard/campus_sentinel_person_dashboard.py` into your project's `dashboard` folder, and `scripts/evaluate_person_detector.py` into `scripts`. Copy the example YAML to `datasets/person_eval/person_eval.yaml` and edit its `path` if needed.

## Accuracy

A confidence threshold is not accuracy. Create a locally representative, human-labelled person dataset with train/val/test splits. Every image requires a YOLO label text file; negative images need an empty `.txt`. Label every person bounding box. Do not split near-identical frames from one short recording across multiple splits.

Evaluate the pretrained detector:

```powershell
& .\.venv\Scripts\python.exe scripts\evaluate_person_detector.py `
  --data datasets\person_eval\person_eval.yaml `
  --model yolo26n.pt `
  --split test `
  --imgsz 416 `
  --device cpu
```

Only after measuring baseline results should you tune confidence/image size or fine-tune a campus-specific model. The evaluation script does not modify weights or dataset labels.

## Performance tuning

Start at 320 px, confidence 0.35, inference interval 0.20 sec. Compare 416 and 640 px with the same scene and measure stream FPS, inference/sec and latency. Lower thresholds can improve recall but may increase false positives. Larger input sizes can help small/distant people but use more CPU.

## Privacy / deployment

Use only authorised cameras and approved test subjects. The prototype does not include authentication. Keep the dashboard on a trusted local device; do not expose it to the public internet or use it as a production missing-person service.
