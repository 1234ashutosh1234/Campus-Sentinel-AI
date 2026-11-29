# Campus Sentinel AI — Person Assistance + Streamlit Teacher Dashboard Add-on

This is an **additive** dashboard page and evaluation script. It does not overwrite an existing dashboard, modify the YOLO26n/V5 checkpoints, or change any training dataset.

## Included features

1. Browser live-camera stream using `streamlit-webrtc`.
2. Single YOLO26n `person`-class detector for a lighter CPU workload.
3. Adjustable inference image size (320/416/512), confidence and inference interval.
4. Camera FPS, inference updates per second and average inference latency shown in the dashboard.
5. Optional temporal confirmation (2 positive person-presence inference windows out of 3) before saving a person-sighting snapshot and event row.
6. Authorised missing-person case register and human review of saved person-sighting events. No facial recognition, identity embedding, automated matching, or person re-identification is implemented.
7. Separate labelled-test evaluation script reporting precision, recall, mAP@0.50, mAP@0.50:0.95 and inference timing.

## 1. Copy files into your existing project

Extract this ZIP. Copy the `dashboard` and `scripts` folders into:

`F:\Campus-Sentinel-AI\`

Allow merge of folders, but do not overwrite files with the same name. The new dashboard path should be:

`F:\Campus-Sentinel-AI\dashboard\campus_sentinel_teacher_dashboard.py`

The evaluation script should be:

`F:\Campus-Sentinel-AI\scripts\evaluate_person_detector.py`

## 2. Install dashboard dependencies

Open PowerShell in the project root and activate your existing virtual environment:

```powershell
cd F:\Campus-Sentinel-AI
.\.venv\Scripts\Activate.ps1
python -m pip install "streamlit>=1.51" "streamlit-webrtc>=0.79.1" "av>=15.1.0" "PyYAML>=6.0"
```

Your existing `ultralytics`, `opencv-python`, `torch` and `pandas` packages are also used. Do not reinstall PyTorch unless there is an actual import/version error.

## 3. Run the new teacher dashboard

```powershell
python -m streamlit run dashboard\campus_sentinel_teacher_dashboard.py --server.port 8502
```

Open `http://localhost:8502` in Chrome. In the **Live Person Camera** tab, press **START** and allow the browser camera permission.

The new page reads and appends person-sighting events in the same file used by the desktop teacher demo:

`runs\campus_sentinel\teacher_demo_events\events.csv`

Snapshots are saved in:

`runs\campus_sentinel\teacher_demo_events\snapshots\`

Sighting saving is disabled by default. Enable the checkbox only when an authorised human reviewer is available and the camera is being used in an approved area.

## 4. Improve camera responsiveness

Start with these settings:

- Inference image size: **320**
- Person confidence: **0.45**
- Minimum time between inferences: **0.20 seconds**
- Browser stream target: 640×480

Read the measured values in the dashboard. Compare 320 and 416 image sizes using the same camera position and lighting. Lower image size and longer inference interval usually reduce CPU work, but can miss small or distant people. Choose based on the test, not appearance alone.

The dashboard intentionally runs the person model only. Do not start the separate desktop demo at the same time: two processes competing for the same webcam/CPU can reduce responsiveness.

## 5. Build a valid person evaluation dataset

The dashboard does **not** show a made-up accuracy score. A labelled test dataset is required.

Create this structure under the project root:

```text
datasets/person_eval/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
  person_eval.yaml
```

Copy `datasets\person_eval\person_eval.yaml.example` to `datasets\person_eval\person_eval.yaml` and ensure the `path` matches your computer. The YAML should contain:

```yaml
path: F:/Campus-Sentinel-AI/datasets/person_eval
train: images/train
val: images/val
test: images/test
names:
  0: person
```

Annotate **person bounding boxes** in YOLO format. Every image needs a corresponding `.txt` label file. Images with no person should have an empty `.txt` file. Use varied people, distances, camera angles, lighting, occlusion and empty scenes. Do not put near-duplicate frames from the same short video burst into different splits. Keep the test set untouched until final evaluation.

## 6. Run person detector evaluation

Run from the project root:

```powershell
& .\.venv\Scripts\python.exe scripts\evaluate_person_detector.py `
  --data datasets\person_eval\person_eval.yaml `
  --model yolo26n.pt `
  --split test `
  --imgsz 416 `
  --device cpu
```

Results and plots will be written under:

`runs\campus_sentinel\person_detector_eval\person_test_416\`

The dashboard reads:

`runs\campus_sentinel\person_detector_eval\person_detector_metrics.json`

This is **validation only**. It does not train or alter your model. If a test dataset is not ready, do not run the evaluator on training images or report the live detection confidence as accuracy.

## 7. Missing-person assistance workflow

1. Create an approved case with a case reference, last-seen time/location and limited visual/clothing notes.
2. Enable saving person sightings only for an authorised test or deployment.
3. The detector saves generic person sightings. It does not know who the person is.
4. A reviewer manually opens the snapshot and compares it with the approved case description.
5. The reviewer records `POSSIBLE_RELEVANT_SIGHTING`, `NOT_RELEVANT_TO_CASE`, or `NEEDS_FURTHER_REVIEW` with a short rationale.

A `POSSIBLE_RELEVANT_SIGHTING` is a human review decision, not an AI identity match or proof that the missing person has been found.

## Privacy and deployment limits

- Use only cameras and locations approved by your institution.
- Limit access to the local dashboard and saved snapshots; this sample has no login/authentication layer.
- Do not expose this page to the public internet or deploy it as-is with real missing-person records.
- Keep only the minimum case information needed and follow your institution's retention and privacy rules.
- Do not upload or store face templates or biometric identifiers.

## Troubleshooting

- **Camera permission:** use Chrome at `http://localhost:8502`, press START and allow camera access.
- **Camera busy:** close the desktop `teacher_progress_demo.py` window and other camera apps.
- **Slow video:** set 320 px and 0.30–0.40 seconds between inferences. The browser preview and YOLO inference rate are measured separately.
- **Streamlit cannot import `streamlit_webrtc`:** install the listed packages in the active `.venv`.
- **Metrics are blank:** a labelled `test` split and a successful evaluator run are required.

## Current integration limitation

The original Streamlit dashboard source was not included with the available project files. This add-on runs as a separate page on port 8502 so it can be tested without replacing your current dashboard. Once the current `app.py`/dashboard folder is supplied, this page can be merged into its existing navigation and styling.
