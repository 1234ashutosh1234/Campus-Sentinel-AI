# Campus Sentinel AI — Person Detection Accuracy & Speed Kit

This kit establishes a measured baseline and a safe path to improve generic person detection on your own authorised camera scenes. It does **not** identify a named missing person. It uses one generic class: `person`.

## What is included

- `scripts/capture_person_frames.py` — manually save still frames from a selected camera; no continuous video recording.
- `scripts/audit_person_dataset.py` — check labels, missing files, exact duplicates and session leakage across splits.
- `scripts/evaluate_person_detector.py` — copied from the current dashboard v2 evaluation workflow to evaluate a held-out split.
- `scripts/sweep_person_thresholds.py` — compare confidence thresholds on **validation only**.
- `scripts/benchmark_person_camera.py` — measure actual camera stream FPS, inference updates/sec and latency.
- `scripts/train_person_detector.py` — fine-tune a separate model checkpoint; does not overwrite `yolo26n.pt` or phone/watch V5.
- `dashboard/campus_sentinel_person_dashboard.py` — dashboard update that reads evaluation metrics, displays the 320/416/640 benchmark comparison, and lets you choose the baseline or a saved campus fine-tuned checkpoint (baseline is the default).

## 1. Install

Extract the ZIP into `F:\Campus-Sentinel-AI` so the `campus_sentinel_person_accuracy_kit` folder appears inside the project. Then run the included installer (it backs up existing same-named scripts and the dashboard before replacing them):

```powershell
cd F:\Campus-Sentinel-AI\campus_sentinel_person_accuracy_kit
.\INSTALL_KIT.ps1
cd ..
```

Then install/check dependencies from the project root. The installer places the updated dashboard at `dashboard\campus_sentinel_person_dashboard.py`; launch it on port 8502 as before:

```powershell
cd F:\Campus-Sentinel-AI
.\.venv\Scripts\Activate.ps1
python -m pip install opencv-python pyyaml ultralytics numpy
```

## 2. Capture images — keep sessions separate

Use separate recording sessions for each split. Example plan:

- Train: multiple authorised practice sessions, camera angles and lighting conditions.
- Validation: a different session/day or camera position.
- Test: a separate held-out session/location. Do not use test images to tune settings or train.

Capture a still only when you press `S`; press `Q` to quit. The script asks for explicit authorisation confirmation. Do not use real surveillance footage or bystanders without approval and consent.

```powershell
python scripts\capture_person_frames.py --split train --session-id corridor_train_day1 --camera 0 --backend msmf --scene-note "indoor corridor daytime"
python scripts\capture_person_frames.py --split val --session-id corridor_val_day2 --camera 0 --backend msmf --scene-note "indoor corridor evening"
python scripts\capture_person_frames.py --split test --session-id gate_test_day3 --camera 0 --backend msmf --scene-note "gate distance and backlight"
```

Use different session IDs for each run. The script blocks reuse of one session ID in a different split.

Recommended variety: people close and far, full and partial body, different clothing, side views, backlit scenes, indoor/outdoor lighting, single and multiple people, partial occlusion, empty scenes and non-person clutter. Capture only what is needed for the project.

Avoid saving dozens of nearly identical frames. The default save gap is 1.5 seconds; still vary scene and distance.

## 3. Label every image

Use Roboflow or another YOLO-compatible annotation tool:

- Exactly one class: `person` (class ID `0`).
- Draw one bounding box per visible person.
- Label **every** person in each saved image, not only the main subject.
- Images with no people need a matching empty label file, e.g. `labels/train/empty_scene_001.txt` with zero bytes.
- Export/copy in YOLO detection format and ensure images and labels retain matching basenames.
- Keep images in `images/train|val|test` and labels in `labels/train|val|test`.
- Preserve `capture_manifest.csv` at the dataset root. Do not randomly re-split burst frames; split by session/location/time before annotating.

## 4. Create dataset YAML

Copy the example:

```powershell
Copy-Item scripts\..\datasets\person_eval\person_eval.yaml.example datasets\person_eval\person_eval.yaml
```

If copied from this kit after merging, the example is at `datasets\person_eval\person_eval.yaml.example`. Check `path: .` and the folder layout.

## 5. Audit before training

```powershell
python scripts\audit_person_dataset.py --data datasets\person_eval\person_eval.yaml
```

During collection you can use `--allow-incomplete`, but training/final evaluation must have train, val and test splits. An audit pass validates file/label format and split hygiene; a person must still visually inspect a sample of annotations for completeness and accuracy.

## 6. Establish baseline first

Evaluate the original model on the held-out test split:

```powershell
python scripts\evaluate_person_detector.py --data datasets\person_eval\person_eval.yaml --model yolo26n.pt --split test --imgsz 416 --device cpu
```

Do not run this until the test set is labelled and locked. Save the metrics JSON and plots as the baseline.

## 7. Tune confidence on validation only

```powershell
python scripts\sweep_person_thresholds.py --data datasets\person_eval\person_eval.yaml --model yolo26n.pt --imgsz 416 --device cpu
```

Select threshold based on the precision/recall trade-off and visual error review. Do not choose a threshold by repeatedly checking test results.

## 8. Measure real camera speed

```powershell
python scripts\benchmark_person_camera.py --model yolo26n.pt --camera 0 --backend msmf --imgsz 320 --conf 0.35 --interval-ms 200 --seconds 60 --device cpu
```

Then repeat with `--imgsz 416` and `--imgsz 640` under the same camera, lighting, distance and duration. Compare stream FPS, inference updates/sec, average, p50 and p95 inference latency. Speed is separate from detection accuracy.

## 9. Fine-tune only after the dataset is ready

For a CPU laptop, start conservatively:

```powershell
python scripts\train_person_detector.py --data datasets\person_eval\person_eval.yaml --model yolo26n.pt --epochs 30 --imgsz 416 --batch 4 --device cpu --name person_yolo26n_campus_v1
```

The resulting checkpoint is separate:

`runs/campus_sentinel/person_training/person_yolo26n_campus_v1/weights/best.pt`

The dashboard will list this checkpoint in its sidebar model selector after it exists. The pretrained baseline remains selected by default; switch only after the validation/test comparison supports the new model.

If training is too slow or memory-limited, reduce `--imgsz` to 320 and `--batch` to 2. Do not overwrite `yolo26n.pt` or phone/watch V5.

After training, evaluate the new checkpoint on validation, tune threshold using validation, then evaluate test once for the final comparison. Compare baseline and fine-tuned models on the **same held-out test set**.

## 10. What makes a credible result

Report: dataset image counts per split, number of person boxes, empty-scene negatives, precision, recall, mAP50, mAP50-95, camera FPS, inference updates/sec, average/p50/p95 latency, hardware, image size and confidence threshold. Include failures and missed detections. Never turn one detection confidence into an accuracy percentage.

## Capability / privacy boundary

YOLO person detection recognises the generic `person` object category. It does not decide whether the person is missing, identify a named person, track a person's identity, or verify campus authorisation. Missing-person case assistance remains an authorised human-review process. Use approved cameras and consented test participants, protect saved images, and keep the app local behind appropriate access controls.
