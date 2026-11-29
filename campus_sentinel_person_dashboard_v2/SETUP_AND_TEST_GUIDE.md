# Setup and verification checklist

1. Stop the previous Streamlit process with `Ctrl+C` in its PowerShell window.
2. Copy `dashboard/campus_sentinel_person_dashboard.py` to `F:\Campus-Sentinel-AI\dashboard\`.
3. Copy `scripts/evaluate_person_detector.py` to `F:\Campus-Sentinel-AI\scripts\`.
4. Copy `datasets/person_eval/person_eval.yaml.example` to `F:\Campus-Sentinel-AI\datasets\person_eval\person_eval.yaml`. Ensure the `path` points to the actual `datasets/person_eval` folder.
5. Launch:

```powershell
cd F:\Campus-Sentinel-AI
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard\campus_sentinel_person_dashboard.py --server.port 8502
```

6. Open `http://localhost:8502`, press START, allow camera permission.
7. Confirm the camera overlay says `PERSON DETECTED` when a person is visible. It must never say “missing person found”.
8. Turn on “Save confirmed generic person sightings” only for an authorised test. Confirm new files appear under `runs\campus_sentinel\person_monitoring\`.
9. Check the “Person Sightings” tab. It must show only records created by this new dashboard. It must not show the old phone/watch teacher-demo alerts.
10. The old `runs\campus_sentinel\teacher_demo_events\` is neither deleted nor read by this version.

## Accuracy test

Do not expect numeric accuracy before a labelled test split exists. Label people with bounding boxes; give every negative image an empty label file. Keep all frames from one burst/session in the same split. Run the evaluator command from README. It reports precision, recall, mAP and model timing for that dataset/configuration only.
