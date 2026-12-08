# SENTINEL Alpha 0.7 — Test Plan and Results

## Scope

Verify video decoding, the raw SPLIT signal, the separate AI-generation triage head, C2PA history reporting, JSON/CSV output, and temporary-file cleanup. The AI head screens fully generated videos only. It is not a general edit, partial AI edit, face-swap, or authenticity detector.

## Automated checks

Run the fast pipeline tests:

```powershell
python -m unittest discover -s tests -v
```

Run the opt-in real pretrained MobileNet smoke test:

```powershell
$env:SENTINEL_RUN_PRETRAINED_MODEL_TEST = "1"
python -m unittest discover -s tests -p test_app_pipeline.py -v
```

## Recorded results (2026-12-08)

- Automated pipeline suite: 12 tests passed, 1 pretrained smoke test skipped by default.
- Pretrained MobileNet smoke: all 13 tests passed when enabled.
- Public AI-video benchmark: 201 original clips (101 AI, 100 real) and 201 Messenger copies; no decoding or inference errors.
- Grouped nested cross-validation: original AUROC 0.817 (95% bootstrap interval 0.758–0.871), Messenger AUROC 0.807 (0.747–0.863).
- At the nested threshold targeting 5% false-positive rate, recall was 43.6% on originals and 31.7% on Messenger copies. This is useful only as triage and misses most AI clips.
- User-provided camera-original sample: processed locally, below the AI-signal threshold, and labeled by the user as not edited. This single sample is a smoke check, not part of benchmark results.

## Manual checks to repeat before a release

1. Start the app with `run_windows.bat` and upload a video you are allowed to use.
2. Confirm that editing history, fully AI-generated signal, and partial-AI-edit limitation appear as separate findings.
3. Confirm that missing Content Credentials says the edit status is inconclusive.
4. Download JSON/CSV and confirm scores and statuses serialize without NaN values.
5. Try a damaged file and a file over the size/duration limits; confirm readable errors and temporary-file removal.
6. Re-run on labeled edited and partial-AI clips before claiming those tasks are supported.

## Data handling

- Do not commit the benchmark videos or private user clips.
- Per-file training data license, author, and source attribution is in `model-training-data-attribution.csv`.
- No user video is sent to a third-party detector by this application.
