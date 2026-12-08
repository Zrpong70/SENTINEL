# SENTINEL — AI Handoff

You are helping develop the SENTINEL school research project. Read `SENTINEL_CONTEXT.md` first.

## Current state
The repository is Alpha 0.6. `src/app.py` is a Streamlit video screening prototype that reads metadata, samples up to 16 frames, computes SHA-256, reports basic brightness/sharpness, calculates a raw SPLIT-style signal with pretrained MobileNetV3 features, inspects C2PA when available, and exports JSON/CSV.

It does not produce an authenticity/manipulation decision, calibrated probability, ESCS result, or Supabase history. A missing SPLIT score is an analysis limitation, not evidence that a clip is authentic or manipulated. Its status is `model_unavailable`, `insufficient_frames`, or `inference_failed`.

There are currently no automated tests in `tests/`; the directory is a placeholder. Treat the test plan as planned work, not completed validation.

## Rules for your work
1. Do not claim a model or feature exists unless the code and tests confirm it.
2. Do not invent experimental results, citations, licenses, or model capabilities.
3. Before recommending a pretrained model, verify its official repository/model card, license, weights, input format, and known limitations.
4. Keep the implementation suitable for a high-school student and Windows laptop with RTX 4060 8GB / RAM 16GB.
5. Explain changes as file-by-file steps and include commands to test them.
6. Treat ESCS as a research hypothesis that must be compared against a baseline.
7. Do not interpret a model score as a probability unless calibrated and evaluated.
8. Preserve privacy: do not upload private media or commit datasets to GitHub.

## Immediate next task
Validate the Alpha 0.6 pipeline and the SPLIT-style implementation against the official method, then add tests for frame sampling, status reporting, C2PA handling, exports, and temporary-file cleanup. Do not add decision thresholds or claim detector accuracy without labeled, permissioned evaluation.
