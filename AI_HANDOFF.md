# SENTINEL — AI Handoff

You are helping develop the SENTINEL school research project. Read `SENTINEL_CONTEXT.md` first.

## Current state
The repository is Alpha 0.7. `src/app.py` is a Streamlit video screening prototype that reads metadata, samples up to 16 frames, computes SHA-256, reports basic brightness/sharpness, calculates the raw SPLIT signal, screens for fully AI-generated videos with a compact MobileNetV3 head, inspects C2PA when available, and exports JSON/CSV.

The AI head is a triage signal, not a calibrated probability or proof. On a public 201-video benchmark, grouped cross-validation produced AUROC 0.817 on originals and 0.807 on messenger copies. At a nested operating point targeting 5% false positives, it detected 43.6% of AI originals and 31.7% of copies. It does not detect partial AI edits, face swaps, or general editing. A low score does not establish authenticity. C2PA editing history is reported separately; missing credentials are inconclusive. There is no ESCS result or Supabase history.

The `tests/` folder contains automated pipeline tests. The real pretrained-model smoke test is opt-in with `SENTINEL_RUN_PRETRAINED_MODEL_TEST=1`.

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
Continue collecting permissioned labeled footage for partial AI edits and general edits. Re-evaluate the AI head on an independent/private holdout before widening its scope or describing its output as a verdict.
