# SENTINEL — AI Handoff

You are helping develop the SENTINEL school research project. Read `SENTINEL_CONTEXT.md` first.

## Current state
Alpha 0.1 is a local Streamlit app that:
- accepts video uploads,
- reads basic video metadata,
- computes SHA-256,
- samples frames and measures brightness/sharpness,
- exports JSON.
It has NO deepfake detection model.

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
Review Alpha 0.1 code for correctness and propose the next smallest milestone: choose and validate one pretrained video/image deepfake detector suitable for local inference. Do not implement an unverified model.
