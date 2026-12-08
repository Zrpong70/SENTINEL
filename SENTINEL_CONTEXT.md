# SENTINEL — Shared Project Context

## Project identity
Name: SENTINEL
Working title: Evidence-based Deepfake Media Analysis System
Level: Upper-secondary school project (ม.ปลาย)
Report format: Both — Thai five-chapter school report + research-oriented detail
Repository plan: New private GitHub repository named SENTINEL

## Goal
Build a practical local prototype that analyzes short video media that may be manipulated, presents evidence and uncertainty, and supports reproducible experiments.

## Scope and constraints
- Start with short videos; use pretrained detector(s), do not train a large model from scratch.
- Use a local Streamlit interface, OpenCV for video processing, and PyTorch when a compatible model is selected.
- The laptop has an RTX 4060 Laptop GPU with 8 GB VRAM and 16 GB RAM; CPU model is currently unknown.
- Current repository version: Alpha 0.6. It samples up to 16 frames, reports metadata and SHA-256, computes a raw SPLIT-style signal from pretrained MobileNetV3 features without face analysis, optionally reads C2PA Content Credentials, and exports JSON/CSV.
- Alpha 0.6 does not produce a REAL/FAKE or authenticity decision, calibrated probability, ESCS scores, or Supabase history. `model_unavailable`, `insufficient_frames`, and `inference_failed` describe analysis availability only.
- The model score and TTR/LSMI signals have not been calibrated or validated on a labeled SENTINEL dataset. Do not infer authenticity from a low score or from metadata, brightness, or sharpness.
- The app processes uploads on its server, deletes the temporary video file, and retains the result in the current Streamlit session unless downloaded.
- `AI_HANDOFF.md` and `docs/TEST_PLAN_ALPHA.md` should reflect this Alpha 0.6 scope; older Alpha 0.1–0.5 descriptions are historical, not the current implementation.
- Never claim authenticity or deepfake status from metadata, brightness, or sharpness alone.
- Select a model only after checking its source, license, model weights, input assumptions, and reproducibility.

## Research idea: ESCS
Evidence Stability & Conflict Scoring is a proposed evidence-aggregation method, not a validated or globally novel algorithm.
Candidate components: evidence stability, cross-evidence conflict/agreement, reliability, and uncertainty.
Compare baseline detector vs baseline + ESCS on a labeled dataset. Do not call scores calibrated probabilities unless calibration is evaluated.

## Evaluation plan
Use permissioned/labeled data; separate train/validation/test by source video or subject where possible to reduce leakage.
Potential metrics: Accuracy, Precision, Recall, F1, False Positive Rate, ROC-AUC, latency; calibration metrics only if suitable.
Record dataset version, model version, environment, settings, and raw outputs.
Never fabricate Chapter 4/5 results.

## Deliverables
1. Functional software and setup guide
2. Thai report (five chapters) plus research detail
3. Test protocol, logs, charts, and reproducible results
4. Presentation slides and user guide
5. AI handoff notes

## Safety and ethics
Use media only with rights/permission. Avoid publishing identifiable private media. Output is a screening aid, not proof or an accusation.
