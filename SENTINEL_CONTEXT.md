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
- Alpha 0.1 only reads metadata, hashes the file, samples frames, and measures basic brightness/sharpness. It does NOT detect Deepfakes.
- Alpha 0.2 added an experimental ONNX face-swap signal using the non-commercial DeepfakeGuard V2 model pinned to a Hugging Face commit.
- Alpha 0.5 samples up to 48 evenly spaced frames from a single video and uses OpenCV YuNet 2023mar for face detection (233 KB, checksum-verified). The DeepfakeGuard V2 classifier weights and crop margin are unchanged; low-quality faces remain excluded from aggregate assessment, which requires at least four usable frames with 70% directional agreement. Reports explain the face/frame counts when evidence is insufficient. This improves temporal coverage and report clarity but does not prove higher classifier accuracy; evaluate across labeled real and manipulated videos before claiming a target such as 80–90%.
- The deployed Streamlit app uses Python 3.14, so the current detector uses ONNX Runtime CPU rather than a TensorFlow/PyTorch runtime that would require changing the deployed app's Python version.
- Videos and analysis results are not written to Supabase in Alpha 0.3. The app processes an upload on its server, deletes the temporary video file, and keeps the result only in the user's current app session unless downloaded.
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
