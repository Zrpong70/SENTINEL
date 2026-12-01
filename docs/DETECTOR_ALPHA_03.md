# SENTINEL Alpha 0.3 — Quality-aware video screening

## What changed

- Keep the pinned DeepfakeGuard V2 ONNX weights as the baseline detector.
- Increase evenly spaced video sampling from 12 to 24 frames.
- Keep raw per-frame model scores visible, but only include a frame in the overall assessment when the largest detected face is at least 64 px wide/high, occupies at least 1% of the frame, and is not below the face-sharpness guardrail.
- Require at least four qualifying face frames before presenting an overall signal.
- Summarize with the median and require at least 70% of qualifying frames to support the same direction. Otherwise report that the result is unclear.
- Rewrite the main report in plain Thai, separate the app's signal from proof, and move the raw technical report into an expander.

These quality and agreement rules are conservative application heuristics. They are not learned or statistically validated thresholds, and they do not demonstrate higher model accuracy. Keep raw scores and quality flags in the JSON/CSV so future labeled evaluation can compare Alpha 0.2 and 0.3.

## Why the weights were not replaced

- DeepfakeGuard V2 remains a face-swap model and is limited to the distribution described in its [model card](https://huggingface.co/Samson5827/deepfakeguard-v2).
- The recent [GRACE student release](https://huggingface.co/grace-cap/grace-deepfake-models) offers concept-based explanations and useful benchmark results, but the model page declares `License: other`, and the required aligned SFD face crops do not match SENTINEL's existing Haar-cascade crop. Do not add it until its usage terms are clear and its preprocessing is matched.
- The [MARS full-frame model](https://huggingface.co/vector-institute/mars) can inspect generated video as well as face manipulation, but its CPU ONNX graph is 1.59 GB and expects 64-frame clips. It is not a practical replacement for the current hosted app without an inference server designed for that workload.
- The [Deepfake-Eval-2024 study](https://arxiv.org/abs/2503.02857) reports large drops for open-source models on real-world material. This is why SENTINEL must preserve uncertainty and why accuracy claims need testing on labeled, permissioned videos that resemble the intended use.

## Reading the result

- “มีสัญญาณที่ควรตรวจต่อ” means several usable frames lean toward face manipulation; it does not prove a deepfake.
- “ยังไม่พบสัญญาณเด่น” means the sampled, usable frames did not show a strong signal; it does not prove authenticity.
- “ผลยังไม่ชัด” means score directions disagree or cluster near the middle.
- “ข้อมูลยังไม่พอ” means fewer than four quality-screened face frames were available.

The numeric model score is not a calibrated probability. Brightness, contrast, sharpness, and frame-to-frame pixel differences are descriptive measurements, not independent manipulation evidence.

## Evaluation needed

Compare Alpha 0.2 and 0.3 on the same labeled, permissioned videos. Split by source video and subject where possible. Report confusion matrix, accuracy, precision, recall, F1, false-positive rate, ROC-AUC, usable-frame coverage, model-disagreement rate, and runtime. Include ordinary edited film trailers and CGI alongside authentic and manipulated face-swap clips. Do not call the new heuristics an accuracy improvement until this evaluation has been run.
