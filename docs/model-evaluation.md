# AI video signal: evaluation and limits

## What the app reports

SENTINEL now reports two separate kinds of evidence:

- **Editing history:** a valid C2PA record can document an edit. Missing credentials do not prove that a file is original.
- **AI generation signal:** a compact MobileNetV3 feature classifier screens for a fully AI-generated clip. A raised signal is a reason to review the clip, not proof. A low signal does not establish that a camera captured it.

Partial AI edits, face swaps, and ordinary edits without a signed history are not detected by this model.

## Evaluation

The SPLIT raw score was evaluated on 201 public originals (101 AI-generated and 100 real) and their 201 messenger copies. With the assumption “higher SPLIT score means more likely AI,” AUROC was 0.48 for originals and 0.50 for copies, close to chance. SPLIT therefore remains a technical signal and is not used for the AI-generation result.

The compact classifier was trained on MobileNetV3-Large video features from the same public split. Evaluation used grouped cross-validation: AI clips from each generator stayed together, and each real source stayed in one fold. A regularized logistic regression (`C=0.01`, balanced class weights) was refit for each fold. Threshold selection was nested inside the training folds using a target 5% real-clip flag rate.

| Evaluation set | Videos | Grouped out-of-fold AUROC | 95% bootstrap interval | AI caught at nested threshold | Real clips flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 201 | 0.817 | 0.758–0.871 | 44/101 (43.6%) | 5/100 (5.0%) |
| Messenger copy | 201 | 0.807 | 0.747–0.863 | 32/101 (31.7%) | 2/100 (2.0%) |

These are cross-validation results on a public benchmark, not an independent production study. In particular, the operating point that limits false alarms misses most AI-generated clips. The score in the report is not a calibrated probability, and the app does not claim the file is real when it finds no strong signal.

The benchmark publishes public files and per-file licensing; AI-generated clips are CC BY 4.0, while real clips keep their original listed licenses. The exact training file, license, author, and source are recorded in [model-training-data-attribution.csv](model-training-data-attribution.csv). The video media themselves are not included in this repository. The compact model artifact is distributed under CC BY-SA 4.0 as a conservative share-alike choice for the mixed training sources.

## Reproduce

Feature extraction and cross-validation were performed locally using the public split from the [WasItAIGenerated video benchmark](https://github.com/wasitaigenerated/ai-video-detection-benchmark) and its [Hugging Face dataset](https://huggingface.co/datasets/wasitaigeneratedcom/frontier-image-video-bench-2026-10). No private user video was uploaded. The model head and its fixed feature contract are in `models/ai_generated_video_head.json`.

The user's camera-original sample was also processed locally as a sanity check: it fell below the AI-signal threshold. This single clip is not part of the benchmark metrics and is not evidence of general accuracy.
