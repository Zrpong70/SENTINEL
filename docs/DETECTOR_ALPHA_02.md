# SENTINEL Alpha 0.2 — Experimental Detector

## Selected model

- **Model:** DeepfakeGuard V2, EfficientNet-B0 exported to ONNX.
- **Source:** [Hugging Face model card](https://huggingface.co/Samson5827/deepfakeguard-v2) and [project repository](https://github.com/SamsonSiby5827/deepfakeguard).
- **Pinned revision:** `1ad78199be614e8aa1a3c32535127f246eaaf250`.
- **License:** Research and non-commercial use only; the model card also requires following the Celeb-DF dataset terms.
- **Scope:** Face-swap manipulation in face crops. It is not a detector for voice cloning, full-frame generated video, every edit type, or provenance.
- **Reported evaluation:** The model card reports 80% held-out accuracy and 0.78 fake recall on 2,416 images from Celeb-DF v2. These figures do not establish performance on SENTINEL inputs or other datasets.

## Inference flow

1. Read the container-reported width, height, frame count, FPS, and FOURCC where available.
2. Select up to 12 evenly spaced frames across the reported duration.
3. Measure frame brightness, contrast, Laplacian sharpness, and mean pixel difference between sampled frames.
4. Detect frontal faces with OpenCV Haar cascade. For each frame, analyze the largest detected face with an 18% crop margin.
5. Send the RGB face crop (224×224, float32 pixel values 0–255) to ONNX Runtime on CPU. The model returns its score for the real-face class; SENTINEL derives a non-calibrated manipulated score as `1 - real_score`.
6. Show per-frame scores, crop size, blur/quality warnings, and JSON/CSV evidence. The video is not sent to Hugging Face; only the pinned model file is downloaded and cached.

## Result labels

- Fewer than 3 scored face crops → `INSUFFICIENT_FACE_FRAMES`.
- Mean manipulated score from 0.45 through 0.55 → `INCONCLUSIVE`.
- Mean above 0.55 → model signal leans toward manipulation.
- Mean below 0.45 → this model did not find a strong manipulation signal in the sampled faces.

The 0.45–0.55 guard band is an application choice, not a statistically validated threshold. The model card's 0.5 threshold is also not a calibrated probability of truth.

## Known limitations

- The detector was trained on a single face-swap dataset; performance may fall on other generators, cameras, compression levels, lighting, or demographics.
- Haar detection can miss side-facing, covered, small, or blurry faces. Multiple faces are reduced to the largest face in each sample.
- Sparse sampling can miss a brief edit. Current analysis does not inspect audio, lip synchronization, source metadata, C2PA credentials, or all frames.
- Brightness, contrast, sharpness, frame differences, and SHA-256 help describe or identify the file; they do not prove manipulation or authenticity.
- This prototype does not save videos or results to Supabase. Results remain in the app session and can be downloaded by the user.

## Evaluation before making stronger claims

Use permissioned, labeled datasets. Keep related clips and identities in one split to reduce leakage. Measure a confusion matrix, accuracy, precision, recall, F1, false-positive rate, ROC-AUC, latency, and (if probability language is desired) calibration. Record the dataset, split, model commit, environment, thresholds, and raw per-video/per-frame scores. Do not report evaluation numbers until the evaluation has actually been run.
