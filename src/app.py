from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from huggingface_hub import hf_hub_download

APP_NAME = "SENTINEL"
APP_VERSION = "Alpha 0.5 — Experimental"
MODEL_NAME = "DeepfakeGuard V2 · EfficientNet-B0 ONNX (baseline)"
MODEL_REPO = "Samson5827/deepfakeguard-v2"
MODEL_REVISION = "1ad78199be614e8aa1a3c32535127f246eaaf250"
MODEL_FILE = "deepfakeguard_v2.onnx"
FACE_DETECTOR_NAME = "YuNet 2023mar"
FACE_DETECTOR_REPO = "opencv/face_detection_yunet"
FACE_DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
FACE_DETECTOR_REVISION = "main"
FACE_DETECTOR_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MAX_DETECTOR_SIDE = 1280
SAMPLE_COUNT = 48
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 5 * 60
INPUT_SIZE = 224
MIN_VERDICT_FRAMES = 4
MIN_FACE_SIDE_FOR_VERDICT = 64
MIN_FACE_AREA_FOR_VERDICT = 0.01

st.set_page_config(page_title="SENTINEL Alpha 0.5", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner=False)
def load_face_detector() -> cv2.FaceDetectorYN:
    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError("OpenCV version does not include the YuNet face detector")
    model_path = hf_hub_download(
        repo_id=FACE_DETECTOR_REPO,
        filename=FACE_DETECTOR_FILE,
        revision=FACE_DETECTOR_REVISION,
    )
    digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if digest != FACE_DETECTOR_SHA256:
        raise RuntimeError("YuNet model checksum did not match the expected file")
    return cv2.FaceDetectorYN.create(model_path, "", (320, 320), 0.6, 0.3, 5000)


@st.cache_resource(show_spinner=False)
def load_deepfake_model() -> ort.InferenceSession:
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        revision=MODEL_REVISION,
    )
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fourcc_name(value: float) -> str | None:
    code = int(value or 0)
    if code == 0:
        return None
    decoded = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
    return decoded or None


def _detect_faces(
    detector: cv2.FaceDetectorYN, frame: np.ndarray
) -> list[tuple[tuple[int, int, int, int], float]]:
    original_height, original_width = frame.shape[:2]
    scale = min(1.0, MAX_DETECTOR_SIDE / max(original_width, original_height))
    if scale < 1.0:
        detect_frame = cv2.resize(
            frame,
            (max(1, round(original_width * scale)), max(1, round(original_height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        detect_frame = frame
    detect_height, detect_width = detect_frame.shape[:2]
    detector.setInputSize((detect_width, detect_height))
    _, faces = detector.detect(detect_frame)
    if faces is None or len(faces) == 0:
        return []

    detected: list[tuple[tuple[int, int, int, int], float]] = []
    for face in faces:
        x, y, width, height = (int(round(float(value) / scale)) for value in face[:4])
        left, top = max(0, x), max(0, y)
        right, bottom = min(original_width, x + width), min(original_height, y + height)
        if right > left and bottom > top:
            detected.append(((left, top, right - left, bottom - top), float(face[-1])))
    return detected


def _crop_face_with_margin(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    margin_ratio: float = 0.18,
) -> np.ndarray:
    x, y, width, height = box
    margin_x = int(width * margin_ratio)
    margin_y = int(height * margin_ratio)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(frame.shape[1], x + width + margin_x)
    bottom = min(frame.shape[0], y + height + margin_y)
    return frame[top:bottom, left:right]


def _model_real_score(session: ort.InferenceSession, face_bgr: np.ndarray) -> float:
    resized = cv2.resize(face_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    input_shape = session.get_inputs()[0].shape
    if len(input_shape) == 4 and input_shape[1] == 3:
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    else:
        tensor = rgb[None, ...]
    raw_score = np.asarray(
        session.run(None, {session.get_inputs()[0].name: tensor})[0]
    ).reshape(-1)[0]
    return float(np.clip(raw_score, 0.0, 1.0))


def analyze_video(
    data: bytes,
    filename: str,
    face_detector: cv2.FaceDetectorYN,
    model_session: ort.InferenceSession | None,
    sample_count: int = SAMPLE_COUNT,
) -> dict:
    suffix = Path(filename).suffix or ".mp4"
    temp_path: str | None = None
    cap: cv2.VideoCapture | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = tmp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("ไม่สามารถเปิดวิดีโอได้ อาจเป็นไฟล์ที่ไม่รองรับหรือเสียหาย")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else None
        fourcc = _fourcc_name(cap.get(cv2.CAP_PROP_FOURCC))
        if frame_count <= 0:
            raise ValueError("ไม่พบจำนวนเฟรมที่อ่านได้ในไฟล์นี้")
        if duration is not None and duration > MAX_VIDEO_DURATION_SECONDS:
            raise ValueError("คลิปยาวเกิน 5 นาที; กรุณาเลือกคลิปสั้นกว่านี้สำหรับเดโมออนไลน์")

        indices = np.unique(
            np.linspace(0, frame_count - 1, num=min(sample_count, frame_count), dtype=int)
        )
        samples: list[dict] = []
        brightness_values: list[float] = []
        sharpness_values: list[float] = []
        contrast_values: list[float] = []
        sample_delta_values: list[float] = []
        fake_scores: list[float] = []
        evidence_scores: list[float] = []
        previous_gray: np.ndarray | None = None

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok or frame is None:
                samples.append({
                    "frame_index": int(index),
                    "time_seconds": round(float(index / fps), 3) if fps > 0 else None,
                    "read_status": "failed",
                    "quality_flags": ["อ่านเฟรมนี้ไม่สำเร็จ"],
                    "face_count": 0,
                    "model_used": False,
                })
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sample_delta = (
                float(np.mean(cv2.absdiff(gray, previous_gray)))
                if previous_gray is not None and previous_gray.shape == gray.shape
                else None
            )
            previous_gray = gray
            brightness_values.append(brightness)
            contrast_values.append(contrast)
            sharpness_values.append(sharpness)
            if sample_delta is not None:
                sample_delta_values.append(sample_delta)

            detected_faces = _detect_faces(face_detector, frame)
            face_box, detector_confidence = (
                max(detected_faces, key=lambda item: item[0][2] * item[0][3])
                if detected_faces else (None, None)
            )
            face_count = len(detected_faces)
            face_area_ratio = None
            face_sharpness = None
            p_real: float | None = None
            quality_flags: list[str] = []
            model_used = False
            used_for_assessment = False

            if face_box is None:
                quality_flags.append("ไม่พบใบหน้าที่ระบบตรวจจับได้ในภาพนี้")
            else:
                x, y, face_width, face_height = face_box
                face_area_ratio = float(face_width * face_height / max(width * height, 1))
                crop = _crop_face_with_margin(frame, face_box)
                if crop.size:
                    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    face_sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
                if face_count > 1:
                    quality_flags.append(f"พบ {face_count} ใบหน้า; โมเดลใช้ใบหน้าที่ใหญ่ที่สุด")
                if min(face_width, face_height) < 48:
                    quality_flags.append("ใบหน้ามีขนาดเล็ก ผลโมเดลอาจไม่น่าเชื่อถือ")
                if face_area_ratio < 0.01:
                    quality_flags.append("ใบหน้ากินพื้นที่ภาพน้อย")
                if face_sharpness is not None and face_sharpness < 25:
                    quality_flags.append("บริเวณใบหน้าค่อนข้างเบลอ")
                if model_session is None:
                    quality_flags.append("โมเดลไม่พร้อมใช้งาน")
                elif crop.size and min(face_width, face_height) >= 40:
                    p_real = _model_real_score(model_session, crop)
                    fake_score = 1.0 - p_real
                    fake_scores.append(fake_score)
                    model_used = True
                    good_face_size = min(face_width, face_height) >= MIN_FACE_SIDE_FOR_VERDICT
                    good_face_area = face_area_ratio >= MIN_FACE_AREA_FOR_VERDICT
                    good_face_focus = face_sharpness is not None and face_sharpness >= 25
                    if good_face_size and good_face_area and good_face_focus:
                        evidence_scores.append(fake_score)
                        used_for_assessment = True
                    else:
                        quality_flags.append("คะแนนเฟรมนี้แสดงไว้เป็นข้อมูลประกอบ แต่ไม่ใช้สรุปผลรวม เพราะใบหน้าเล็กหรือภาพไม่ชัดพอ")

            samples.append({
                "frame_index": int(index),
                "time_seconds": round(float(index / fps), 3) if fps > 0 else None,
                "read_status": "ok",
                "brightness_mean_0_255": round(brightness, 3),
                "contrast_std_0_255": round(contrast, 3),
                "sharpness_laplacian_variance": round(sharpness, 3),
                "mean_difference_from_previous_sample_0_255": (
                    round(sample_delta, 3) if sample_delta is not None else None
                ),
                "face_count": int(face_count),
                "largest_face_box_xywh": list(face_box) if face_box else None,
                "largest_face_detector_confidence": round(detector_confidence, 5) if detector_confidence is not None else None,
                "largest_face_area_ratio": round(face_area_ratio, 5) if face_area_ratio is not None else None,
                "face_sharpness_laplacian_variance": (
                    round(face_sharpness, 3) if face_sharpness is not None else None
                ),
                "model_score_real_not_calibrated": round(p_real, 5) if p_real is not None else None,
                "model_score_manipulated_not_calibrated": (
                    round(1.0 - p_real, 5) if p_real is not None else None
                ),
                "model_used": model_used,
                "used_for_assessment": used_for_assessment,
                "quality_flags": quality_flags,
            })

        if not brightness_values:
            raise ValueError("อ่านเฟรมตัวอย่างไม่สำเร็จ")

        mean_fake = float(np.mean(evidence_scores)) if evidence_scores else None
        median_fake = float(np.median(evidence_scores)) if evidence_scores else None
        fake_consensus = float(np.mean(np.asarray(evidence_scores) >= 0.55)) if evidence_scores else None
        real_consensus = float(np.mean(np.asarray(evidence_scores) <= 0.45)) if evidence_scores else None
        frames_with_face = sum(row.get("face_count", 0) > 0 for row in samples)
        if model_session is None:
            detector_status = "MODEL_UNAVAILABLE"
            detector_assessment = "ยังไม่มีคะแนนจากโมเดล; ตรวจได้เฉพาะข้อมูลวิดีโอและเฟรม"
        elif len(evidence_scores) < MIN_VERDICT_FRAMES:
            detector_status = "INSUFFICIENT_FACE_FRAMES"
            detector_assessment = "ยังสรุปไม่ได้ เพราะมีภาพใบหน้าที่ชัดพอสำหรับประเมินไม่ครบ 4 เฟรม"
        elif median_fake is not None and 0.45 <= median_fake <= 0.55:
            detector_status = "INCONCLUSIVE"
            detector_assessment = "ผลยังไม่ชัด เพราะคะแนนส่วนใหญ่อยู่ใกล้กึ่งกลาง"
        elif median_fake is not None and fake_consensus is not None and median_fake > 0.55 and fake_consensus >= 0.7:
            detector_status = "MODEL_SIGNAL_MANIPULATED"
            detector_assessment = "หลายเฟรมมีสัญญาณที่ควรตรวจต่อ"
        elif median_fake is not None and real_consensus is not None and median_fake < 0.45 and real_consensus >= 0.7:
            detector_status = "MODEL_SIGNAL_NOT_MANIPULATED"
            detector_assessment = "ตัวอย่างที่ตรวจยังไม่พบสัญญาณเด่นจากโมเดล"
        else:
            detector_status = "INCONCLUSIVE"
            detector_assessment = "ผลยังไม่ชัด เพราะคะแนนจากแต่ละเฟรมไม่ไปทางเดียวกัน"

        warnings = [
            "เป็นโมเดลทดลองที่ฝึกจาก Celeb-DF v2 และมุ่งตรวจการสลับใบหน้า; อาจพลาดวิธีสร้างใหม่ การตัดต่อชนิดอื่น หรือวิดีโอที่ไม่เหมือนข้อมูลฝึก",
            "คะแนนของโมเดลไม่ใช่ความน่าจะเป็นที่ผ่านการปรับเทียบ และไม่ใช่หลักฐานยืนยันว่าไฟล์จริงหรือปลอม",
            "ตัวหาใบหน้า YuNet อาจยังพลาดใบหน้าที่เล็ก ถูกบังมาก หรือภาพที่เบลอ/บีบอัดมาก",
            "รุ่นนี้ตรวจภาพเท่านั้น ไม่ได้ตรวจเสียง การซิงก์ปาก แหล่งที่มา หรือข้อมูล C2PA",
            "ค่าแสง ความคมชัด และความต่างระหว่างเฟรมเป็นข้อมูลประกอบ ไม่ได้ใช้ยืนยัน Deepfake",
        ]
        if len(evidence_scores) < MIN_VERDICT_FRAMES:
            warnings.append(f"มีเฟรมคุณภาพเพียง {len(evidence_scores)} เฟรมที่ใช้สรุปผลได้; ต้องมีอย่างน้อย {MIN_VERDICT_FRAMES} เฟรม")
        if evidence_scores and fake_consensus is not None and real_consensus is not None:
            warnings.append("ถ้าคะแนนแต่ละเฟรมไม่เห็นตรงกัน ระบบจะไม่ฟันธง และแสดงผลว่า ‘ยังสรุปไม่ได้’")

        return {
            "project": APP_NAME,
            "version": APP_VERSION,
            "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
            "filename": Path(filename).name,
            "file_size_bytes": len(data),
            "sha256": sha256_bytes(data),
            "video": {
                "width": width,
                "height": height,
                "aspect_ratio": round(width / height, 5) if height else None,
                "fps_reported_by_container": fps,
                "frame_count_reported_by_container": frame_count,
                "duration_seconds_estimated": round(duration, 3) if duration is not None else None,
                "codec_fourcc_reported_by_opencv": fourcc,
            },
            "sampling": {
                "requested_frames": int(len(indices)),
                "readable_frames": len(brightness_values),
                "frames_with_detected_face": int(frames_with_face),
                "sampling_method": "evenly spaced across the reported duration",
                "brightness_mean_0_255": round(float(np.mean(brightness_values)), 3),
                "brightness_min_0_255": round(float(np.min(brightness_values)), 3),
                "brightness_max_0_255": round(float(np.max(brightness_values)), 3),
                "contrast_std_mean_0_255": round(float(np.mean(contrast_values)), 3),
                "sharpness_laplacian_variance_mean": round(float(np.mean(sharpness_values)), 3),
                "sharpness_laplacian_variance_min": round(float(np.min(sharpness_values)), 3),
                "sharpness_laplacian_variance_max": round(float(np.max(sharpness_values)), 3),
                "mean_difference_between_sampled_frames_0_255": (
                    round(float(np.mean(sample_delta_values)), 3) if sample_delta_values else None
                ),
            },
            "deepfake_detection": {
                "status": detector_status,
                "assessment": detector_assessment,
                "model": MODEL_NAME,
                "model_repo": MODEL_REPO,
                "model_revision": MODEL_REVISION,
                "scope": "face-swap manipulation in face crops; experimental research model",
                "face_detector": FACE_DETECTOR_NAME,
                "face_detector_model_sha256": FACE_DETECTOR_SHA256,
                "frames_scored": len(fake_scores),
                "frames_used_for_assessment": len(evidence_scores),
                "minimum_frames_required": MIN_VERDICT_FRAMES,
                "single_video_sufficient": True,
                "mean_model_score_manipulated_not_calibrated": (
                    round(mean_fake, 5) if mean_fake is not None else None
                ),
                "median_model_score_manipulated_not_calibrated": (
                    round(median_fake, 5) if median_fake is not None else None
                ),
                "share_of_scored_faces_above_0_5": (
                    round(float(np.mean(np.asarray(evidence_scores) >= 0.5)), 5)
                    if evidence_scores else None
                ),
                "frames_supporting_manipulation_signal": round(fake_consensus, 5) if fake_consensus is not None else None,
                "frames_supporting_no_strong_signal": round(real_consensus, 5) if real_consensus is not None else None,
                "score_note": "Model scores are not calibrated probabilities. SENTINEL summarizes the median of quality-screened face frames and reports a signal only when at least 70% of those frames agree.",
                "limitations": warnings,
            },
            "sampled_frames": samples,
            "storage": {
                "video_saved": False,
                "analysis_saved_to_supabase": False,
                "temporary_file_deleted_after_analysis": True,
            },
        }
    finally:
        if cap is not None:
            cap.release()
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink(missing_ok=True)


def _csv_bytes(result: dict) -> bytes:
    rows = result.get("sampled_frames", [])
    columns = [
        "frame_index",
        "time_seconds",
        "read_status",
        "face_count",
        "largest_face_area_ratio",
        "face_sharpness_laplacian_variance",
        "brightness_mean_0_255",
        "contrast_std_0_255",
        "sharpness_laplacian_variance",
        "mean_difference_from_previous_sample_0_255",
        "model_score_real_not_calibrated",
        "model_score_manipulated_not_calibrated",
        "model_used",
        "used_for_assessment",
        "quality_flags",
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        csv_row = dict(row)
        csv_row["quality_flags"] = "; ".join(csv_row.get("quality_flags", []))
        writer.writerow(csv_row)
    return output.getvalue().encode("utf-8-sig")


st.markdown("""
<style>
.block-container {max-width: 1180px; padding: 1.35rem 1.5rem 3rem;}
[data-testid="stAppViewContainer"] {background: radial-gradient(ellipse at top, #17243a 0%, #0b1220 520px, #080d16 100%);}
[data-testid="stHeader"] {background: rgba(8,13,22,.82);}
[data-testid="stMetric"] {background:#111c2e; border:1px solid #2a3a52; border-radius:14px; padding:14px 16px; box-shadow:0 4px 16px rgba(0,0,0,.18);}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px; border-color:#2a3a52; background:rgba(17,28,46,.78);}
[data-testid="stFileUploader"] section {background:#111c2e; border:1px solid #2a3a52; border-radius:14px;}
[data-testid="stDataFrame"] {max-width:100%; overflow-x:auto;}
div[data-testid="stAlert"] {border-radius:14px;}

@media (max-width: 640px) {
  .block-container {padding: 1rem .85rem 2rem;}
  h1 {font-size: 1.8rem !important; line-height: 1.2 !important;}
  h2 {font-size: 1.35rem !important; line-height: 1.3 !important;}
  [data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .65rem;}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    flex: 1 1 100% !important;
    min-width: 100% !important;
    width: 100% !important;
  }
  [data-testid="stMetric"] {padding: .8rem .9rem;}
  [data-testid="stMetricValue"] {font-size: 1.35rem;}
  [data-testid="stFileUploader"] section {padding: .8rem;}
  [data-testid="stDownloadButton"] button,
  .stButton button {width: 100%; min-height: 2.75rem;}
  [data-testid="stDataFrame"] {overflow-x: auto;}
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ SENTINEL")
st.caption("ตรวจวิดีโอแบบเข้าใจง่าย · รุ่นทดลอง Alpha 0.5")
st.info(
    "ใช้วิดีโอเพียงคลิปเดียวได้ ระบบจะเลือกภาพ 48 ช่วงที่กระจายตลอดคลิปเพื่อเพิ่มโอกาสพบใบหน้าชัดพอ "
    "ผลเป็นเพียงสัญญาณให้ตรวจต่อ "
    "ไม่ใช่คำยืนยันว่าเป็นคลิปจริงหรือปลอม และรุ่นนี้ยังไม่ตรวจเสียงหรือการซิงก์ปาก"
)
st.warning(
    "ถ้าเปิดแอปนี้ผ่านเว็บไซต์ วิดีโอที่อัปโหลดจะถูกส่งไปประมวลผลบนเซิร์ฟเวอร์ของ Streamlit "
    "ไฟล์ชั่วคราวถูกลบหลังวิเคราะห์ แต่รายงานจะอยู่ใน session ขณะเปิดใช้งาน "
    "ใช้เฉพาะคลิปสาธิตที่ได้รับอนุญาตและไม่มีข้อมูลส่วนตัว"
)
with st.expander("ความเป็นส่วนตัวและขอบเขตการตรวจ"):
    st.write(
        "เมื่อเปิดผ่านเว็บไซต์ วิดีโอถูกส่งไปประมวลผลบนเซิร์ฟเวอร์ของแอป และลบไฟล์ชั่วคราวหลังวิเคราะห์ "
        "เมื่อรันบนคอมของคุณเอง วิดีโอจะประมวลผลในเครื่อง ระบบดาวน์โหลดเฉพาะไฟล์โมเดลจาก Hugging Face "
        "ในการใช้งานครั้งแรก และไม่ส่งวิดีโอไปที่นั่น รุ่นนี้ไม่เก็บวิดีโอถาวรและไม่สร้างลิงก์แชร์รายงาน"
    )
    st.markdown(
        "โมเดลอ้างอิง: [DeepfakeGuard V2](https://huggingface.co/Samson5827/deepfakeguard-v2) "
        "(research/non-commercial) ใช้เพื่อการเรียนรู้และทดลองเท่านั้น"
    )

uploaded = st.file_uploader(
    "เลือกวิดีโอที่คุณมีสิทธิ์ใช้งาน",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    max_upload_size=100,
)

if uploaded is not None:
    data = uploaded.getvalue()
    st.write(f"**ไฟล์ที่เลือก:** {uploaded.name} · {len(data) / (1024 * 1024):.1f} MB")
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("ไฟล์ใหญ่กว่า 100 MB; กรุณาเลือกไฟล์ที่เล็กกว่าสำหรับเดโมออนไลน์")
    elif st.button("เริ่มตรวจวิเคราะห์", type="primary"):
        try:
            with st.spinner("กำลังตรวจภาพตัวอย่าง 48 ช่วงและคัดเฉพาะใบหน้าที่ชัดพอ..."):
                face_detector = load_face_detector()
                model_error = None
                try:
                    model_session = load_deepfake_model()
                except Exception:
                    model_session = None
                    model_error = "โหลดโมเดล Deepfake ไม่สำเร็จ; ระบบจะแสดงข้อมูลวิดีโอและเฟรมโดยไม่มีคะแนน AI"
                result = analyze_video(data, uploaded.name, face_detector, model_session)
            st.session_state["sentinel_result"] = result
            if model_error:
                st.warning(model_error)
            st.success("ตรวจวิเคราะห์เสร็จแล้ว")
        except Exception as exc:
            st.error(f"วิเคราะห์ไม่สำเร็จ: {exc}")

result = st.session_state.get("sentinel_result")
if result and result.get("version") != APP_VERSION:
    st.info("รายงานที่ค้างอยู่มาจากรุ่นก่อน กรุณากด ‘เริ่มตรวจวิเคราะห์’ อีกครั้งเพื่อใช้วิธีประเมินรุ่นล่าสุด")
    result = None
if result:
    st.subheader("สรุปผล")
    detection = result["deepfake_detection"]
    video = result["video"]
    sampling = result["sampling"]
    verdict_copy = {
        "MODEL_UNAVAILABLE": ("⚪", "ยังสรุปไม่ได้", "ตัวตรวจ AI เปิดไม่สำเร็จ จึงแสดงได้เฉพาะข้อมูลไฟล์และภาพตัวอย่าง"),
        "INCONCLUSIVE": ("🟡", "ผลยังไม่ชัด", "ภาพตัวอย่างให้สัญญาณไม่ตรงกัน ระบบจึงยังไม่เลือกข้าง ลองใช้คลิปต้นฉบับที่ชัดขึ้นและตรวจสอบแหล่งที่มาประกอบ"),
        "MODEL_SIGNAL_MANIPULATED": ("🟠", "มีสัญญาณที่ควรตรวจต่อ", "หลายภาพมีสัญญาณที่อาจเกี่ยวกับการสลับใบหน้า แต่ผลนี้ยังยืนยันไม่ได้ว่าเป็น Deepfake"),
        "MODEL_SIGNAL_NOT_MANIPULATED": ("🔵", "ยังไม่พบสัญญาณเด่น", "ภาพตัวอย่างที่ตรวจยังไม่พบสัญญาณชัด แต่ไม่ได้ยืนยันว่าคลิปเป็นของจริง"),
    }
    if detection["status"] == "INSUFFICIENT_FACE_FRAMES":
        icon, simple_title = "🟡", "ภาพใบหน้าสำหรับสรุปยังไม่พอ"
        simple_explanation = (
            f"วิเคราะห์จากคลิปเดียวได้ครับ รอบนี้พบใบหน้า {sampling['frames_with_detected_face']} จาก "
            f"{sampling['requested_frames']} ภาพตัวอย่าง และมีภาพชัดพอ {detection['frames_used_for_assessment']} ภาพ "
            f"(ต้องมีอย่างน้อย {detection['minimum_frames_required']}) "
            "ลองใช้ไฟล์ต้นฉบับที่ชัดขึ้น หรือคลิปที่เห็นใบหน้าใหญ่และสว่างกว่า"
        )
    else:
        icon, simple_title, simple_explanation = verdict_copy.get(
            detection["status"], ("⚪", "ยังสรุปไม่ได้", detection["assessment"])
        )
    with st.container(border=True):
        left, right = st.columns([2, 1])
        left.markdown(f"## {icon} {simple_title}")
        left.write(simple_explanation)
        left.caption("ตัวตรวจนี้มองหาการสลับใบหน้า ไม่ได้ตรวจเสียงหรือวิดีโอ AI ทุกชนิด และผลไม่ใช่ข้อพิสูจน์")
        right.metric("ภาพชัดพอที่ใช้สรุป", f"{detection['frames_used_for_assessment']} ภาพ")
        right.caption(f"คลิปเดียวใช้ได้ · ต้องมีภาพชัดพออย่างน้อย {detection['minimum_frames_required']} ภาพ")

    duration = video["duration_seconds_estimated"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ความยาวคลิป", f"{duration / 60:.1f} นาที" if duration is not None else "ไม่ทราบ")
    c2.metric("ภาพที่ตรวจได้", f"{sampling['readable_frames']} / {sampling['requested_frames']}")
    c3.metric("ภาพที่พบใบหน้า", str(sampling["frames_with_detected_face"]))
    c4.metric("ภาพที่ได้คะแนน AI", str(detection["frames_scored"]))

    st.write("### เฟรมที่ระบบดู")
    st.caption("ระบบเลือก 48 ช่วงกระจายตลอดคลิป คะแนนรายภาพเป็นข้อมูลประกอบ ภาพใบหน้าเล็กหรือไม่ชัดจะไม่ใช้สรุปผลรวม")
    scored_rows = [
        {
            "เวลา": row["time_seconds"],
            "คะแนนสัญญาณ*": row["model_score_manipulated_not_calibrated"],
            "ใช้สรุปผล": "ใช้" if row.get("used_for_assessment") else "ไม่ใช้",
            "ข้อสังเกต": "; ".join(row.get("quality_flags", [])) or "—",
        }
        for row in result["sampled_frames"]
        if row.get("model_score_manipulated_not_calibrated") is not None
    ]
    if scored_rows:
        chart = [{"เวลา (วินาที)": r["เวลา"], "คะแนนสัญญาณ*": r["คะแนนสัญญาณ*"]} for r in scored_rows]
        st.line_chart(chart, x="เวลา (วินาที)", y="คะแนนสัญญาณ*")
        st.caption("* คะแนน 0–1 เป็นตัวเลขภายในโมเดล ไม่ใช่เปอร์เซ็นต์ความเสี่ยงหรือความแม่นยำ")

    frame_table = []
    for row in result["sampled_frames"]:
        if row.get("read_status") != "ok":
            view_note = "อ่านภาพนี้ไม่สำเร็จ"
        elif row.get("model_score_manipulated_not_calibrated") is None:
            view_note = "ไม่พบใบหน้าที่โมเดลตรวจได้"
        elif row.get("used_for_assessment"):
            view_note = "ภาพชัดพอ ใช้ประกอบสรุป"
        else:
            view_note = "ภาพคุณภาพต่ำ ใช้เป็นข้อมูลประกอบเท่านั้น"
        score = row.get("model_score_manipulated_not_calibrated")
        signal = "—" if score is None else ("เอนไปทางปรับแต่ง" if score >= 0.55 else "ไม่เอนทางปรับแต่ง" if score <= 0.45 else "ก้ำกึ่ง")
        seconds = row.get("time_seconds")
        frame_table.append({
            "ช่วงเวลา": f"{int(seconds // 60):02d}:{int(seconds % 60):02d}" if seconds is not None else "—",
            "ใบหน้าที่พบ": row.get("face_count", 0),
            "สัญญาณจากโมเดล": signal,
            "นำไปสรุปผลไหม": "นำไปใช้" if row.get("used_for_assessment") else "ไม่ใช้",
            "เหตุผล/ข้อสังเกต": "; ".join(row.get("quality_flags", [])) or view_note,
        })
    st.dataframe(frame_table, use_container_width=True, hide_index=True)

    with st.expander("รายละเอียดเพิ่มเติมสำหรับตรวจสอบ"):
        st.json({
            "video": video,
            "sampling_summary": sampling,
            "detector": detection,
            "storage": result["storage"],
            "sha256": result["sha256"],
        })
        st.warning("\n".join(f"• {warning}" for warning in detection["limitations"]))

    json_payload = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
    st.download_button(
        "ดาวน์โหลดรายงาน JSON แบบละเอียด",
        data=json_payload,
        file_name="sentinel_analysis.json",
        mime="application/json",
    )
    st.download_button(
        "ดาวน์โหลดตารางหลักฐานรายเฟรม (CSV)",
        data=_csv_bytes(result),
        file_name="sentinel_frames.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "SENTINEL ช่วยคัดกรองเบื้องต้น คะแนนและการตรวจจับอาจคลาดเคลื่อน อย่าใช้ผลนี้กล่าวหาบุคคลหรือตัดสินว่าเรื่องใดเป็นข้อเท็จจริง"
)

