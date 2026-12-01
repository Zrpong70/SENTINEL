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
APP_VERSION = "Alpha 0.2 — Experimental"
MODEL_NAME = "DeepfakeGuard V2 · EfficientNet-B0 ONNX"
MODEL_REPO = "Samson5827/deepfakeguard-v2"
MODEL_REVISION = "1ad78199be614e8aa1a3c32535127f246eaaf250"
MODEL_FILE = "deepfakeguard_v2.onnx"
SAMPLE_COUNT = 12
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
INPUT_SIZE = 224

st.set_page_config(page_title="SENTINEL Alpha 0.2", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner=False)
def load_face_cascade() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError("OpenCV face detector could not be loaded")
    return cascade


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


def _largest_face(faces: np.ndarray) -> tuple[int, int, int, int] | None:
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda face: int(face[2]) * int(face[3]))
    return int(x), int(y), int(w), int(h)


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
    face_cascade: cv2.CascadeClassifier,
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

        indices = np.unique(
            np.linspace(0, frame_count - 1, num=min(sample_count, frame_count), dtype=int)
        )
        samples: list[dict] = []
        brightness_values: list[float] = []
        sharpness_values: list[float] = []
        contrast_values: list[float] = []
        sample_delta_values: list[float] = []
        fake_scores: list[float] = []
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

            detected = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )
            face_box = _largest_face(detected)
            face_area_ratio = None
            face_sharpness = None
            p_real: float | None = None
            quality_flags: list[str] = []
            model_used = False

            if face_box is None:
                quality_flags.append("ไม่พบใบหน้าด้านหน้าที่ตัวตรวจจับรองรับ")
            else:
                x, y, face_width, face_height = face_box
                face_area_ratio = float(face_width * face_height / max(width * height, 1))
                crop = _crop_face_with_margin(frame, face_box)
                if crop.size:
                    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    face_sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
                if len(detected) > 1:
                    quality_flags.append(f"พบ {len(detected)} ใบหน้า; โมเดลใช้ใบหน้าที่ใหญ่ที่สุด")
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
                    fake_scores.append(1.0 - p_real)
                    model_used = True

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
                "face_count": int(len(detected)),
                "largest_face_box_xywh": list(face_box) if face_box else None,
                "largest_face_area_ratio": round(face_area_ratio, 5) if face_area_ratio is not None else None,
                "face_sharpness_laplacian_variance": (
                    round(face_sharpness, 3) if face_sharpness is not None else None
                ),
                "model_score_real_not_calibrated": round(p_real, 5) if p_real is not None else None,
                "model_score_manipulated_not_calibrated": (
                    round(1.0 - p_real, 5) if p_real is not None else None
                ),
                "model_used": model_used,
                "quality_flags": quality_flags,
            })

        if not brightness_values:
            raise ValueError("อ่านเฟรมตัวอย่างไม่สำเร็จ")

        mean_fake = float(np.mean(fake_scores)) if fake_scores else None
        if model_session is None:
            detector_status = "MODEL_UNAVAILABLE"
            detector_assessment = "ยังไม่มีคะแนนจากโมเดล; ตรวจได้เฉพาะข้อมูลวิดีโอและเฟรม"
        elif len(fake_scores) < 3:
            detector_status = "INSUFFICIENT_FACE_FRAMES"
            detector_assessment = "ข้อมูลใบหน้าที่ใช้กับโมเดลมีไม่พอ จึงยังสรุปไม่ได้"
        elif mean_fake is not None and 0.45 <= mean_fake <= 0.55:
            detector_status = "INCONCLUSIVE"
            detector_assessment = "คะแนนเฉลี่ยอยู่ใกล้จุดกึ่งกลางของโมเดล จึงยังสรุปไม่ได้"
        elif mean_fake is not None and mean_fake > 0.55:
            detector_status = "MODEL_SIGNAL_MANIPULATED"
            detector_assessment = "คะแนนของโมเดลโน้มเอียงไปทางใบหน้าที่ถูกปรับแต่ง"
        else:
            detector_status = "MODEL_SIGNAL_NOT_MANIPULATED"
            detector_assessment = "โมเดลนี้ไม่พบสัญญาณเด่นของการปรับแต่งใบหน้าในตัวอย่างที่อ่านได้"

        warnings = [
            "เป็นโมเดลทดลองที่ฝึกจาก Celeb-DF v2 และมุ่งตรวจการสลับใบหน้า; อาจพลาดวิธีสร้างใหม่ การตัดต่อชนิดอื่น หรือวิดีโอที่ไม่เหมือนข้อมูลฝึก",
            "คะแนนของโมเดลไม่ใช่ความน่าจะเป็นที่ผ่านการปรับเทียบ และไม่ใช่หลักฐานยืนยันว่าไฟล์จริงหรือปลอม",
            "การตรวจใบหน้าใช้ Haar cascade ซึ่งอาจพลาดใบหน้าด้านข้าง ใบหน้าถูกบัง หรือภาพที่เบลอ/บีบอัดมาก",
            "รุ่นนี้ตรวจภาพเท่านั้น ไม่ได้ตรวจเสียง การซิงก์ปาก แหล่งที่มา หรือข้อมูล C2PA",
            "ค่าแสง ความคมชัด และความต่างระหว่างเฟรมเป็นข้อมูลประกอบ ไม่ได้ใช้ยืนยัน Deepfake",
        ]
        if len(fake_scores) < 3:
            warnings.append("มีเฟรมใบหน้าที่ให้คะแนนได้ต่ำกว่า 3 เฟรม; ควรถือผลโมเดลเป็นข้อมูลไม่เพียงพอ")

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
                "frames_scored": len(fake_scores),
                "mean_model_score_manipulated_not_calibrated": (
                    round(mean_fake, 5) if mean_fake is not None else None
                ),
                "median_model_score_manipulated_not_calibrated": (
                    round(float(np.median(fake_scores)), 5) if fake_scores else None
                ),
                "share_of_scored_faces_above_0_5": (
                    round(float(np.mean(np.asarray(fake_scores) >= 0.5)), 5)
                    if fake_scores else None
                ),
                "score_note": "The model card reports an 0.5 threshold for face crops. SENTINEL uses a 0.45–0.55 guard band for inconclusive results; these are not calibrated probabilities.",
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


st.title("🛡️ SENTINEL")
st.caption("Evidence-based Deepfake Media Analysis System · Alpha 0.2 Experimental")
st.warning(
    "ตัวตรวจ AI นี้เป็นรุ่นทดลอง ตรวจเฉพาะสัญญาณการปรับแต่งใบหน้าแบบที่คล้ายข้อมูลฝึก "
    "ผลไม่ใช่หลักฐานยืนยันว่าใครพูดหรือทำสิ่งใด และอาจผิดพลาดได้"
)
st.info(
    "วิดีโอจะถูกประมวลผลบนเซิร์ฟเวอร์ของแอปเพื่ออ่านเฟรม โมเดลถูกดาวน์โหลดจาก Hugging Face "
    "แต่ระบบไม่ส่งวิดีโอไปที่ Hugging Face และไม่บันทึกวิดีโอหรือผลลง Supabase ในรุ่นนี้ "
    "ไฟล์ชั่วคราวจะถูกลบหลังวิเคราะห์ โปรดใช้เฉพาะวิดีโอที่มีสิทธิ์และได้รับอนุญาต"
)
st.markdown(
    "โมเดลอ้างอิง: [DeepfakeGuard V2](https://huggingface.co/Samson5827/deepfakeguard-v2) "
    "(research/non-commercial) · ใช้เพื่อการเรียนรู้และทดลอง ไม่ใช้ตัดสินบุคคลหรือเป็นหลักฐานทางกฎหมาย"
)

uploaded = st.file_uploader(
    "เลือกวิดีโอที่คุณมีสิทธิ์ใช้งาน",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    max_upload_size=200,
)

if uploaded is not None:
    data = uploaded.getvalue()
    st.write(f"ไฟล์: **{uploaded.name}** · ขนาด: **{len(data):,} bytes**")
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("ไฟล์ใหญ่กว่า 200 MB; กรุณาเลือกไฟล์ที่เล็กกว่านี้")
    elif st.button("เริ่มตรวจวิเคราะห์", type="primary"):
        try:
            with st.spinner("กำลังโหลดโมเดลและตรวจเฟรมตัวอย่าง..."):
                face_cascade = load_face_cascade()
                model_error = None
                try:
                    model_session = load_deepfake_model()
                except Exception:
                    model_session = None
                    model_error = "โหลดโมเดล Deepfake ไม่สำเร็จ; ระบบจะแสดงข้อมูลวิดีโอและเฟรมโดยไม่มีคะแนน AI"
                result = analyze_video(data, uploaded.name, face_cascade, model_session)
            st.session_state["sentinel_result"] = result
            if model_error:
                st.warning(model_error)
            st.success("ตรวจวิเคราะห์เสร็จแล้ว")
        except Exception as exc:
            st.error(f"วิเคราะห์ไม่สำเร็จ: {exc}")

result = st.session_state.get("sentinel_result")
if result:
    st.subheader("ผลการวิเคราะห์")
    detection = result["deepfake_detection"]
    video = result["video"]
    sampling = result["sampling"]
    st.markdown(f"### {detection['assessment']}")
    st.caption(
        f"โมเดล: {detection['model']} · เฟรมใบหน้าที่ให้คะแนนได้: "
        f"{detection['frames_scored']} · สถานะ: {detection['status']}"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ความละเอียด", f"{video['width']} × {video['height']}")
    c2.metric("FPS ตามข้อมูลไฟล์", f"{video['fps_reported_by_container']:.2f}")
    c3.metric("จำนวนเฟรมตามข้อมูลไฟล์", f"{video['frame_count_reported_by_container']:,}")
    duration = video["duration_seconds_estimated"]
    c4.metric("ระยะเวลาโดยประมาณ", f"{duration:.2f} วินาที" if duration is not None else "ไม่ทราบ")

    d1, d2, d3 = st.columns(3)
    mean_fake = detection["mean_model_score_manipulated_not_calibrated"]
    d1.metric("คะแนนโมเดลทางฝั่งปรับแต่ง", f"{mean_fake:.3f}" if mean_fake is not None else "ไม่มีคะแนน")
    d2.metric("เฟรมที่อ่านได้", f"{sampling['readable_frames']} / {sampling['requested_frames']}")
    d3.metric("เฟรมที่มีคะแนนโมเดล", str(detection["frames_scored"]))

    st.write("**SHA-256 ของไฟล์**")
    st.code(result["sha256"])

    st.write("**คะแนนรายเฟรม**")
    scored_rows = [
        {
            "เวลา (วินาที)": row["time_seconds"],
            "คะแนนสัญญาณปรับแต่ง*": row["model_score_manipulated_not_calibrated"],
            "จำนวนใบหน้า": row["face_count"],
        }
        for row in result["sampled_frames"]
        if row.get("model_score_manipulated_not_calibrated") is not None
    ]
    if scored_rows:
        chart = [{"เวลา (วินาที)": r["เวลา (วินาที)"], "คะแนนสัญญาณปรับแต่ง*": r["คะแนนสัญญาณปรับแต่ง*"]} for r in scored_rows]
        st.line_chart(chart, x="เวลา (วินาที)", y="คะแนนสัญญาณปรับแต่ง*")
        st.caption("* เป็นคะแนนของโมเดลที่ยังไม่ได้ปรับเทียบ ไม่ใช่ความน่าจะเป็นว่าเป็น Deepfake")

    frame_table = []
    for row in result["sampled_frames"]:
        frame_table.append({
            "เฟรม": row["frame_index"],
            "เวลา (วินาที)": row["time_seconds"],
            "พบใบหน้า": row["face_count"],
            "พื้นที่ใบหน้า (%)": round(row["largest_face_area_ratio"] * 100, 2) if row.get("largest_face_area_ratio") is not None else None,
            "แสงเฉลี่ย": row.get("brightness_mean_0_255"),
            "ความคมชัด": row.get("sharpness_laplacian_variance"),
            "คะแนนปรับแต่ง*": row.get("model_score_manipulated_not_calibrated"),
            "คุณภาพ/ข้อสังเกต": "; ".join(row.get("quality_flags", [])) or "—",
        })
    st.dataframe(frame_table, use_container_width=True, hide_index=True)

    with st.expander("ดูรายละเอียดไฟล์และข้อจำกัด"):
        st.json({
            "video": video,
            "sampling_summary": sampling,
            "detector": detection,
            "storage": result["storage"],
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
    "SENTINEL เป็นเครื่องมือช่วยตรวจสอบเพื่อการศึกษา คะแนนโมเดลและค่าจากเฟรมอาจคลาดเคลื่อน "
    "อย่าใช้ผลนี้ตัดสินบุคคลหรือยืนยันข้อเท็จจริง"
)
