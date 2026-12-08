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
import streamlit as st

APP_NAME = "SENTINEL"
APP_VERSION = "Alpha 0.7 — AI video triage"
SAMPLE_COUNT = 16
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 5 * 60
MODEL_NAME = "SPLIT · MobileNetV3-Large (training-free scoring)"
AI_HEAD_PATH = Path(__file__).resolve().parents[1] / "models" / "ai_generated_video_head.json"
C2PA_EDIT_ACTIONS = {
    "c2pa.addedText",
    "c2pa.adjustedColor",
    "c2pa.changedSpeed",
    "c2pa.color_adjustments",
    "c2pa.cropped",
    "c2pa.deleted",
    "c2pa.drawing",
    "c2pa.dubbed",
    "c2pa.edited",
    "c2pa.filtered",
    "c2pa.mixed",
    "c2pa.modified",
    "c2pa.orientation",
    "c2pa.placed",
    "c2pa.remixed",
    "c2pa.removed",
    "c2pa.resized",
    "c2pa.translated",
    "c2pa.trimmed",
}

st.set_page_config(page_title="SENTINEL", page_icon="🛡️", layout="wide")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def _fourcc_name(value: float) -> str | None:
    code = int(value or 0)
    if code == 0:
        return None
    name = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
    return name or None


@st.cache_resource(show_spinner=False)
def load_split_detector():
    import timm
    import torch

    torch.set_num_threads(2)
    model = timm.create_model(
        "mobilenetv3_large_100",
        pretrained=True,
        features_only=True,
        out_indices=(-1,),
    )
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def load_ai_generation_head() -> dict | None:
    try:
        return json.loads(AI_HEAD_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _ai_generation_signal(features: np.ndarray, head: dict | None) -> dict:
    if not head:
        return {
            "status": "model_unavailable",
            "label": "ยังประเมินวิดีโอที่สร้างด้วย AI ไม่ได้",
            "signal_score": None,
        }
    expected = int(head.get("feature_dimension", 0))
    if features.size != expected:
        return {
            "status": "model_incompatible",
            "label": "โมเดลวิเคราะห์สัญญาณ AI ใช้กับคุณลักษณะภาพชุดนี้ไม่ได้",
            "signal_score": None,
        }
    try:
        mean = np.asarray(head["scaler_mean"], dtype=np.float64)
        scale = np.asarray(head["scaler_scale"], dtype=np.float64)
        coefficients = np.asarray(head["coefficients"], dtype=np.float64)
        intercept = float(head["intercept"])
        threshold = float(head["threshold"])
    except (KeyError, TypeError, ValueError):
        return {
            "status": "model_invalid",
            "label": "ไฟล์กำหนดค่าโมเดล AI ไม่สมบูรณ์",
            "signal_score": None,
        }
    if any(values.size != expected for values in (mean, scale, coefficients)):
        return {
            "status": "model_invalid",
            "label": "ไฟล์กำหนดค่าโมเดล AI ไม่สมบูรณ์",
            "signal_score": None,
        }
    normalized = (features.astype(np.float64, copy=False) - mean) / np.where(scale == 0, 1.0, scale)
    logit = float(np.dot(normalized, coefficients) + intercept)
    score = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
    flagged = score >= threshold
    calibration = head.get("calibration") or {}
    calibrated_ai_percent = None
    calibrated_threshold_ai_percent = None
    if calibration.get("domain") == "original_benchmark" and "slope" in calibration and "intercept" in calibration:
        calibration_slope = float(calibration["slope"])
        calibration_intercept = float(calibration["intercept"])
        calibrated_ai_percent = float(
            100.0 / (1.0 + np.exp(-np.clip(calibration_slope * score + calibration_intercept, -60.0, 60.0)))
        )
        calibrated_threshold_ai_percent = float(
            100.0 / (1.0 + np.exp(-np.clip(calibration_slope * threshold + calibration_intercept, -60.0, 60.0)))
        )
    return {
        "status": "ai_signal_detected" if flagged else "no_strong_ai_signal",
        "label": (
            "พบสัญญาณที่สอดคล้องกับวิดีโอที่สร้างด้วย AI"
            if flagged else "ยังไม่พบสัญญาณ AI เด่นจากโมเดลนี้"
        ),
        "signal_score": round(score, 6),
        "ai_generated_percent": round(calibrated_ai_percent, 1) if calibrated_ai_percent is not None else None,
        "real_video_percent": round(100.0 - calibrated_ai_percent, 1) if calibrated_ai_percent is not None else None,
        "threshold": threshold,
        "threshold_ai_percent": round(calibrated_threshold_ai_percent, 1) if calibrated_threshold_ai_percent is not None else None,
        "score_is_probability": False,
        "percent_is_benchmark_estimate": calibrated_ai_percent is not None,
        "model": head.get("model_name"),
        "validation": head.get("validation"),
        "reason": (
            "คะแนนเกินเกณฑ์คัดกรองที่ประเมินจากชุดสาธารณะแบบแยกผู้สร้าง; เป็นสัญญาณให้ตรวจต่อ ไม่ใช่ข้อพิสูจน์"
            if flagged else "คะแนนต่ำกว่าเกณฑ์คัดกรอง; โมเดลพลาดวิดีโอ AI ได้ และผลนี้ไม่ได้ยืนยันว่าวิดีโอถ่ายจริง"
        ),
        "scope": "คัดกรองวิดีโอที่สร้างด้วย AI ทั้งคลิปเทียบกับวิดีโอจริง; ไม่ตรวจการแก้ด้วย AI บางส่วน",
    }


def _split_score(model, frames_rgb: list[np.ndarray]) -> dict:
    if len(frames_rgb) < 3:
        return {
            "status": "insufficient_frames",
            "score": None,
            "frames_scored": len(frames_rgb),
            "minimum_frames_required": 3,
        }

    import torch

    normalized = []
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]
    for frame in frames_rgb:
        height, width = frame.shape[:2]
        if width > height:
            margin = int(width * 0.10)
            frame = frame[:, margin:max(margin + 1, width - margin)]
        else:
            margin = int(height * 0.10)
            frame = frame[margin:max(margin + 1, height - margin), :]
        resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        normalized.append((resized.astype(np.float32) / 255.0 - mean) / std)

    batch = np.stack(normalized, axis=0).transpose(0, 3, 1, 2).copy()
    tensor = torch.from_numpy(batch)
    with torch.inference_mode():
        feature_maps = model(tensor)
        if isinstance(feature_maps, (list, tuple)):
            feature_maps = feature_maps[-1]
        pooled = feature_maps.mean(dim=(-1, -2))
        spatial_spread = feature_maps.std(dim=(-1, -2))
        head_features = torch.cat((
            pooled.mean(dim=0),
            spatial_spread.mean(dim=0),
            pooled.std(dim=0),
            torch.abs(pooled[1:] - pooled[:-1]).mean(dim=0),
        )).cpu().numpy()
        ai_generation = _ai_generation_signal(head_features, load_ai_generation_head())
        # The last MobileNet feature map is converted to patch tokens [time, patches, channels].
        patches = feature_maps.permute(0, 2, 3, 1).reshape(feature_maps.shape[0], -1, feature_maps.shape[1])

        diffs_1 = patches[1:] - patches[:-1]
        length_1 = torch.linalg.vector_norm(diffs_1, ord=2, dim=-1).sum(dim=0)
        diffs_2 = patches[2:] - patches[:-2]
        length_2 = torch.linalg.vector_norm(diffs_2, ord=2, dim=-1).sum(dim=0)
        length_2 = (length_2 / 2.0) * (patches.shape[0] - 1) / (patches.shape[0] - 2)
        ttr_by_patch = (torch.log(length_1 + 1e-8) - torch.log(length_2 + 1e-8)) / np.log(2.0)
        mean_ttr = ttr_by_patch.mean()

        grid = int(patches.shape[1] ** 0.5)
        spatial = patches.reshape(patches.shape[0], grid, grid, patches.shape[-1])
        motion = spatial[1:] - spatial[:-1]
        grad_x = motion[:, :, :-1, :] - motion[:, :, 1:, :]
        grad_y = motion[:, :-1, :, :] - motion[:, 1:, :, :]
        lsmi = (
            torch.linalg.vector_norm(grad_x, ord=2, dim=-1).mean()
            + torch.linalg.vector_norm(grad_y, ord=2, dim=-1).mean()
        ) / 2.0
        score = torch.pow(mean_ttr, 8.0) * lsmi

    return {
        "status": "scored",
        "score": float(score.cpu().item()),
        "mean_temporal_roughness": float(mean_ttr.cpu().item()),
        "spatial_motion_incoherence": float(lsmi.cpu().item()),
        "frames_scored": int(patches.shape[0]),
        "patch_grid": grid,
        "ai_generation_signal": ai_generation,
    }


def _inspect_c2pa(path: str) -> dict:
    try:
        import c2pa

        settings = c2pa.Settings.from_dict({"verify": {"remote_manifest_fetch": False}})
        with c2pa.Context(settings) as context:
            with c2pa.Reader(path, context=context) as reader:
                report = json.loads(reader.json())
        active_id = report.get("active_manifest")
        manifests = report.get("manifests") or {}
        manifest = manifests.get(active_id, {}) if active_id else {}
        actions = []
        for assertion in manifest.get("assertions", []) or []:
            label = str(assertion.get("label", ""))
            if label.endswith("actions") or label.endswith("actions.v2"):
                data = assertion.get("data") or {}
                for action in data.get("actions", []) or []:
                    actions.append({
                        "action": action.get("action"),
                        "software_agent": action.get("softwareAgent"),
                        "when": action.get("when"),
                        "description": action.get("description"),
                    })
        validation = report.get("validation_status") or []
        return {
            "status": "found_with_notes" if validation else "found",
            "active_manifest": active_id,
            "claim_generator": manifest.get("claim_generator"),
            "title": manifest.get("title"),
            "actions": actions[:30],
            "validation_status": validation[:20],
            "note": "C2PA describes signed provenance information. A present credential does not prove that the video is truthful.",
        }
    except Exception as exc:
        message = str(exc).strip()
        lowered = message.lower()
        absent = any(term in lowered for term in (
            "no manifest",
            "manifest not found",
            "manifestnotfound",
            "manifest_not_found",
            "no jumbf data",
            "no c2pa",
            "not a c2pa",
        ))
        return {
            "status": "not_found" if absent else "unavailable",
            "active_manifest": None,
            "claim_generator": None,
            "title": None,
            "actions": [],
            "validation_status": [],
            "note": (
                "ไม่พบข้อมูล Content Credentials ในไฟล์นี้; นี่ไม่ได้ยืนยันว่าไม่เคยตัดต่อ"
                if absent else "ตัวตรวจประวัติไฟล์อ่านข้อมูลนี้ไม่ได้; จึงยังสรุปไม่ได้"
            ),
            "error": None if absent else message[:240],
        }


def _assess_editing(credentials: dict) -> dict:
    """Report recorded edit history without treating missing credentials as proof."""
    recorded_actions = [
        action.get("action")
        for action in credentials.get("actions", [])
        if action.get("action") in C2PA_EDIT_ACTIONS
    ]
    if credentials.get("status") == "found" and recorded_actions:
        return {
            "status": "recorded_edit",
            "label": "พบประวัติการแก้ไข",
            "reason": "Content Credentials บันทึกการเปลี่ยนแปลงไว้; ผลนี้ยืนยันเฉพาะประวัติที่มีการบันทึก",
            "actions": recorded_actions,
        }
    if credentials.get("status") == "found_with_notes" and recorded_actions:
        return {
            "status": "unverified_edit_record",
            "label": "พบรายการแก้ไข แต่ยืนยันประวัติไม่ได้",
            "reason": "Content Credentials มีข้อสังเกตในการตรวจ จึงยังยืนยันรายการนี้ไม่ได้",
            "actions": recorded_actions,
        }
    return {
        "status": "inconclusive",
        "label": "ยังยืนยันไม่ได้",
        "reason": "ไม่พบประวัติ Content Credentials ที่ยืนยันได้; การไม่มีประวัตินี้ไม่ได้แปลว่าไม่เคยแก้ไข",
        "actions": [],
    }


def analyze_video(
    data: bytes,
    filename: str,
    model=None,
    model_error: str | None = None,
    model_loader=None,
) -> dict:
    suffix = Path(filename).suffix or ".mp4"
    temp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = tmp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("เปิดวิดีโอไม่ได้ อาจเป็นไฟล์ที่ไม่รองรับหรือเสียหาย")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else None
        if frame_count <= 0:
            raise ValueError("ไม่พบจำนวนเฟรมที่อ่านได้")
        if duration is not None and duration > MAX_VIDEO_DURATION_SECONDS:
            raise ValueError("คลิปยาวเกิน 5 นาทีสำหรับเว็บตัวอย่าง")

        indices = np.unique(np.linspace(0, frame_count - 1, min(SAMPLE_COUNT, frame_count), dtype=int))
        sampled_frames: list[dict] = []
        frames_rgb: list[np.ndarray] = []
        brightness: list[float] = []
        sharpness: list[float] = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok or frame is None:
                sampled_frames.append({
                    "frame_index": int(index),
                    "time_seconds": round(float(index / fps), 3) if fps > 0 else None,
                    "read_status": "failed",
                })
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness.append(float(np.mean(gray)))
            sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames_rgb.append(frame_rgb)
            sampled_frames.append({
                "frame_index": int(index),
                "time_seconds": round(float(index / fps), 3) if fps > 0 else None,
                "read_status": "ok",
                "brightness_mean_0_255": round(brightness[-1], 2),
                "sharpness_laplacian_variance": round(sharpness[-1], 2),
            })
        if len(frames_rgb) < 3:
            split_result = _split_score(model, frames_rgb)
        elif model is None and model_loader is not None:
            try:
                model = model_loader()
            except Exception as exc:
                model_error = str(exc).strip()[:240]

        if len(frames_rgb) >= 3 and model is None:
            split_result = {
                "status": "model_unavailable",
                "score": None,
                "error": model_error,
            }
        elif len(frames_rgb) >= 3:
            try:
                split_result = _split_score(model, frames_rgb)
            except Exception as exc:
                split_result = {
                    "status": "inference_failed",
                    "score": None,
                    "error": str(exc).strip()[:240],
                }

        credentials = _inspect_c2pa(temp_path)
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
                "fps_reported_by_container": round(fps, 4),
                "frame_count_reported_by_container": frame_count,
                "duration_seconds_estimated": round(duration, 3) if duration is not None else None,
                "codec_fourcc_reported_by_opencv": _fourcc_name(cap.get(cv2.CAP_PROP_FOURCC)),
                "sampled_frames": len(frames_rgb),
                "sampled_frames_requested": len(indices),
                "sampled_frame_failures": len(indices) - len(frames_rgb),
                "brightness_mean_0_255": round(float(np.mean(brightness)), 2) if brightness else None,
                "sharpness_mean": round(float(np.mean(sharpness)), 2) if sharpness else None,
            },
            "ai_video_signal": {
                "model": MODEL_NAME,
                **split_result,
                "interpretation": "คะแนน SPLIT เป็นคะแนนดิบ ไม่ใช่เปอร์เซ็นต์หรือความน่าจะเป็น; ผลคัดกรอง AI แสดงแยกต่างหาก",
                "scope": "ตรวจรูปแบบภาพและความต่อเนื่องระหว่างเฟรม ไม่วิเคราะห์ใบหน้า",
            },
            "content_credentials": credentials,
            "editing_assessment": _assess_editing(credentials),
            "sampled_frames": sampled_frames,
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
    output = io.StringIO(newline="")
    rows = result.get("sampled_frames", [])
    fields = ["frame_index", "time_seconds", "read_status", "brightness_mean_0_255", "sharpness_laplacian_variance"]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


st.markdown("""
<style>
.block-container {max-width: 900px; padding: 2rem 1.25rem 3rem;}
h1 {font-size: 2rem !important; margin-bottom: .25rem;}
@media (max-width: 640px) {
  .block-container {padding: 1.25rem .8rem 2rem;}
  h1 {font-size: 1.7rem !important;}
}
</style>
""", unsafe_allow_html=True)

st.title("SENTINEL")
st.caption("ตรวจข้อมูลวิดีโอและสัญญาณภาพเบื้องต้น")
st.write("เลือกคลิปเพื่อเริ่มตรวจ")
st.caption("MP4, MOV, AVI, MKV หรือ WebM · ไม่เกิน 100 MB · ยาวไม่เกิน 5 นาที")
st.caption("วิดีโอประมวลผลบนเซิร์ฟเวอร์ชั่วคราวและลบหลังตรวจ")

uploaded = st.file_uploader(
    "วิดีโอ",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    max_upload_size=100,
    label_visibility="collapsed",
)

with st.expander("ขอบเขตของผลตรวจ"):
    st.write("เปอร์เซ็นต์เป็นค่าประมาณที่ปรับเทียบกับ benchmark ซึ่งมีคลิป AI/จริงใกล้เคียง 50/50; ไม่ใช่อัตราในประชากรจริงหรือข้อพิสูจน์")
    st.write("การทดสอบข้ามผู้สร้างพบ AI 44% ในคลิปต้นฉบับ และ 32% ในสำเนา Messenger ที่เป้าหมายแจ้งคลิปจริงผิด 5%; โมเดลจึงพลาด AI จำนวนมาก")
    st.write("ยังตรวจการตัดต่อทั่วไปหรือการแก้บางส่วนด้วย AI ไม่ได้")
    st.write("การไม่พบ Content Credentials ไม่ได้แปลว่าไฟล์ไม่เคยถูกแก้ไข")

if uploaded is not None:
    data = uploaded.getvalue()
    st.write(f"**ไฟล์:** {uploaded.name} · {format_file_size(len(data))}")
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("ไฟล์ใหญ่เกิน 100 MB")
    elif st.button("เริ่มตรวจ", type="primary", width="stretch"):
        st.session_state.pop("sentinel_result", None)

        def load_model_with_spinner():
            with st.spinner("กำลังเตรียมโมเดลครั้งแรก..."):
                return load_split_detector()

        try:
            with st.spinner("กำลังตรวจวิดีโอ..."):
                result = analyze_video(data, uploaded.name, model_loader=load_model_with_spinner)
            st.session_state["sentinel_result"] = result
        except Exception as exc:
            st.error(f"ตรวจวิดีโอไม่สำเร็จ: {exc}")

result = st.session_state.get("sentinel_result")
if result and result.get("version") != APP_VERSION:
    st.info("รายงานเดิมมาจากรุ่นก่อน กรุณาตรวจอีกครั้ง")
    result = None

if result:
    st.divider()
    st.header("ผลตรวจ")
    split = result["ai_video_signal"]
    credentials = result["content_credentials"]
    generation = split.get("ai_generation_signal") or {
        "status": "model_unavailable",
        "label": "ยังประเมินวิดีโอที่สร้างด้วย AI ไม่ได้",
        "reason": "ไม่มีผลจากตัวจำแนก AI",
    }

    st.subheader("วิดีโอนี้สร้างด้วย AI หรือไม่")
    if generation.get("ai_generated_percent") is not None:
        ai_pct = generation["ai_generated_percent"]
        real_pct = generation["real_video_percent"]
        st.markdown(
            f"""
            <div style="border:1px solid var(--primary-color); border-radius:16px;
                        padding:1.35rem 1.5rem; margin:.5rem 0 1rem;
                        background:var(--secondary-background-color);">
              <div style="font-size:1.05rem; opacity:.82;">โอกาสโดยประมาณที่สร้างด้วย AI ทั้งคลิป</div>
              <div style="font-size:clamp(3.4rem, 11vw, 6rem); font-weight:800;
                          line-height:1.05; letter-spacing:-.04em; margin:.2rem 0;">
                {ai_pct:.1f}%
              </div>
              <div style="font-size:1rem; opacity:.82;">แนวโน้มคลิปจริง {real_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if generation.get("status") == "ai_signal_detected":
            st.warning(generation["label"])
        else:
            st.info(generation.get("label", "ผลคัดกรอง AI"))
        if generation.get("reason"):
            st.caption(generation["reason"])
        threshold_score = generation.get("threshold")
        threshold_ai_pct = generation.get("threshold_ai_percent")
        if threshold_score is not None and threshold_ai_pct is not None:
            st.caption(
                f"เกณฑ์พบสัญญาณ AI เด่น: คะแนนดิบ ≥ {threshold_score:.3f} "
                f"(ประมาณ {threshold_ai_pct:.1f}% บน benchmark). ต่ำกว่าเกณฑ์หมายถึงยังไม่พบสัญญาณเด่น "
                "ไม่ใช่การยืนยันว่าเป็นคลิปจริง."
            )
        st.caption("เปอร์เซ็นต์เทียบชุด benchmark สาธารณะ; ไม่ใช่ความน่าจะเป็นจริงในทุกบริบท และไม่ครอบคลุมการตัดต่อทั่วไปหรือการแก้ AI บางช่วง")
    else:
        st.info(generation.get("label", "ยังประเมินไม่ได้"))
        if generation.get("reason"):
            st.caption(generation["reason"])

    editing = result.get("editing_assessment") or _assess_editing(result.get("content_credentials", {}))
    st.subheader("มีหลักฐานประวัติการแก้ไขหรือไม่")
    if editing["status"] == "recorded_edit":
        st.warning(editing["label"])
        st.caption(editing["reason"])
    elif editing["status"] == "unverified_edit_record":
        st.warning(editing["label"])
        st.caption(editing["reason"])
    else:
        st.info(editing["label"])
        st.caption(editing["reason"])

    st.subheader("มีการแก้บางส่วนด้วย AI หรือไม่")
    st.info("ยังตรวจจับการแก้เฉพาะบางส่วนด้วย AI ไม่ได้ โมเดลปัจจุบันประเมินเฉพาะวิดีโอที่สร้างด้วย AI ทั้งคลิป")
    validation = generation.get("validation")
    if validation:
        with st.expander("ประสิทธิภาพและขอบเขตของโมเดล AI"):
            st.write(
                f"ทดสอบแบบแยกผู้สร้างกับวิดีโอสาธารณะ {validation['videos']} คลิป "
                f"(AI {validation['ai_generated']} / จริง {validation['real']})"
            )
            st.write(
                f"ต้นฉบับ: AUROC {validation['original_auc']:.2f}; "
                f"พบ AI {validation['original_ai_recall_at_nested_5pct_target_fpr']:.0%}; "
                f"แจ้งคลิปจริงผิด {validation['original_observed_real_false_positive_rate']:.0%}"
            )
            st.write(
                f"สำเนา Messenger: AUROC {validation['messenger_auc']:.2f}; "
                f"พบ AI {validation['messenger_ai_recall_at_nested_5pct_target_fpr']:.0%}; "
                f"แจ้งคลิปจริงผิด {validation['messenger_observed_real_false_positive_rate']:.0%}"
            )
            st.caption(validation["caveat"])

    if split.get("score") is None:
        status = split.get("status")
        video_counts = result.get("video", {})
        decoded_count = video_counts.get("sampled_frames", 0)
        requested_count = video_counts.get("sampled_frames_requested", 0)
        if status == "insufficient_frames":
            minimum = split.get("minimum_frames_required", 3)
            st.warning(f"อ่านเฟรมได้ {decoded_count} จาก {requested_count}; ต้องมีอย่างน้อย {minimum} เฟรมเพื่อคำนวณคะแนน")
        elif status == "model_unavailable":
            st.warning("โหลดโมเดลไม่สำเร็จ จึงยังคำนวณคะแนนภาพไม่ได้")
        elif status == "inference_failed":
            st.warning("โมเดลหยุดทำงานระหว่างคำนวณคะแนนภาพ")
        else:
            st.warning("ไม่มีคะแนนภาพสำหรับคลิปนี้")
        if split.get("error"):
            with st.expander("รายละเอียดข้อผิดพลาด"):
                st.code(split["error"])
    else:
        st.metric("คะแนนภาพ (SPLIT)", f"{split['score']:.6g}")
        st.caption("คะแนนดิบ ยังไม่ใช่เปอร์เซ็นต์หรือความน่าจะเป็น และใช้ตัดสินคลิปเพียงลำพังไม่ได้")

    video = result["video"]
    duration = video.get("duration_seconds_estimated")
    st.subheader("ข้อมูลคลิป")
    c1, c2, c3 = st.columns(3)
    c1.metric("ความยาว", f"{duration:.1f} วินาที" if duration is not None else "ไม่ทราบ")
    c2.metric("ความละเอียด", f"{video['width']} × {video['height']}")
    c3.metric("เฟรมที่อ่านได้", f"{video['sampled_frames']} จาก {video['sampled_frames_requested']}")

    st.subheader("ประวัติไฟล์")
    credential_status = {
        "found": "พบ Content Credentials",
        "found_with_notes": "พบ Content Credentials แต่มีข้อสังเกต",
        "not_found": "ไม่พบ Content Credentials",
        "unavailable": "อ่าน Content Credentials ไม่ได้",
    }.get(credentials["status"], "ยังตรวจ Content Credentials ไม่ได้")
    credential_note = {
        "found": "ข้อมูลนี้บอกประวัติที่มีการบันทึกและเซ็นกำกับไว้ แต่ไม่ได้ยืนยันว่าเนื้อหาในคลิปเป็นความจริง",
        "found_with_notes": "ข้อมูลมีข้อสังเกตจากการตรวจลายเซ็น จึงควรอ่านรายละเอียดก่อนใช้ประกอบการพิจารณา",
        "not_found": "การไม่พบข้อมูลนี้ไม่ได้ยืนยันว่าไฟล์ไม่เคยถูกแก้ไข",
        "unavailable": "ตัวอ่านข้อมูลนี้ทำงานไม่สำเร็จ จึงยังสรุปประวัติไฟล์ไม่ได้",
    }.get(credentials["status"], credentials.get("note", ""))
    st.write(credential_status)
    st.caption(credential_note)
    if credentials.get("claim_generator"):
        st.write(f"โปรแกรมที่บันทึก: {credentials['claim_generator']}")
    if credentials.get("title"):
        st.write(f"ชื่อรายการ: {credentials['title']}")
    if credentials.get("actions"):
        with st.expander("กิจกรรมที่บันทึกไว้"):
            st.dataframe(credentials["actions"], width="stretch", hide_index=True)
    if credentials.get("validation_status"):
        with st.expander("รายละเอียดการตรวจลายเซ็น"):
            st.json(credentials["validation_status"])

    with st.expander("ข้อมูลทางเทคนิคและ SHA-256"):
        st.json({
            "FPS": video["fps_reported_by_container"],
            "จำนวนเฟรมตามไฟล์": video["frame_count_reported_by_container"],
            "codec": video["codec_fourcc_reported_by_opencv"],
            "ขนาดไฟล์": format_file_size(result["file_size_bytes"]),
            "แสงเฉลี่ย": video["brightness_mean_0_255"],
            "ความคมเฉลี่ย": video["sharpness_mean"],
            "SHA-256": result["sha256"],
        })

    frame_rows = [
        {
            "เฟรม": row.get("frame_index"),
            "เวลา (วินาที)": row.get("time_seconds"),
            "สถานะ": "อ่านได้" if row.get("read_status") == "ok" else "อ่านไม่ได้",
            "แสงเฉลี่ย": row.get("brightness_mean_0_255"),
            "ความคมชัด": row.get("sharpness_laplacian_variance"),
        }
        for row in result["sampled_frames"]
    ]
    st.subheader("เฟรมที่สุ่มอ่าน")
    st.dataframe(frame_rows, width="stretch", hide_index=True)

    download_json, download_csv = st.columns(2)
    with download_json:
        st.download_button(
            "ดาวน์โหลด JSON",
            data=json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="sentinel_analysis.json",
            mime="application/json",
            width="stretch",
        )
    with download_csv:
        st.download_button(
            "ดาวน์โหลด CSV",
            data=_csv_bytes(result),
            file_name="sentinel_sampled_frames.csv",
            mime="text/csv",
            width="stretch",
        )
