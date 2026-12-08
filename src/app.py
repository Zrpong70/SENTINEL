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
APP_VERSION = "Alpha 0.6 — AI video signals"
SAMPLE_COUNT = 16
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 5 * 60
MODEL_NAME = "SPLIT · MobileNetV3-Large (training-free scoring)"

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
            if str(assertion.get("label", "")).endswith("actions"):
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
        absent = any(term in lowered for term in ("no manifest", "manifest not found", "no c2pa", "not a c2pa"))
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
                "interpretation": "คะแนนดิบของสัญญาณภาพ ไม่ใช่เปอร์เซ็นต์หรือความน่าจะเป็น; รุ่นนี้ยังไม่ได้ปรับเกณฑ์ให้เหมาะกับคลิปทั่วไป",
                "scope": "ตรวจรูปแบบภาพและความต่อเนื่องระหว่างเฟรม ไม่วิเคราะห์ใบหน้า",
            },
            "content_credentials": _inspect_c2pa(temp_path),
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
.block-container {max-width: 1040px; padding: 1.1rem 1rem 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 12px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px;}
div[data-testid="stAlert"] {border-radius: 14px;}
@media (max-width: 640px) {
  .block-container {padding: .8rem .7rem 2rem;}
  h1 {font-size: 1.7rem !important;}
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ SENTINEL")
st.caption("ตรวจสัญญาณการสร้างหรือแก้ไขวิดีโอด้วย AI · รุ่นทดลอง")
st.info(
    "อัปโหลดคลิปเดียว ระบบจะตรวจข้อมูลไฟล์ ประวัติ Content Credentials (ถ้ามี) "
    "และสัญญาณภาพจาก 16 ช่วงทั่วคลิป โดยไม่ตรวจใบหน้าคน"
)
with st.expander("ผลนี้บอกอะไรได้บ้าง?"):
    st.write(
        "SPLIT ช่วยคัดกรองรูปแบบภาพที่อาจเกี่ยวข้องกับวิดีโอ AI แต่ไม่ได้ตรวจจับการตัดต่อทุกชนิด "
        "และคะแนนยังไม่ได้ปรับเทียบกับคลิปทั่วไป ส่วน Content Credentials แสดงเฉพาะประวัติที่มีการบันทึกและเซ็นกำกับไว้ "
        "การไม่พบข้อมูลไม่ใช่หลักฐานว่าไม่เคยแก้ไข"
    )
    st.write(
        "คลิปถูกประมวลผลบนเซิร์ฟเวอร์ชั่วคราว ไม่บันทึกวิดีโอหรือรายงานลง Supabase "
        "และลบไฟล์ชั่วคราวหลังตรวจเสร็จ กรุณาใช้คลิปที่คุณมีสิทธิ์วิเคราะห์"
    )
    st.markdown(
        "วิธีตรวจภาพ: [SPLIT](https://github.com/mldljyh/SPLIT) · "
        "[Content Credentials / C2PA](https://spec.c2pa.org/specifications/specifications/2.5/specs/ContentCredentials.html)"
    )

uploaded = st.file_uploader(
    "เลือกไฟล์วิดีโอ",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    max_upload_size=100,
)
if uploaded is not None:
    data = uploaded.getvalue()
    st.write(f"**ไฟล์:** {uploaded.name} · {format_file_size(len(data))}")
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("ไฟล์ใหญ่เกิน 100 MB")
    elif st.button("เริ่มตรวจคลิป", type="primary", width="stretch"):
        st.session_state.pop("sentinel_result", None)

        def load_model_with_spinner():
            with st.spinner("กำลังเตรียมตัวตรวจภาพครั้งแรก..."):
                return load_split_detector()

        try:
            with st.spinner("กำลังอ่านข้อมูลคลิป ตรวจประวัติไฟล์ และวิเคราะห์ภาพตัวอย่าง..."):
                result = analyze_video(data, uploaded.name, model_loader=load_model_with_spinner)
            st.session_state["sentinel_result"] = result
            st.success("ตรวจเสร็จแล้ว")
        except Exception as exc:
            st.error(f"ตรวจคลิปไม่สำเร็จ: {exc}")

result = st.session_state.get("sentinel_result")
if result and result.get("version") != APP_VERSION:
    st.info("รายงานเดิมมาจากรุ่นก่อน กรุณากดเริ่มตรวจคลิปอีกครั้ง")
    result = None

if result:
    st.subheader("สรุปผล")
    split = result["ai_video_signal"]
    credentials = result["content_credentials"]
    if split.get("score") is None:
        status = split.get("status")
        video_counts = result.get("video", {})
        decoded_count = video_counts.get("sampled_frames", 0)
        requested_count = video_counts.get("sampled_frames_requested", 0)
        if status == "insufficient_frames":
            minimum = split.get("minimum_frames_required", 3)
            st.warning(
                f"คำนวณสัญญาณ SPLIT ไม่ได้: อ่านเฟรมสำเร็จ {decoded_count} จาก {requested_count} เฟรม; "
                f"ต้องมีอย่างน้อย {minimum} เฟรม"
            )
        elif status == "model_unavailable":
            st.warning("คำนวณสัญญาณ SPLIT ไม่ได้ เพราะโหลดโมเดลไม่สำเร็จ")
        elif status == "inference_failed":
            st.warning("คำนวณสัญญาณ SPLIT ไม่สำเร็จระหว่างประมวลผลโมเดล")
        else:
            st.warning("ไม่มีคะแนนสัญญาณ SPLIT สำหรับคลิปนี้")
        if split.get("error"):
            st.caption(f"รายละเอียด: {split['error']}")
        st.caption("สถานะนี้บอกข้อจำกัดในการคำนวณสัญญาณภาพ ไม่ได้ตัดสินว่าคลิปจริงหรือถูกดัดแปลง")
    else:
        st.metric("คะแนนสัญญาณภาพจาก SPLIT", f"{split['score']:.6g}")
        st.caption(split["interpretation"])

    credential_status = {
        "found": "พบประวัติ Content Credentials",
        "found_with_notes": "พบประวัติ แต่มีข้อสังเกตจากการตรวจ",
        "not_found": "ไม่พบ Content Credentials ในไฟล์",
        "unavailable": "ตรวจประวัติไฟล์ไม่ได้",
    }.get(credentials["status"], "ยังสรุปประวัติไฟล์ไม่ได้")
    with st.container(border=True):
        st.markdown(f"### 🧾 {credential_status}")
        st.write(credentials["note"])
        if credentials.get("claim_generator"):
            st.write(f"**เครื่องมือที่ระบุ:** {credentials['claim_generator']}")
        if credentials.get("title"):
            st.write(f"**ชื่อรายการ:** {credentials['title']}")
        actions = credentials.get("actions") or []
        if actions:
            st.write("**กิจกรรมที่บันทึกไว้:**")
            st.dataframe(actions, width="stretch", hide_index=True)
        if credentials.get("validation_status"):
            st.json(credentials["validation_status"])

    video = result["video"]
    duration = video.get("duration_seconds_estimated")
    c1, c2, c3 = st.columns(3)
    c1.metric("ความยาว", f"{duration:.1f} วินาที" if duration is not None else "ไม่ทราบ")
    c2.metric("ขนาดภาพ", f"{video['width']} × {video['height']}")
    c3.metric("เฟรมที่ตรวจ", f"{video['sampled_frames']} ช่วง")

    with st.expander("ข้อมูลไฟล์และค่า SHA-256"):
        st.json({
            "FPS": video["fps_reported_by_container"],
            "จำนวนเฟรมตามไฟล์": video["frame_count_reported_by_container"],
            "codec": video["codec_fourcc_reported_by_opencv"],
            "ค่าแสงเฉลี่ย": video["brightness_mean_0_255"],
            "ความคมเฉลี่ย": video["sharpness_mean"],
            "SHA-256": result["sha256"],
        })
    st.dataframe(result["sampled_frames"], width="stretch", hide_index=True)
    st.download_button(
        "ดาวน์โหลดรายงาน JSON",
        data=json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="sentinel_analysis.json",
        mime="application/json",
        width="stretch",
    )
    st.download_button(
        "ดาวน์โหลดตารางภาพตัวอย่าง CSV",
        data=_csv_bytes(result),
        file_name="sentinel_sampled_frames.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption("SENTINEL เป็นเครื่องมือคัดกรองเบื้องต้น คะแนนไม่ใช่หลักฐานยืนยันว่าไฟล์จริงหรือปลอม")
