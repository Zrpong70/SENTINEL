from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

APP_NAME = "SENTINEL"
APP_VERSION = "Alpha 0.1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def analyze_video(data: bytes, filename: str, sample_count: int = 8) -> dict:
    suffix = Path(filename).suffix or ".mp4"
    temp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = tmp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("ไม่สามารถเปิดไฟล์วิดีโอได้ อาจเป็นไฟล์ที่ไม่รองรับหรือเสียหาย")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else None

        if frame_count <= 0:
            raise ValueError("ไม่พบจำนวนเฟรมที่อ่านได้ในไฟล์นี้")

        indices = np.linspace(0, max(frame_count - 1, 0),
                              num=min(sample_count, frame_count), dtype=int)
        brightness_values = []
        sharpness_values = []
        sampled = 0

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness_values.append(float(np.mean(gray)))
            sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            sampled += 1

        if sampled == 0:
            raise ValueError("อ่านเฟรมตัวอย่างไม่สำเร็จ")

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
                "fps": fps,
                "frame_count": frame_count,
                "duration_seconds": duration,
            },
            "sampling": {
                "requested_frames": int(len(indices)),
                "successfully_sampled_frames": sampled,
                "mean_brightness_0_255": float(np.mean(brightness_values)),
                "mean_laplacian_variance_sharpness": float(np.mean(sharpness_values)),
            },
            "deepfake_detection": {
                "status": "NOT_IMPLEMENTED",
                "message": "Alpha 0.1 ยังไม่มีโมเดล AI ตรวจจับ Deepfake",
            },
            "interpretation_warning": (
                "Metadata, brightness และ sharpness ไม่สามารถยืนยันความจริงหรือ Deepfake "
                "ของวิดีโอได้ เป็นเพียงข้อมูลเบื้องต้นของไฟล์"
            ),
        }
    finally:
        if cap is not None:
            cap.release()
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink(missing_ok=True)


st.set_page_config(page_title="SENTINEL Alpha 0.1", page_icon="🛡️", layout="wide")
st.title("🛡️ SENTINEL")
st.caption("Evidence-based Deepfake Media Analysis System · Alpha 0.1")
st.warning("รุ่นนี้ยังไม่มีโมเดล AI ตรวจจับ Deepfake ผลที่แสดงเป็นเพียงข้อมูลไฟล์และคุณลักษณะภาพเบื้องต้น")
st.info("หากใช้ผ่านเว็บที่ deploy แล้ว วิดีโอที่อัปโหลดจะถูกส่งไปประมวลผลบนเซิร์ฟเวอร์ของแอป รุ่นนี้ยังไม่บันทึกวิดีโอหรือผลวิเคราะห์ลง Supabase และลบไฟล์ชั่วคราวหลังประมวลผล โปรดอย่าอัปโหลดวิดีโอส่วนตัวหรือไฟล์ที่ไม่มีสิทธิ์ใช้")

uploaded = st.file_uploader(
    "เลือกวิดีโอที่คุณมีสิทธิ์ใช้งาน",
    type=["mp4", "mov", "avi", "mkv", "webm"],
)

if uploaded is not None:
    data = uploaded.getvalue()
    st.write(f"ไฟล์: **{uploaded.name}** · ขนาด: **{len(data):,} bytes**")
    if st.button("เริ่มวิเคราะห์", type="primary"):
        try:
            with st.spinner("กำลังอ่านวิดีโอและสุ่มตัวอย่างเฟรม..."):
                result = analyze_video(data, uploaded.name)
            st.session_state["sentinel_result"] = result
            st.success("วิเคราะห์ข้อมูลเบื้องต้นเสร็จแล้ว")
        except Exception as exc:
            st.error(f"วิเคราะห์ไม่สำเร็จ: {exc}")

result = st.session_state.get("sentinel_result")
if result:
    st.subheader("ผลการวิเคราะห์เบื้องต้น")
    video = result["video"]
    sampling = result["sampling"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ความละเอียด", f'{video["width"]} × {video["height"]}')
    c2.metric("FPS", f'{video["fps"]:.2f}')
    c3.metric("จำนวนเฟรม", f'{video["frame_count"]:,}')
    c4.metric("ระยะเวลา", f'{video["duration_seconds"]:.2f} s' if video["duration_seconds"] is not None else "ไม่ทราบ")

    st.write("**SHA-256**")
    st.code(result["sha256"])
    st.write("**ค่าจากเฟรมตัวอย่าง**")
    st.json(sampling)
    st.info(result["interpretation_warning"])
    st.write("**สถานะ Deepfake AI:** ยังไม่ได้ติดตั้งโมเดลตรวจจับ")

    payload = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
    st.download_button(
        "ดาวน์โหลดรายงาน JSON",
        data=payload,
        file_name="sentinel_analysis.json",
        mime="application/json",
    )

st.divider()
st.caption("SENTINEL เป็นเครื่องมือช่วยตรวจสอบ ไม่ใช่หลักฐานยืนยันตัวบุคคลหรือข้อเท็จจริง")
