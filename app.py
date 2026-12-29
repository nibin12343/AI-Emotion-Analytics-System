import os
from pathlib import Path

# Prefer D:\deepface_models on Windows when D: exists; otherwise use a local folder
if "DEEPFACE_HOME" not in os.environ:
    default_model_dir = (
        Path("D:/deepface_models")
        if Path("D:/").exists()
        else Path(__file__).resolve().parent / "deepface_models"
    )
    os.environ["DEEPFACE_HOME"] = str(default_model_dir)

import cv2
import streamlit as st
from deepface import DeepFace

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
EMOTION_COLORS = {
    'angry':    '#e74c3c',
    'disgust':  '#8e44ad',
    'fear':     '#e67e22',
    'happy':    '#f1c40f',
    'sad':      '#3498db',
    'surprise': '#1abc9c',
    'neutral':  '#95a5a6',
}
EMOTION_EMOJI = {
    'angry': '😠', 'disgust': '🤢', 'fear': '😨',
    'happy': '😄', 'sad': '😢', 'surprise': '😲', 'neutral': '😐',
}


def draw_face_box(frame, region, dominant_emotion):
    """Draw bounding box and emotion label on frame."""
    if not region or not isinstance(region, dict):
        return frame
    x = int(region.get('x', 0))
    y = int(region.get('y', 0))
    w = int(region.get('w', 0))
    h = int(region.get('h', 0))
    frame_h, frame_w = frame.shape[:2]

    if w <= 10 or h <= 10 or (w >= frame_w - 2 and h >= frame_h - 2):
        return frame

    color = (0, 220, 100)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label = dominant_emotion.capitalize()
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)

    # Keep label inside the frame when the face is near the top edge
    if y - th - 10 >= 0:
        label_y1, label_y2, text_y = y - th - 10, y, y - 6
    else:
        label_y1, label_y2, text_y = y, y + th + 10, y + th + 4

    cv2.rectangle(frame, (x, label_y1), (x + tw + 6, label_y2), color, -1)
    cv2.putText(
        frame, label, (x + 3, text_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2,
    )
    return frame


def make_emotion_card(dominant: str, confidence: float) -> str:
    """Return an HTML card showing the dominant emotion and confidence."""
    col = EMOTION_COLORS.get(dominant, '#00d4aa')
    emoji = EMOTION_EMOJI.get(dominant, '🙂')
    pct = max(0.0, min(float(confidence), 100.0))
    return f"""
    <div style="
        background:{col}18; border:2px solid {col}55; border-radius:16px;
        padding:28px 20px; text-align:center; margin-top:8px;
    ">
        <div style="font-size:4rem; line-height:1.1">{emoji}</div>
        <div style="font-size:1.8rem; font-weight:800; color:{col}; margin:10px 0 4px">
            {dominant.capitalize()}
        </div>
        <div style="font-size:0.9rem; color:#aaa; margin-bottom:10px">Confidence</div>
        <div style="
            background:#ffffff18; border-radius:30px; height:14px;
            width:100%; overflow:hidden; margin-bottom:8px;
        ">
            <div style="
                background:{col}; height:100%; width:{pct:.1f}%;
                border-radius:30px; transition:width 0.3s ease;
            "></div>
        </div>
        <div style="font-size:1.4rem; font-weight:700; color:{col}">{pct:.1f}%</div>
    </div>
    """


def main():
    st.set_page_config(page_title="AI Emotion Analytics", layout="wide", page_icon="🧠")

    st.markdown("""
    <style>
    .main-title {font-size:2rem; font-weight:700; color:#00d4aa; margin-bottom:0;}
    .sub-title  {font-size:1rem; color:#aaaaaa; margin-bottom:1rem;}
    .status-box {
        background:#1a1a2e; border-radius:8px; padding:10px 16px;
        color:#aaaaaa; font-size:0.9rem; margin-top:8px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-title">🧠 Real-Time AI Emotion Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Live facial expression recognition powered by DeepFace + TensorFlow</p>', unsafe_allow_html=True)

    st.sidebar.header("⚙️ Controls")
    run = st.sidebar.checkbox('▶ Start Camera', value=False)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Detects 7 emotions:**")
    for e in EMOTIONS:
        st.sidebar.markdown(
            f"<span style='color:{EMOTION_COLORS[e]}'>● {e.capitalize()}</span>",
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("📷 Live Video Stream")
        frame_window = st.empty()
    with col2:
        st.subheader("🎭 Detected Emotion")
        chart_window = st.empty()
        status_slot = st.empty()

    if not run:
        st.info("☝️ Check **▶ Start Camera** in the sidebar to begin emotion analytics.")
        return

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        st.error("❌ Cannot open webcam. Make sure it is connected and not in use.")
        return

    status_slot.markdown(
        '<div class="status-box">🔄 Initialising — stand by…</div>',
        unsafe_allow_html=True,
    )
    frame_skip = 0  # analyse every 3rd frame to keep UI responsive
    last_region = None
    last_dominant = None

    try:
        while run:
            success, frame = camera.read()
            if not success:
                st.error("❌ Lost webcam connection.")
                break

            frame_skip += 1
            frame_h, frame_w = frame.shape[:2]

            if frame_skip % 3 == 0:
                try:
                    results = DeepFace.analyze(
                        frame,
                        actions=['emotion'],
                        enforce_detection=False,
                        silent=True,
                    )
                    res = (
                        results[0]
                        if isinstance(results, list) and results
                        else (results if isinstance(results, dict) else None)
                    )
                    if res:
                        emotions_raw = res.get('emotion', {})
                        emotions = {k.lower(): float(v) for k, v in emotions_raw.items()}
                        dominant = str(res.get('dominant_emotion', 'neutral')).lower()
                        region = res.get('region', {})

                        face_conf = res.get('face_confidence', None)
                        rw = int(region.get('w', 0)) if isinstance(region, dict) else 0
                        rh = int(region.get('h', 0)) if isinstance(region, dict) else 0
                        face_detected = (
                            rw > 10
                            and rh > 10
                            and not (rw >= frame_w - 2 and rh >= frame_h - 2)
                            and (face_conf is None or face_conf > 0)
                        )

                        if face_detected:
                            last_region = region
                            last_dominant = dominant
                            confidence = emotions.get(dominant, 0.0)
                            chart_window.markdown(
                                make_emotion_card(dominant, confidence),
                                unsafe_allow_html=True,
                            )
                            status_slot.markdown(
                                '<div class="status-box">✅ Face detected — analysing emotions</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            last_region = None
                            last_dominant = None
                            status_slot.markdown(
                                '<div class="status-box">🔍 No face detected — position your face in the frame</div>',
                                unsafe_allow_html=True,
                            )

                except Exception as e:
                    status_slot.markdown(
                        f'<div class="status-box">⚠️ {str(e)[:120]}</div>',
                        unsafe_allow_html=True,
                    )

            if last_region and last_dominant:
                frame = draw_face_box(frame, last_region, last_dominant)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_window.image(frame_rgb, channels="RGB", use_container_width=True)
    finally:
        camera.release()


if __name__ == '__main__':
    main()
