import streamlit as st
import cv2
import time
import numpy as np

from models.distance_model_midas import DistanceEstimator
from models.eyelevel_model import EyeLevelDetector
from models.blink_model import BlinkDetector
from utils.risk_calculator import calculate_risk


st.set_page_config(
    page_title="DeepSight Realtime Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_distance_estimator():
    return DistanceEstimator()


@st.cache_resource
def load_eyelevel_detector():
    return EyeLevelDetector()


@st.cache_resource
def load_blink_detector():
    return BlinkDetector()


distance_estimator = load_distance_estimator()
eyelevel_detector = load_eyelevel_detector()
blink_detector = load_blink_detector()


st.markdown("""
<style>
header[data-testid="stHeader"] {
    background: #050812;
}

[data-testid="stToolbar"] {
    display: none;
}

[data-testid="stDecoration"] {
    display: none;
}

[data-testid="stStatusWidget"] {
    display: none;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(73, 202, 255, 0.10), transparent 30%),
        radial-gradient(circle at bottom right, rgba(255, 91, 104, 0.08), transparent 30%),
        #050812;
    color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background: #070b12;
    border-right: 1px solid rgba(84, 202, 255, 0.18);
}

[data-testid="stSidebar"] * {
    color: #e7f6ff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.header-box {
    background: rgba(13, 20, 36, 0.88);
    border: 1px solid rgba(84, 202, 255, 0.15);
    border-radius: 22px;
    padding: 22px 28px;
    margin-bottom: 22px;
    box-shadow: 0 0 35px rgba(84, 202, 255, 0.08);
}

.logo-text {
    font-size: 28px;
    font-weight: 800;
    letter-spacing: 4px;
    color: #4fd3ff;
}

.logo-muted {
    color: #6c7f96;
}

.header-title {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 3px;
    color: #87a8ca;
    text-transform: uppercase;
}

.camera-placeholder {
    border: 1px solid rgba(84, 202, 255, 0.20);
    border-radius: 22px;
    height: 520px;
    display: flex;
    align-items: center;
    justify-content: center;
    background:
        linear-gradient(180deg, rgba(12, 20, 40, 0.95), rgba(5, 9, 20, 0.95));
    color: #70859f;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
}

.status-line {
    margin-top: 18px;
    font-size: 17px;
    font-weight: 600;
    color: #8ca7c3;
}

.metric-card {
    background: rgba(12, 22, 38, 0.96);
    border: 1px solid rgba(112, 143, 180, 0.18);
    border-left: 7px solid #4fd3ff;
    border-radius: 18px;
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 0 25px rgba(0, 0, 0, 0.22);
}

.metric-card-good {
    border-left-color: #4ee69b;
}

.metric-card-warn {
    border-left-color: #ffb347;
}

.metric-card-danger {
    border-left-color: #ff6572;
}

.metric-label {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #647991;
    margin-bottom: 8px;
}

.metric-value {
    font-size: 26px;
    font-weight: 800;
    color: #f6f9ff;
}

.metric-sub {
    font-size: 13px;
    color: #8ba1b8;
    margin-top: 4px;
}

.risk-card {
    background: rgba(35, 11, 15, 0.82);
    border: 1px solid rgba(255, 101, 114, 0.38);
    border-radius: 22px;
    padding: 24px;
    margin-top: 22px;
    box-shadow: 0 0 35px rgba(255, 70, 90, 0.10);
}

.risk-title-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.risk-title {
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #8399b0;
    text-transform: uppercase;
}

.risk-badge {
    border: 1px solid rgba(255, 101, 114, 0.55);
    border-radius: 9px;
    padding: 4px 10px;
    font-size: 14px;
    font-weight: 800;
    color: #ff8a94;
    text-transform: uppercase;
}

.risk-score {
    font-size: 52px;
    font-weight: 800;
    color: #ff7380;
    margin-top: 18px;
}

.risk-score span {
    font-size: 20px;
    color: #71859d;
}

.progress-bg {
    width: 100%;
    height: 8px;
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    margin: 14px 0 18px 0;
}

.progress-fill {
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #4ee69b, #ffb347, #ff6572);
}

.suggestion {
    color: #d7b2b5;
    font-size: 16px;
    line-height: 1.55;
    font-weight: 600;
}

.sidebar-logo {
    font-size: 26px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #4fd3ff;
    margin-bottom: 26px;
}

.sidebar-section-title {
    color: #536a82;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 24px;
}

.stButton > button {
    width: 100%;
    border-radius: 14px;
    border: 1px solid rgba(79, 211, 255, 0.35);
    background: rgba(79, 211, 255, 0.12);
    color: #e9fbff;
    font-weight: 800;
    padding: 0.8rem 1rem;
}

.stButton > button:hover {
    border-color: #4fd3ff;
    background: rgba(79, 211, 255, 0.22);
    color: white;
}

div[data-testid="stImage"] img {
    border-radius: 22px;
    border: 1px solid rgba(84, 202, 255, 0.22);
}
</style>
""", unsafe_allow_html=True)


def metric_card(label, value, sub="", status="good"):
    class_name = {
        "good": "metric-card metric-card-good",
        "warn": "metric-card metric-card-warn",
        "danger": "metric-card metric-card-danger",
        "neutral": "metric-card",
    }.get(status, "metric-card")

    return f"""
    <div class="{class_name}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """


def risk_card(risk_level, risk_score, suggestion):
    width = max(0, min(100, int(risk_score)))

    return f"""
    <div class="risk-card">
        <div class="risk-title-row">
            <div class="risk-title">Risk Level</div>
            <div class="risk-badge">{risk_level}</div>
        </div>
        <div class="risk-score">{risk_score}<span>/100</span></div>
        <div class="progress-bg">
            <div class="progress-fill" style="width: {width}%;"></div>
        </div>
        <div class="suggestion">{suggestion}</div>
    </div>
    """


def get_status_type(value, ok_values):
    if value in ok_values:
        return "good"
    if value in ["Detecting", "Waiting"]:
        return "neutral"
    return "danger"


st.sidebar.markdown(
    '<div class="sidebar-logo">DEEP<span style="color:#6c7f96;">SIGHT</span></div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div class="sidebar-section-title">Demo Mode</div>',
    unsafe_allow_html=True
)

# Product-style monitoring mode:
# - no fixed demo duration
# - prediction interval fixed at 1 second
# - 20-20-20 reminder accelerated to 1 minute for presentation/demo
interval = 1
reminder_trigger_seconds = 60

st.sidebar.caption("Continuous monitoring mode enabled.")
st.sidebar.caption("Prediction interval: fixed at 1 second.")
st.sidebar.caption("20-20-20 reminder: demo trigger after 1 minute.")

st.sidebar.markdown("<br>", unsafe_allow_html=True)
start_btn = st.sidebar.button("▶ Start monitoring")
reset_btn = st.sidebar.button("↻ Reset")

st.markdown("""
<div class="header-box">
    <div style="display:flex; align-items:center; justify-content:space-between;">
        <div class="logo-text">DEEP<span class="logo-muted">SIGHT</span></div>
        <div class="header-title">Screen Fatigue Risk Monitor — Continuous Demo</div>
        <div style="color:#536a82; font-weight:800;">● LIVE</div>
    </div>
</div>
""", unsafe_allow_html=True)


camera_col, metrics_col = st.columns([1.65, 1])

with camera_col:
    frame_placeholder = st.empty()
    status_placeholder = st.empty()

with metrics_col:
    st.markdown(
        '<div style="font-size:18px; font-weight:800; letter-spacing:3px; color:#536a82; text-transform:uppercase; margin-bottom:14px;">Live Metrics</div>',
        unsafe_allow_html=True
    )

    distance_card = st.empty()
    eyelevel_card = st.empty()
    blink_card = st.empty()
    screentime_card = st.empty()
    risk_placeholder = st.empty()


if not start_btn:
    frame_placeholder.markdown(
        '<div class="camera-placeholder">Click Start Monitoring<br>to begin realtime detection</div>',
        unsafe_allow_html=True
    )

    status_placeholder.markdown(
        '<div class="status-line">🔴 Waiting for webcam input</div>',
        unsafe_allow_html=True
    )

    distance_card.markdown(metric_card("Viewing Distance", "Waiting", "", "neutral"), unsafe_allow_html=True)
    eyelevel_card.markdown(metric_card("Eye Level", "Waiting", "", "neutral"), unsafe_allow_html=True)
    blink_card.markdown(metric_card("Blink Rate", "Waiting", "", "neutral"), unsafe_allow_html=True)
    screentime_card.markdown(metric_card("Screen Time", "0:00", "paused", "neutral"), unsafe_allow_html=True)
    risk_placeholder.markdown(risk_card("Waiting", 0, "Start monitoring to calculate fatigue risk."), unsafe_allow_html=True)


else:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Cannot access webcam. Please check camera permission or camera index.")

    else:
        last_prediction_time = 0

        last_screen_timer_update = time.time()
        active_screen_time = 0.0

        latest_distance_result = None

        latest_distance_cm = None
        latest_distance_status = "Detecting"
        latest_distance_face_box = None

        latest_eyelevel_status = "Detecting"
        latest_eyelevel_confidence = 0.0

        latest_blink_status = "Detecting"
        latest_blink_confidence = 0.0

        while True:
            ret, frame = cap.read()

            if not ret:
                st.error("Cannot read frame from webcam.")
                break

            current_time = time.time()
            delta_time = current_time - last_screen_timer_update
            last_screen_timer_update = current_time

            if current_time - last_prediction_time >= interval:
                distance_result = distance_estimator.estimate_from_frame(frame)
                latest_distance_result = distance_result

                # IMPORTANT: update distance result variables
                latest_distance_cm = distance_result.get("distance_cm")
                latest_distance_status = distance_result.get("status", "Detecting")
                latest_distance_face_box = distance_result.get("face_box")

                eyelevel_result = eyelevel_detector.predict(frame)
                latest_eyelevel_status = eyelevel_result["label"]
                latest_eyelevel_confidence = eyelevel_result["confidence"]

                blink_result = blink_detector.predict(frame)
                latest_blink_status = blink_result["label"]
                latest_blink_confidence = blink_result["confidence"]

                last_prediction_time = current_time

            face_detected = latest_distance_face_box is not None

            if face_detected:
                active_screen_time += delta_time

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if latest_distance_face_box is not None:
                x, y, w, h = latest_distance_face_box

                box_color = (79, 211, 255) if latest_distance_status == "OK" else (255, 101, 114)

                cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), box_color, 2)

                if latest_distance_cm is not None:
                    distance_overlay_text = f"{latest_distance_status} | MiDaS {latest_distance_cm:.1f} cm"
                else:
                    distance_overlay_text = f"{latest_distance_status}"

                cv2.putText(
                    frame_rgb,
                    distance_overlay_text,
                    (x, max(y - 12, 28)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    box_color,
                    2
                )

            overlay_y = 35

            face_text = "FACE DETECTED" if face_detected else "FACE NOT DETECTED"
            face_color = (79, 211, 255) if face_detected else (255, 101, 114)

            cv2.putText(
                frame_rgb,
                face_text,
                (20, overlay_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                face_color,
                2
            )

            overlay_y += 35

            if latest_eyelevel_status not in ["Detecting", "Face not detected"]:
                eyelevel_color = (255, 179, 71) if latest_eyelevel_status != "OK" else (78, 230, 155)

                cv2.putText(
                    frame_rgb,
                    f"EYE LEVEL: {latest_eyelevel_status.upper()} {latest_eyelevel_confidence:.2f}",
                    (20, overlay_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    eyelevel_color,
                    2
                )

                overlay_y += 35

            if latest_blink_status not in ["Detecting", "Face not detected"]:
                blink_color = (78, 230, 155) if latest_blink_status == "Normal" else (255, 101, 114)

                cv2.putText(
                    frame_rgb,
                    f"BLINK: {latest_blink_status.upper()} {latest_blink_confidence:.2f}",
                    (20, overlay_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    blink_color,
                    2
                )

            frame_placeholder.image(
                frame_rgb,
                channels="RGB",
                width="stretch"
            )

            if face_detected:
                status_placeholder.markdown(
                    '<div class="status-line">🟢 Webcam active — face detected, screen time running</div>',
                    unsafe_allow_html=True
                )
            else:
                status_placeholder.markdown(
                    '<div class="status-line">🟡 Webcam active — no face detected, screen time paused</div>',
                    unsafe_allow_html=True
                )

            distance_status_type = get_status_type(latest_distance_status, ["OK"])
            distance_value = latest_distance_status

            if latest_distance_result is not None:
                distance_confidence = latest_distance_result.get("confidence", 0.0)
                distance_source = latest_distance_result.get("source", "ResNet18 only")
                if latest_distance_cm is not None:
                    distance_sub = f"confidence {distance_confidence:.2f} | {distance_source} | MiDaS estimate {latest_distance_cm:.1f} cm"
                else:
                    distance_sub = f"confidence {distance_confidence:.2f} | {distance_source} | MiDaS estimate N/A"
            else:
                distance_sub = ""

            distance_card.markdown(
                metric_card("Viewing Distance", distance_value, distance_sub, distance_status_type),
                unsafe_allow_html=True
            )

            eye_status_type = get_status_type(latest_eyelevel_status, ["OK"])
            eye_value = latest_eyelevel_status
            eye_sub = f"confidence {latest_eyelevel_confidence:.2f}" if latest_eyelevel_confidence else ""

            eyelevel_card.markdown(
                metric_card("Eye Level", eye_value, eye_sub, eye_status_type),
                unsafe_allow_html=True
            )

            blink_status_type = get_status_type(latest_blink_status, ["Normal"])
            blink_value = latest_blink_status
            blink_sub = f"confidence {latest_blink_confidence:.2f}" if latest_blink_confidence else ""

            blink_card.markdown(
                metric_card("Blink Rate", blink_value, blink_sub, blink_status_type),
                unsafe_allow_html=True
            )

            screen_time_int = int(active_screen_time)
            minutes = screen_time_int // 60
            seconds = screen_time_int % 60

            timer_status = "running" if face_detected else "paused"
            timer_type = "good" if face_detected else "warn"

            screentime_card.markdown(
                metric_card("Screen Time", f"{minutes}:{seconds:02d}", timer_status, timer_type),
                unsafe_allow_html=True
            )

            risk_result = calculate_risk(
                latest_distance_status,
                latest_eyelevel_status,
                latest_blink_status,
                active_screen_time
            )

            risk_score = risk_result["risk_score"]
            risk_level = risk_result["risk_level"]
            suggestion = risk_result["suggestion"]

            if active_screen_time >= reminder_trigger_seconds:
                suggestion = (
                    "20-20-20 Demo Reminder: You have been detected in front of the screen for 1 minute. "
                    "For a real session, this reminder would normally appear after 20 minutes. "
                    "Please look away from the screen for 20 seconds. "
                    + suggestion
                )

            risk_placeholder.markdown(
                risk_card(risk_level, risk_score, suggestion),
                unsafe_allow_html=True
            )

            time.sleep(0.03)

        cap.release()
        status_placeholder.markdown(
            '<div class="status-line">🔴 Monitoring stopped</div>',
            unsafe_allow_html=True
        )