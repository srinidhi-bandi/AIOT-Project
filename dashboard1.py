import streamlit as st
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression
from streamlit_autorefresh import st_autorefresh
import os, time

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Smart Library – AI Assistant",
    layout="wide"
)

st_autorefresh(interval=3000, key="refresh")

BACKEND_URL = "http://127.0.0.1:5000/data"

# ================= CSS =================
st.markdown("""
<style>
header { visibility: hidden; height: 0px; }
div[data-testid="stToolbar"] { visibility: hidden; height: 0px; }
div[data-testid="stDecoration"] { visibility: hidden; height: 0px; }

html, body, .stApp {
    background: radial-gradient(circle at top, #0b1220, #020617 70%);
    color: #e5e7eb;
}

.block-container {
    padding-top: 0.4rem;
    padding-bottom: 0.2rem;
}

.ai-box {
    background: #020617;
    border-radius: 20px;
    padding: 22px;
    border: 2px solid rgba(34,211,238,0.7);
    text-align: center;
    animation: glow 3s ease-in-out infinite;
}

@keyframes glow {
  0% { box-shadow: 0 0 12px rgba(34,211,238,0.25); }
  50% { box-shadow: 0 0 26px rgba(34,211,238,0.45); }
  100% { box-shadow: 0 0 12px rgba(34,211,238,0.25); }
}

.ai-title {
    font-size: 12px;
    color: #67e8f9;
    letter-spacing: 1px;
}

.ai-main {
    font-size: 30px;
    font-weight: 900;
    margin-top: 6px;
}

.ai-desc {
    font-size: 14px;
    color: #cbd5f5;
    margin-top: 6px;
}

.status-chip {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 6px;
}

.metric {
    background: #020617;
    border-radius: 14px;
    padding: 12px;
    text-align: center;
    border: 1px solid rgba(99,102,241,0.35);
    box-shadow: 0 0 12px rgba(99,102,241,0.15);
}

.metric-label {
    font-size: 12px;
    color: #94a3b8;
}

.metric-value {
    font-size: 24px;
    font-weight: 800;
}

.divider {
    height: 1px;
    background: linear-gradient(
        to right,
        transparent,
        rgba(34,211,238,0.4),
        transparent
    );
    margin: 12px 0;
}

div[data-testid="stLineChart"] {
    background: #020617;
    border-radius: 14px;
    padding: 8px;
    border: 1px solid rgba(34,211,238,0.25);
}

.small {
    font-size: 12px;
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown("""
<h2 style="text-align:center; margin:0;">
SMART LIBRARY – AI ASSISTANT
</h2>
<p style="text-align:center; font-size:13px; color:#9ca3af; margin-top:2px;">
Helping students choose the best time to visit
</p>
""", unsafe_allow_html=True)

# ================= LOAD DATA FROM BACKEND =================
try:
    resp = requests.get(BACKEND_URL, timeout=2).json()
    df = pd.DataFrame(resp["data"])
    camera_active = resp["camera_active"]
    camera_confidence = resp["camera_confidence"]
    camera_peak_today = resp["camera_peak_today"]
    camera_verified = resp["camera_verified"]
except:
    st.error("Backend not reachable")
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
latest = df.iloc[-1]

# ================= VALUES =================
TOTAL = 30
occ = int(latest["occupancy"])
temp = round(latest["temperature"], 1)
hum = round(latest["humidity"], 1)
light = latest["lighting"]

def compute_seqi(o, t, h, l):
    occ_score = max(0, 100 - (o / TOTAL) * 100)
    temp_score = 100 if 22 <= t <= 28 else 60
    hum_score = 100 if 40 <= h <= 60 else 60
    light_score = {"Good":100, "Moderate":70, "Dim":40}.get(l, 50)
    return int(0.4*occ_score + 0.2*temp_score + 0.2*hum_score + 0.2*light_score)

seqi = compute_seqi(occ, temp, hum, light)
seqi_label = "Excellent" if seqi >= 80 else "Moderate" if seqi >= 60 else "Poor"

# ================= ML =================
df["hour"] = df["timestamp"].dt.hour
df["lighting_encoded"] = df["lighting"].map({"Dim":0,"Moderate":1,"Good":2})
df_ml = df.dropna()

pred = None
if len(df_ml) >= 6:
    X = df_ml[["hour","temperature","humidity","lighting_encoded","occupancy"]][:-1]
    y = df_ml["occupancy"].shift(-1)[:-1]
    model = LinearRegression().fit(X, y)
    pred = int(model.predict(X.iloc[-1:].values)[0])

# ================= AI DECISION =================
if pred is None:
    verdict = "ANALYSING DATA"
    color = "#facc15"
    explanation = "The system is collecting enough data to make reliable predictions."
elif pred < 0.6 * TOTAL:
    verdict = "YES — GOOD TIME TO VISIT"
    color = "#22c55e"
    explanation = "The library is expected to remain relatively empty in the next 30 minutes."
else:
    verdict = "NO — TRY LATER"
    color = "#ef4444"
    explanation = "The library is expected to become crowded soon."

# ================= AI BOX =================
st.markdown(f"""
<div class="ai-box">
    <span class="status-chip" style="background:{color}22; color:{color};">
        LIVE STATUS
    </span>
    <div class="ai-title">AI RECOMMENDATION</div>
    <div class="ai-main" style="color:{color};">{verdict}</div>
    <div class="ai-desc">{explanation}</div>
    <div class="small">
        Predicted occupancy (next 30 min): <b>{pred if pred else "--"} / {TOTAL}</b><br>
        Updated at {time.strftime('%H:%M:%S')}
    </div>
</div>
""", unsafe_allow_html=True)

# ================= METRICS =================
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
cols = st.columns(5)

def metric(col, label, value):
    col.markdown(f"""
    <div class="metric">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

metric(cols[0], "Occupancy", f"{occ}/{TOTAL}")
metric(cols[1], "SEQI", f"{seqi}/100 ({seqi_label})")
metric(cols[2], "Temperature", f"{temp} °C")
metric(cols[3], "Humidity", f"{hum} %")
metric(cols[4], "Lighting", light)

# ================= CAMERA STATUS =================
if camera_active:
    cam_color = "#22c55e" if camera_confidence == "HIGH" else "#f97316"
    cam_text = f"CAMERA ACTIVE • Confidence: {camera_confidence}"
else:
    cam_color = "#94a3b8"
    cam_text = "CAMERA OFF (Prototype)"

st.markdown(f"""
<div style="
    background:#020617;
    border-radius:12px;
    padding:8px;
    text-align:center;
    border:1px solid {cam_color}55;
    color:{cam_color};
    font-size:12px;
    margin-top:6px;
">
📷 {cam_text}
</div>
""", unsafe_allow_html=True)

if camera_verified:
    st.markdown("""
    <p style="text-align:center; font-size:11px; color:#22c55e;">
    ✔ Occupancy verified by camera
    </p>
    """, unsafe_allow_html=True)

st.markdown(f"""
<p style="text-align:center; font-size:12px; color:#94a3b8;">
Peak occupancy today (camera verified): <b>{camera_peak_today}</b>
</p>
""", unsafe_allow_html=True)

# ================= GRAPH =================
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("""
<h4 style="text-align:center; color:#67e8f9;">
LIBRARY OCCUPANCY PATTERN (TODAY)
</h4>
""", unsafe_allow_html=True)

today = df["timestamp"].dt.date == df["timestamp"].dt.date.max()
st.line_chart(df[today].set_index("timestamp")["occupancy"], height=140)

st.caption(
    "Camera-based people counting is used only as a verification layer and runs on a laptop webcam (prototype)."
)
