import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Smart Library Dashboard",
    layout="wide"
)
st_autorefresh(interval=3000, key="datarefresh")  # refresh every 3 seconds

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.main {
    background-color: #f6f8fb;
}

[data-testid="metric-container"] {
    background-color: white;
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
}

.ai-status {
    padding: 22px;
    border-radius: 16px;
    font-size: 26px;
    font-weight: 600;
    text-align: center;
    margin-bottom: 20px;
}

.ai-card {
    background-color: white;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    height: 100%;
}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown("""
<h1 style='text-align:center;'>📚 Smart Library Dashboard</h1>
<p style='text-align:center;color:gray;'>
AI-Based Library Occupancy & Environment Monitoring
</p>
""", unsafe_allow_html=True)

st.divider()

# ================= LOAD DATA =================
try:
    import os
    import time

    csv_path = os.path.join(os.getcwd(), "data.csv")

    df = pd.read_csv(csv_path)

    st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")

except:
    st.error("data.csv not found. Start ESP8266 + backend first.")
    st.stop()

if len(df) == 0:
    st.warning("Waiting for sensor data...")
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# ================= CURRENT VALUES =================
latest = df.iloc[-1]

TOTAL_SEATS = 30
occupancy = int(latest["occupancy"])
temperature = round(latest["temperature"], 1)
humidity = round(latest["humidity"], 1)
lighting = latest["lighting"]

# ================= SEQI =================
def compute_seqi(occ, temp, hum, light):
    occ_score = max(0, 100 - (occ / TOTAL_SEATS) * 100)
    temp_score = 100 if 22 <= temp <= 28 else 60
    hum_score = 100 if 40 <= hum <= 60 else 60
    light_score = {"Good": 100, "Moderate": 70, "Dim": 40}.get(light, 50)
    return int(0.4*occ_score + 0.2*temp_score + 0.2*hum_score + 0.2*light_score)

seqi = compute_seqi(occupancy, temperature, humidity, lighting)

# ================= ML PREDICTION =================
df["hour"] = df["timestamp"].dt.hour
df["lighting_encoded"] = df["lighting"].map({
    "Dim": 0,
    "Moderate": 1,
    "Good": 2
})

df = df.dropna()

predicted_occupancy = None

if len(df) >= 6:
    X = df[["hour", "temperature", "humidity", "lighting_encoded", "occupancy"]]
    y = df["occupancy"].shift(-1)
    X = X[:-1]
    y = y[:-1]

    model = LinearRegression()
    model.fit(X, y)

    latest_X = X.iloc[-1:].values
    predicted_occupancy = int(model.predict(latest_X)[0])

# ================= AI RECOMMENDATION =================
st.markdown("## 🤖 AI Recommendation")

if predicted_occupancy is None:
    st.warning("⚠️ AI prediction not ready yet")
else:
    if predicted_occupancy < 0.6 * TOTAL_SEATS:
        status_text = "✅ Best time to visit now"
        bg = "#dcfce7"
        border = "#16a34a"
    else:
        status_text = "⚠️ Better to visit later"
        bg = "#fff7ed"
        border = "#f97316"

    st.markdown(f"""
    <div class="ai-status" style="background:{bg}; border:2px solid {border};">
        {status_text}<br>
        <span style="font-size:18px;">
        🔮 Predicted occupancy (next 30 mins): <b>{predicted_occupancy}</b>
        </span>
    </div>
    """, unsafe_allow_html=True)

# ================= CURRENT CONDITIONS =================
st.markdown("## 📊 Current Library Conditions")

c1, c2, c3, c4 = st.columns(4)

c1.metric("📖 Occupancy", f"{occupancy} / {TOTAL_SEATS}")
st.progress(min(occupancy / TOTAL_SEATS, 1.0))

c2.metric("🌡 Temperature", f"{temperature} °C")
c3.metric("💧 Humidity", f"{humidity} %")
c4.metric("💡 Lighting", lighting)

# ================= SEQI DISPLAY =================
if seqi >= 80:
    s_status, s_color, s_bg = "Excellent", "#16a34a", "#ecfdf5"
elif seqi >= 60:
    s_status, s_color, s_bg = "Good", "#2563eb", "#eff6ff"
else:
    s_status, s_color, s_bg = "Poor", "#dc2626", "#fef2f2"

st.markdown(f"""
<div style="background:{s_bg}; padding:20px; border-radius:14px;
border-left:6px solid {s_color}; box-shadow:0 6px 14px rgba(0,0,0,0.08);">
<h3>⭐ Study Environment Quality Index</h3>
<p style="font-size:28px; font-weight:600; color:{s_color};">
{seqi} / 100 — {s_status}
</p>
<p style="color:#4b5563; font-size:14px;">
Composite score derived from occupancy, temperature, humidity, and lighting.
</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ================= HISTORICAL TRENDS =================
st.markdown("## 📈 Historical Trends")

left, right = st.columns(2)

with left:
    st.subheader("Library Occupancy Trend")
    st.line_chart(df.set_index("timestamp")["occupancy"])

with right:
    st.subheader("Study Quality Trend (SEQI)")
    df["SEQI"] = df.apply(
        lambda r: compute_seqi(r["occupancy"], r["temperature"], r["humidity"], r["lighting"]),
        axis=1
    )
    st.line_chart(df.set_index("timestamp")["SEQI"])
