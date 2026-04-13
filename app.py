from flask import Flask, request, jsonify
import pandas as pd
from datetime import datetime, timedelta
import os

app = Flask(__name__)

# ===== CAMERA STATUS (PROTOTYPE VERIFICATION LAYER) =====
camera_status = {
    "active": False,
    "count": None,
    "confidence": "OFF",
    "last_update": None,
    "peak_today": 0
}

DATA_FILE = "data.csv"

# ===== CREATE CSV IF NOT EXISTS =====
if not os.path.exists(DATA_FILE):
    df = pd.DataFrame(columns=[
        "timestamp",
        "occupancy",
        "temperature",
        "humidity",
        "lighting"
    ])
    df.to_csv(DATA_FILE, index=False)


# ===== ULTRASONIC UPDATE (PRIMARY SOURCE) =====
@app.route("/update", methods=["POST"])
def update_data():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    ultrasonic_count = int(data.get("occupancy", 0))
    final_occupancy = ultrasonic_count

    # ----- AUTO-DEACTIVATE CAMERA IF STALE -----
    if camera_status["last_update"]:
        last = datetime.strptime(camera_status["last_update"], "%H:%M:%S")
        if (datetime.now() - last).seconds > 10:
            camera_status["active"] = False
            camera_status["confidence"] = "OFF"

    # ----- CAMERA VERIFICATION LOGIC -----
    if camera_status["active"] and camera_status["confidence"] == "HIGH":
        if camera_status["count"] is not None:
            if abs(camera_status["count"] - ultrasonic_count) <= 2:
                final_occupancy = camera_status["count"]

    # ----- STORE DATA -----
    new_row = {
        "timestamp": datetime.now(),
        "occupancy": final_occupancy,
        "temperature": data.get("temperature"),
        "humidity": data.get("humidity"),
        "lighting": data.get("lighting")
    }

    df = pd.read_csv(DATA_FILE)
    df.loc[len(df)] = new_row
    df.to_csv(DATA_FILE, index=False)

    print("[ULTRASONIC]", new_row)

    return jsonify({"status": "success"}), 200


# ===== CAMERA UPDATE (PROTOTYPE) =====
@app.route("/camera_update", methods=["POST"])
def camera_update():
    global camera_status

    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    cam_count = int(data.get("camera_count", 0))
    confidence = data.get("confidence", "LOW")

    camera_status["active"] = True
    camera_status["count"] = cam_count
    camera_status["confidence"] = confidence
    camera_status["last_update"] = datetime.now().strftime("%H:%M:%S")

    if cam_count > camera_status["peak_today"]:
        camera_status["peak_today"] = cam_count

    print("[CAMERA]", camera_status)

    return jsonify({"status": "camera data updated"}), 200


# ===== DASHBOARD DATA =====
@app.route("/data", methods=["GET"])
def get_data():
    df = pd.read_csv(DATA_FILE)
    return jsonify({
        "data": df.to_dict(orient="records"),
        "camera_active": camera_status["active"],
        "camera_confidence": camera_status["confidence"],
        "camera_peak_today": camera_status["peak_today"],
        "camera_verified": (
            camera_status["active"] and camera_status["confidence"] == "HIGH"
        )
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
