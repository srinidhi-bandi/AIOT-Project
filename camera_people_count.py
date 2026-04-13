import cv2
import time
import requests
from collections import deque

# ===== CONFIG =====
BACKEND_URL = "http://127.0.0.1:5000/camera_update"
CAMERA_SOURCE = 0        # Laptop webcam
FRAME_SAMPLE = 15        # Frames for confidence
SEND_INTERVAL = 5        # seconds

# ===== PEOPLE DETECTOR =====
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

cap = cv2.VideoCapture(CAMERA_SOURCE)

recent_counts = deque(maxlen=FRAME_SAMPLE)
last_sent = time.time()

print("[INFO] Camera people counting started (PROTOTYPE)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    people, _ = hog.detectMultiScale(
        gray,
        winStride=(8,8),
        padding=(8,8),
        scale=1.05
    )

    count = len(people)
    recent_counts.append(count)

    # ===== CONFIDENCE LOGIC =====
    if len(recent_counts) >= FRAME_SAMPLE:
        variation = max(recent_counts) - min(recent_counts)
        if variation <= 1:
            confidence = "HIGH"
        elif variation <= 3:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
    else:
        confidence = "WARMING"

    # ===== DISPLAY =====
    cv2.putText(frame, f"People: {count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f"Confidence: {confidence}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.imshow("Camera Occupancy (Prototype)", frame)

    # ===== SEND TO BACKEND =====
    if time.time() - last_sent > SEND_INTERVAL:
        payload = {
            "camera_count": count,
            "confidence": confidence,
            "source": "laptop_camera_prototype"
        }
        try:
            requests.post(BACKEND_URL, json=payload, timeout=1)
            print(f"[CAMERA] Sent count={count}, confidence={confidence}")
        except:
            print("[WARN] Backend not reachable")

        last_sent = time.time()

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
