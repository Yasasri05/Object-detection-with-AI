import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
import matplotlib.pyplot as plt
import math
from telegram import Bot
from telegram.error import TelegramError
import threading
import asyncio

# ==============================
# TELEGRAM CONFIGURATION
# ==============================
TELEGRAM_BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN_HERE"
TELEGRAM_CHAT_ID = "YOUR_TELEGRAM_CHAT_ID_HERE"

async def send_telegram_alert(message):
    """Send SOS alert to Telegram"""
    try:
        bot = Bot(token="8388260400:AAGEBu2zQKJgIujrmDCl0lP_7HxoniVApQU")
        await bot.send_message(chat_id="5344576640", text=message)
        print(f"✅ Telegram alert sent: {message}")
    except TelegramError as e:
        print(f"❌ Failed to send Telegram alert: {e}")

def send_alert_async(message):
    """Send alert in a separate thread to avoid blocking video processing"""
    try:
        asyncio.run(send_telegram_alert(message))
    except Exception as e:
        print(f"Error in async alert: {e}")

# ==============================
# 1. Load YOLO model
# ==============================
model = YOLO("yolov8m.pt")

video_path = r"/Users/revanth/Documents/objectdection 2/v1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video not found, switching to webcam...")
    cap = cv2.VideoCapture(0)

# ==============================
# 2. Tracker
# ==============================
tracker = DeepSort(max_age=30, n_init=2)

# ==============================
# 3. Vehicle classes
# ==============================
VEHICLES = ['car', 'truck', 'bus', 'motorcycle']

# ==============================
# 4. Signal variables
# ==============================
signal_state = "RED"
last_switch_time = time.time()
green_duration = 5
last_emergency_alert_time = 0  # Track when we last sent an alert
emergency_alert_cooldown = 5  # Send alert every 5 seconds max

# ==============================
# 5. Analytics
# ==============================
vehicle_history = []
confidence_history = []

# ==============================
# 6. Speed calculation setup
# ==============================
track_positions = {}
FPS = cap.get(cv2.CAP_PROP_FPS)
if FPS == 0:
    FPS = 30

meter_per_pixel = 0.07# adjust

# ==============================
# 7. Main Loop
# ==============================
while True:
    ok, frame = cap.read()
    if not ok:
        break

    conf_sum = 0
    det_count = 0
    vehicle_count = 0
    emergency_detected = False
    emergency_speed = 0  # store emergency speed
    emergency_vehicle_type = ""  # store the type of emergency vehicle

    results = model(frame, conf=0.3)[0]
    detections = []

    # ==============================
    # Detection
    # ==============================
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls].lower()

        if label not in VEHICLES or conf < 0.5:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if (x2 - x1) * (y2 - y1) < 1500:
            continue

        detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

        conf_sum += conf
        det_count += 1

    # ==============================
    # Tracking + Speed
    # ==============================
    tracks = tracker.update_tracks(detections, frame=frame)

    for t in tracks:
        if not t.is_confirmed() or t.det_conf is None:
            continue

        x1, y1, x2, y2 = map(int, t.to_ltrb())
        det_label = (t.get_det_class() or "vehicle").lower()

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        speed_kmh = 0

        # SPEED CALCULATION
        if t.track_id in track_positions:
            prev_x, prev_y = track_positions[t.track_id]

            pixel_dist = math.hypot(center_x - prev_x, center_y - prev_y)
            meters = pixel_dist * meter_per_pixel
            speed_kmh = (meters * FPS) * 3.6

        track_positions[t.track_id] = (center_x, center_y)

        # ==============================
        # Emergency logic
        # ==============================
        if det_label in ["truck", "bus"]:
            label = "Emergency Vehicle"
            color = (0, 0, 255)
            emergency_detected = True
            emergency_speed = speed_kmh  # store latest emergency speed
            emergency_vehicle_type = det_label
        else:
            label = det_label
            color = (0, 255, 0)

        vehicle_count += 1

        # ✅ Show label + accuracy for ALL vehicles
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {t.det_conf:.2f}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # ==============================
    # 🚦 Signal Logic
    # ==============================
    current_time = time.time()

    if emergency_detected:
        signal_state = "GREEN"
        last_switch_time = current_time
        
        # ==============================
        # 📱 SEND TELEGRAM ALERT
        # ==============================
        if current_time - last_emergency_alert_time > emergency_alert_cooldown:
            alert_message = f"🚨 SOS ALERT 🚨\n\n⚠️ EMERGENCY VEHICLE DETECTED!\n\nVehicle Type: EMERGENCY VEHICLE\nSpeed: {emergency_speed:.1f} km/h\nTime: {time.strftime('%H:%M:%S')}"
            threading.Thread(target=send_alert_async, args=(alert_message,), daemon=True).start()
            last_emergency_alert_time = current_time
    else:
        if vehicle_count > 10:
            green_duration = 10
        elif vehicle_count > 5:
            green_duration = 7
        else:
            green_duration = 4

        if current_time - last_switch_time > green_duration:
            signal_state = "GREEN" if signal_state == "RED" else "RED"
            last_switch_time = current_time

    # ==============================
    # Draw SIGNAL
    # ==============================
    h, w = frame.shape[:2]

    circle_x = w - 50
    circle_y = 50

    if signal_state == "GREEN":
        cv2.circle(frame, (circle_x, circle_y), 15, (0, 255, 0), -1)
    else:
        cv2.circle(frame, (circle_x, circle_y), 15, (0, 0, 255), -1)

    cv2.putText(frame, signal_state,
                (circle_x - 110, circle_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    # ==============================
    # Top-left stats
    # ==============================
    avg_conf = (conf_sum / det_count) if det_count > 0 else 0

    cv2.putText(frame, f"Avg conf: {avg_conf:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ==============================
    # 🔥 Emergency Speed (BOTTOM LEFT)
    # ==============================
    if emergency_detected:
        cv2.putText(frame,
                    f"Emergency Speed: {emergency_speed:.1f} km/h",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)

    # ==============================
    # Save analytics
    # ==============================
    vehicle_history.append(vehicle_count)
    confidence_history.append(avg_conf)

    cv2.imshow("Smart Traffic System - Final", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ==============================
# Graphs
# ==============================
plt.plot(vehicle_history)
plt.title("Vehicle Count Over Time")
plt.show()

plt.plot(confidence_history)
plt.title("Confidence Over Time")
plt.show()