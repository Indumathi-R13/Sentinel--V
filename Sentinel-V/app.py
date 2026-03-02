import cv2
import threading
import time
import queue
import winsound
import numpy as np
import os
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request
from dotenv import load_dotenv

load_dotenv()

from vision_agent import VisionAgent
from reasoning_agent import ReasoningAgent

app = Flask(__name__)

# ---------- GLOBAL STATE ----------
vision_agent = None
reasoning_agent = None

# Maxsize 1 ensures we only care about the LATEST frame
reasoning_queue = queue.Queue(maxsize=1)
result_queue = queue.Queue()

current_status = "STATUS: INITIALIZING"
last_ai_call_time = 0
cooldown_seconds = 3
analyzing_since = 0
analyzing_timeout_seconds = 12

# Reasoning Log & Stats
reasoning_log = []           # List of {timestamp, status, objects} dicts
max_log_entries = 100        # Keep last 100 entries
total_detections = 0         # Total objects detected count
total_shutdowns = 0          # Total shutdown triggers
emergency_stop_active = False  # Manual emergency stop flag
start_time = time.time()     # System uptime tracker

# ---------- ALARM ----------
def play_alarm():
    winsound.Beep(1000, 500)

# ---------- ADD LOG ENTRY ----------
def add_log_entry(status, objects=None):
    global reasoning_log
    entry = {
        "timestamp": datetime.now().strftime("%I:%M:%S %p"),
        "status": status,
        "objects": objects or []
    }
    reasoning_log.append(entry)
    if len(reasoning_log) > max_log_entries:
        reasoning_log = reasoning_log[-max_log_entries:]

# ---------- REASONING THREAD ----------
def reasoning_worker():
    global current_status
    while True:
        try:
            frame, detected_objects, timestamp = reasoning_queue.get(timeout=1)
            if frame is None: break

            temp_path = f"temp_eval_{int(timestamp)}.jpg"
            small = cv2.resize(frame, (320, 240))
            cv2.imwrite(temp_path, small)

            decision = reasoning_agent.analyze_image(temp_path, detected_objects)

            if os.path.exists(temp_path):
                os.remove(temp_path)

            result_queue.put((decision, timestamp, detected_objects))
            reasoning_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Worker Error: {e}")
            result_queue.put(("STATUS: ERROR", time.time(), []))

# ---------- VIDEO STREAM ----------
def generate_frames():
    global current_status, last_ai_call_time, analyzing_since
    global total_detections, total_shutdowns, emergency_stop_active

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        # Check for manual emergency stop
        if emergency_stop_active:
            current_status = "ACTION: SHUTDOWN (EMERGENCY STOP ACTIVATED)"

        ret, frame = cap.read()
        if not ret: break

        # 1. Local Vision Detection (YOLO)
        processed_frame, detected_objects = vision_agent.process_frame(frame)

        if detected_objects:
            total_detections += len(detected_objects)

        # 2. Check for AI Results
        try:
            while not result_queue.empty():
                decision, _, objects = result_queue.get_nowait()
                if not emergency_stop_active:
                    current_status = decision
                    add_log_entry(decision, objects)

                if "SHUTDOWN" in decision:
                    total_shutdowns += 1
                    threading.Thread(target=play_alarm, daemon=True).start()
        except queue.Empty:
            pass

        # 3. Trigger AI & Immediate Local Override
        if detected_objects and not emergency_stop_active:
            # Local rule check — instant response for vehicles
            local_check = reasoning_agent.analyze_scene(detected_objects)

            if "SHUTDOWN" in local_check:
                if current_status != local_check:
                    current_status = local_check
                    add_log_entry(local_check, detected_objects)
                    total_shutdowns += 1
                    threading.Thread(target=play_alarm, daemon=True).start()
            else:
                now = time.time()
                if (now - last_ai_call_time > cooldown_seconds) and reasoning_queue.empty():
                    try:
                        reasoning_queue.put_nowait((frame.copy(), detected_objects, now))
                        last_ai_call_time = now
                        current_status = "STATUS: ANALYZING..."
                        analyzing_since = now
                        add_log_entry("STATUS: ANALYZING...", detected_objects)
                    except queue.Full:
                        pass

        # 4. Watchdog: Fix stuck analyzing
        if "ANALYZING" in current_status and analyzing_since:
            if (time.time() - analyzing_since > analyzing_timeout_seconds):
                current_status = "STATUS: TIMEOUT - RETRYING"
                analyzing_since = 0
                add_log_entry("STATUS: TIMEOUT - RETRYING")

        # 5. Encode and Yield
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ---------- ROUTES ----------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def api_status():
    return jsonify({"status": current_status})

@app.route('/api/log')
def api_log():
    return jsonify({"log": reasoning_log[-50:]})  # Return last 50 entries

@app.route('/api/stats')
def api_stats():
    uptime_secs = int(time.time() - start_time)
    hours = uptime_secs // 3600
    minutes = (uptime_secs % 3600) // 60
    seconds = uptime_secs % 60
    return jsonify({
        "uptime": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
        "total_detections": total_detections,
        "total_shutdowns": total_shutdowns,
        "emergency_stop": emergency_stop_active
    })

@app.route('/api/emergency_stop', methods=['POST'])
def api_emergency_stop():
    global emergency_stop_active, current_status
    action = request.json.get("action", "toggle")

    if action == "activate":
        emergency_stop_active = True
        current_status = "ACTION: SHUTDOWN (EMERGENCY STOP ACTIVATED)"
        add_log_entry("⚠️ MANUAL EMERGENCY STOP ACTIVATED")
        threading.Thread(target=play_alarm, daemon=True).start()
    elif action == "release":
        emergency_stop_active = False
        current_status = "STATUS: CLEAR (Emergency Stop Released)"
        add_log_entry("✅ Emergency Stop Released — System Resuming")
    else:
        emergency_stop_active = not emergency_stop_active
        if emergency_stop_active:
            current_status = "ACTION: SHUTDOWN (EMERGENCY STOP ACTIVATED)"
            add_log_entry("⚠️ MANUAL EMERGENCY STOP ACTIVATED")
            threading.Thread(target=play_alarm, daemon=True).start()
        else:
            current_status = "STATUS: CLEAR (Emergency Stop Released)"
            add_log_entry("✅ Emergency Stop Released — System Resuming")

    return jsonify({"status": current_status, "emergency_stop": emergency_stop_active})

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    vision_agent = VisionAgent()
    reasoning_agent = ReasoningAgent()
    threading.Thread(target=reasoning_worker, daemon=True).start()
    print("\n🚀 Sentinel-V is LIVE at http://localhost:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True, use_reloader=False)