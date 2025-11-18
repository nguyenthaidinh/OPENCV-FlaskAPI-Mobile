from flask import Flask, request, jsonify
import cv2
import numpy as np
from datetime import datetime
import os
from yolov8_face import load_model, recognize_from_image

app = Flask(__name__)

# Load YOLO model và embeddings
model, known_embeddings, known_names = load_model()

# File log
LOG_FILE = "attendance_log.txt"
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("")

@app.route('/')
def home():
    return "✅ Face Recognition API is running!"

@app.route('/detect-face', methods=['POST'])
def detect_face():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image part", "success": False})

        file = request.files['image']
        in_memory = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(in_memory, cv2.IMREAD_COLOR)

        name, box = recognize_from_image(img, model, known_embeddings, known_names)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        location = request.form.get('location', 'unknown')  # ✅ Nhận vị trí từ Flutter

        # Ghi log gồm thời gian, tên và vị trí
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{now}|{name}|{location}\n")

        return jsonify({
            "name": name,
            "time": now,
            "location": location,  # ✅ Trả về luôn
            "success": True
        })

    except Exception as e:
        import traceback
        return jsonify({
            "error": traceback.format_exc(),
            "success": False
        })

@app.route('/attendance-history', methods=['GET'])
def attendance_history():
    try:
        history = []
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) == 3:
                    time_str, name, location = parts
                elif len(parts) == 2:  # tương thích bản log cũ
                    time_str, name = parts
                    location = "unknown"
                else:
                    continue

                history.append({
                    "name": name,
                    "time": time_str,
                    "location": location
                })

        return jsonify({
            "history": history,
            "success": True
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False
        })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

