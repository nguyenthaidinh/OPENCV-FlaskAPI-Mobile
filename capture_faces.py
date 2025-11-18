import cv2
import os
import time
import sys
import unicodedata
from ultralytics import YOLO
import winsound
import subprocess
import traceback

# === CẤU HÌNH ===
WEIGHT_PATH = "weights/yolov8n-face.pt"
DATASET_DIR = "dataset"
MAX_IMAGES = 20
DELAY_BETWEEN_SHOTS = 2.0
CONFIDENCE_THRESHOLD = 0.5
MIN_FACE_RATIO = 0.1
LOG_ERROR = False 

 # chinh tieng viet 
def normalize_name(text):
    text = ''.join(c for c in unicodedata.normalize('NFD', text)
                   if unicodedata.category(c) != 'Mn')
    return ''.join(c if c.isalnum() or c == '_' else '_' for c in text.replace(" ", "_"))

def main():
    if len(sys.argv) > 1:
        person_name = sys.argv[1]
    else:
        person_name = input("Nhập tên người cần thêm: ").strip()

    if not person_name:
        print("⚠️ Tên không hợp lệ. Thoát.")
        sys.exit()

    display_name = normalize_name(person_name)
    save_path = os.path.join(DATASET_DIR, display_name)
    os.makedirs(save_path, exist_ok=True)

    # Lưu tên gốc vào file
    with open(os.path.join(save_path, "name.txt"), "w", encoding="utf-8") as f:
        f.write(person_name)

    if not os.path.exists(WEIGHT_PATH):
        raise FileNotFoundError(f"Không tìm thấy mô hình: {WEIGHT_PATH}")
    model = YOLO(WEIGHT_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Không thể mở webcam.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    img_count = 0
    last_capture_time = 0
    last_message_time = 0
    message_display_duration = 2.0
    message = ""

    print(f"[INFO] Bắt đầu chụp ảnh cho: {person_name} ({display_name})")

    while img_count < MAX_IMAGES:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        results = model.predict(frame, conf=CONFIDENCE_THRESHOLD)
        boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes is not None else []

        if len(boxes) == 0:
            cv2.putText(frame, "Không phát hiện khuôn mặt", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            face = frame[y1:y2, x1:x2]

            if face.size != 0 and face.shape[0] > 50 and face.shape[1] > 50:
                face_area = (x2 - x1) * (y2 - y1)
                frame_area = frame.shape[0] * frame.shape[1]
                if face_area / frame_area > MIN_FACE_RATIO:
                    if time.time() - last_capture_time >= DELAY_BETWEEN_SHOTS:
                        face_resized = cv2.resize(face, (160, 160))
                        timestamp = int(time.time() * 1000)
                        img_path = os.path.join(save_path, f"{timestamp}.jpg")
                        cv2.imwrite(img_path, face_resized)

                        img_count += 1
                        last_capture_time = time.time()
                        message = f"Da luu:  {img_count}/{MAX_IMAGES}"
                        last_message_time = time.time()
                        print(message)
                        winsound.Beep(1000, 200)

        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(frame, f"Dang Them: {display_name}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if message and time.time() - last_message_time < message_display_duration:
            cv2.putText(frame, message, (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Auto Capture Face", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    winsound.Beep(1500, 400)

    if img_count == 0:
        raise RuntimeError("Không chụp được ảnh nào. Huấn luyện bị hủy.")

    print("🎉 Đã chụp đủ ảnh.")

    # Gọi huấn luyện
    print("[INFO] Đang huấn luyện hệ thống nhận diện khuôn mặt...")
    subprocess.run(['python', 'train_embeddings.py'], check=True)

    print("[DONE] Huấn luyện xong. Thoát sau 3 giây.")
    time.sleep(3)

# === Chạy chính ===
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ [LỖI] {e}")
        if LOG_ERROR:
            with open("logs/capture_error_log.txt", "a", encoding="utf-8") as log:
                log.write(f"{time.ctime()} | {e}\n")
        traceback.print_exc()
        input("Nhấn Enter để thoát...")
        sys.exit(2)
