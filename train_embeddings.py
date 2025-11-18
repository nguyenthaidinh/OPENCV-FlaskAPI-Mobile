import os
import cv2
import numpy as np
from deepface import DeepFace
import tkinter.messagebox
import time
from datetime import datetime
import unicodedata
import traceback
import sys
from tqdm import tqdm

# === Cấu hình ===
DATASET_PATH = "dataset"
EMBEDDINGS_PATH = "embeddings/embeddings.npz"
LOG_PATH = "embeddings/log.txt"
ERROR_LOG_PATH = "embeddings/error_log.txt"
MODEL_NAME = "ArcFace"
IMAGE_SIZE = (160, 160)

# chinh tieng viet 
def remove_tone(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text)
                   if unicodedata.category(c) != 'Mn')

def get_display_name(person_folder):
    name_txt = os.path.join(person_folder, "name.txt")
    if os.path.exists(name_txt):
        with open(name_txt, "r", encoding="utf-8") as f:
            return f.read().strip()
    return remove_tone(os.path.basename(person_folder))

def main():
    os.makedirs("embeddings", exist_ok=True)

    if not os.path.isdir(DATASET_PATH) or not os.listdir(DATASET_PATH):
        raise FileNotFoundError("❌ Dataset trống hoặc không tồn tại.")

    known_embeddings = []
    known_names = []
    person_count = 0
    image_count = 0
    new_persons = []
    all_images = []
    start_time = time.time()

    for person_folder in sorted(os.listdir(DATASET_PATH)):
        full_path = os.path.join(DATASET_PATH, person_folder)
        if not os.path.isdir(full_path):
            continue

        valid_images = [f for f in os.listdir(full_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not valid_images:
            continue

        person_name = get_display_name(full_path)
        new_persons.append(person_name)
        person_count += 1

        for img_file in valid_images:
            all_images.append((os.path.join(full_path, img_file), person_name))

    if not all_images:
        raise RuntimeError("❌ Không có ảnh nào để huấn luyện.")

    print(f"🔄 Đang xử lý {len(all_images)} ảnh từ {person_count} người...")

    for img_path, person_name in tqdm(all_images):
        try:
            img = cv2.imread(img_path)
            if img is None:
                raise ValueError("Không thể đọc ảnh.")
            img = cv2.resize(img, IMAGE_SIZE)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            embedding = DeepFace.represent(
                img_rgb,
                model_name=MODEL_NAME,
                enforce_detection=False
            )[0]["embedding"]

            known_embeddings.append(embedding)
            known_names.append(person_name)
            image_count += 1

        except Exception as e:
            print(f"⚠️ {img_path} - {e}")
            with open(ERROR_LOG_PATH, "a", encoding="utf-8") as ef:
                ef.write(f"{datetime.now()} | {img_path} | {e}\n")

    if image_count == 0:
        raise RuntimeError("❌ Không xử lý được ảnh nào.")

    np.savez_compressed(EMBEDDINGS_PATH, embeddings=known_embeddings, names=known_names)
    elapsed = round(time.time() - start_time, 2)

    with open(LOG_PATH, "a", encoding="utf-8") as f:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{now_str}]\n")
        f.write(f"Tổng người: {person_count}\n")
        f.write(f"Tổng ảnh: {image_count}\n")
        f.write(f"Danh sách: {', '.join(new_persons)}\n")
        f.write(f"Thời gian huấn luyện: {elapsed} giây\n")
        f.write("-" * 30 + "\n")

    try:
        tkinter.messagebox.showinfo(
            "Thông báo",
            f"✅ Huấn luyện thành công!\n🧍 Người: {person_count}\n📸 Ảnh: {image_count}\n⏱️ Thời gian: {elapsed} giây"
        )
    except:
        pass

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ [LỖI CHÍNH]: {e}")
        traceback.print_exc()
        input("Nhấn Enter để thoát...")
        sys.exit(2)
