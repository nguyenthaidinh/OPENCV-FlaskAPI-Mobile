from ultralytics import YOLO
from deepface import DeepFace
import numpy as np
import cv2
from sklearn.metrics.pairwise import cosine_similarity

def load_model():
    model = YOLO("weights/yolov8n-face.pt")
    data = np.load("embeddings/embeddings.npz", allow_pickle=True)
    return model, data["embeddings"], data["names"]

def recognize_from_image(frame, model, known_embeddings, known_names, sim_threshold=0.65):
    results = model.predict(frame, conf=0.5)
    boxes = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes is not None else []

    if len(boxes) == 0:
        return "Unknown", None

    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        face = frame[y1:y2, x1:x2]
        if face.size == 0 or face.shape[0] < 60 or face.shape[1] < 60:
            continue

        face_resized = cv2.resize(face, (160, 160))
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

        embedding = DeepFace.represent(face_rgb, model_name="ArcFace", enforce_detection=False)[0]["embedding"]
        embedding = np.array(embedding).reshape(1, -1)

        sims = cosine_similarity(embedding, np.array(known_embeddings))[0]
        max_index = np.argmax(sims)
        max_sim = sims[max_index]

        if max_sim >= sim_threshold:
            return known_names[max_index], box

    return "Unknown", None
