# enroll_user.py

import os
import cv2
import numpy as np

from facenet_embedder import get_embedding

from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions


PHOTOS_DIR = "user_photos"
OUTPUT_FILE = "user_embeddings.npy"

FACE_MODEL_PATH = "blaze_face_short_range.tflite"
MIN_DETECTION_CONFIDENCE = 0.6


options = vision.FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
    min_detection_confidence=MIN_DETECTION_CONFIDENCE
)

detector = vision.FaceDetector.create_from_options(options)

embeddings = []

print("\n[INFO] Starting user enrollment")

if not os.path.exists(PHOTOS_DIR):
    raise RuntimeError("user_photos folder not found")

for filename in os.listdir(PHOTOS_DIR):
    if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img = cv2.imread(os.path.join(PHOTOS_DIR, filename))
    if img is None:
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_img = Image(image_format=ImageFormat.SRGB, data=img_rgb)

    result = detector.detect(mp_img)
    if not result.detections:
        continue

    best = max(
        result.detections,
        key=lambda d: d.bounding_box.width * d.bounding_box.height
    )

    b = best.bounding_box
    x1 = max(0, int(b.origin_x))
    y1 = max(0, int(b.origin_y))
    x2 = min(img.shape[1], x1 + int(b.width))
    y2 = min(img.shape[0], y1 + int(b.height))

    face = img[y1:y2, x1:x2]
    if face.size == 0:
        continue

    try:
        emb = get_embedding(face)
        embeddings.append(emb)
        print(f"[OK] {filename}")
    except Exception as e:
        print(f"[FAIL] {filename}: {e}")

detector.close()

if len(embeddings) < 5:
    raise RuntimeError("Not enough valid user samples")

np.save(OUTPUT_FILE, np.array(embeddings))
print(f"\n[INFO] Saved {len(embeddings)} embeddings to {OUTPUT_FILE}")
