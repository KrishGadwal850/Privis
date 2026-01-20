# facenet_embedder.py

import cv2
import numpy as np
import onnxruntime as ort
import os

MODEL_PATH = "FaceNet.onnx"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("FaceNet.onnx not found")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def get_embedding(face_img):
    face = cv2.resize(face_img, (160, 160))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32)

    face = face / 255.0
    face = (face - 0.5) / 0.5

    face = np.transpose(face, (2, 0, 1))
    face = np.expand_dims(face, axis=0)

    embedding = session.run(
        [output_name],
        {input_name: face}
    )[0][0]

    embedding /= np.linalg.norm(embedding)
    return embedding
