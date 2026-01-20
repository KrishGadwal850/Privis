# recognizer.py

import os
import subprocess
import numpy as np

from facenet_embedder import get_embedding


USER_EMBEDDINGS_PATH = "user_embeddings.npy"
ENROLL_SCRIPT = "enroll_user.py"
THRESHOLD = 0.62


# -----------------------------------
# Ensure user is enrolled (runtime)
# -----------------------------------

def _ensure_user_enrolled():
    if not os.path.exists(USER_EMBEDDINGS_PATH):
        print("[INFO] No user enrolled. Starting enrollment...")

        subprocess.run(
            ["python", ENROLL_SCRIPT],
            check=True
        )

    if not os.path.exists(USER_EMBEDDINGS_PATH):
        raise RuntimeError("Enrollment failed: embeddings not found")


_ensure_user_enrolled()


# -----------------------------------
# Load embeddings safely
# -----------------------------------

_user_embeddings = np.load(USER_EMBEDDINGS_PATH)

# 🔒 Backward compatibility (old single-vector files)
if _user_embeddings.ndim == 1:
    _user_embeddings = np.expand_dims(_user_embeddings, axis=0)

# Normalize
_user_embeddings /= np.linalg.norm(
    _user_embeddings, axis=1, keepdims=True
)


# -----------------------------------
# Recognition API
# -----------------------------------

def recognize(face_crop):
    emb = get_embedding(face_crop)

    scores = np.dot(_user_embeddings, emb)
    best_score = float(np.max(scores))

    if best_score >= THRESHOLD:
        return "USER", best_score
    else:
        return "OTHER", best_score
