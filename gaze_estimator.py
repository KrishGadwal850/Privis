# gaze_estimator.py

import cv2
from collections import deque

from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions


# -----------------------------------
# Models
# -----------------------------------

FACE_LANDMARKER_MODEL = "face_landmarker.task"
BLAZEFACE_MODEL = "blaze_face_short_range.tflite"


# -----------------------------------
# Accuracy parameters (LOCK THESE)
# -----------------------------------

MIN_FACE_WIDTH = 120   # ~4 feet
MAX_FACE_WIDTH = 260   # ~2 feet

STARE_CONFIRM_FRAMES = 5

H_MIN, H_MAX = 0.35, 0.65
V_MIN, V_MAX = 0.30, 0.65


# -----------------------------------
# Create models
# -----------------------------------

def create_blazeface():
    return vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=BLAZEFACE_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=0.6
        )
    )


def create_landmarker():
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
    )


face_detector = create_blazeface()
face_landmarker = create_landmarker()

stare_history = deque(maxlen=STARE_CONFIRM_FRAMES)

_last_timestamp = 0
# -----------------------------------
# Gaze logic (UNCHANGED)
# -----------------------------------

def is_staring(face_roi, timestamp_ms):
    h, w, _ = face_roi.shape

    mp_image = Image(
        image_format=ImageFormat.SRGB,
        data=cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
    )

    result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.face_landmarks:
        return None

    mesh = [(int(l.x * w), int(l.y * h)) for l in result.face_landmarks[0]]

    left_eye_l, left_eye_r = mesh[33], mesh[133]
    right_eye_l, right_eye_r = mesh[362], mesh[263]
    left_iris, right_iris = mesh[468], mesh[473]

    left_eye_top, left_eye_bot = mesh[159], mesh[145]
    right_eye_top, right_eye_bot = mesh[386], mesh[374]

    def ratio(a, b, p):
        span = b - a
        return 0.5 if span <= 0 else (p - a) / span

    h_gaze = (
        ratio(left_eye_l[0], left_eye_r[0], left_iris[0]) +
        ratio(right_eye_l[0], right_eye_r[0], right_iris[0])
    ) / 2

    v_gaze = (
        ratio(left_eye_top[1], left_eye_bot[1], left_iris[1]) +
        ratio(right_eye_top[1], right_eye_bot[1], right_iris[1])
    ) / 2

    return (H_MIN < h_gaze < H_MAX) and (V_MIN < v_gaze < V_MAX)


# -----------------------------------
# PUBLIC API FOR screen.py
# -----------------------------------

def detect_stare(frame, bbox, timestamp_ms):
    """
    frame: full frame (BGR)
    bbox: MediaPipe bounding box
    timestamp_ms: from screen.py

    Returns: True / False
    """

    global stare_history, _last_timestamp
    if timestamp_ms <= _last_timestamp:
        timestamp_ms = _last_timestamp + 1

    _last_timestamp = timestamp_ms

    if not (MIN_FACE_WIDTH <= bbox.width <= MAX_FACE_WIDTH):
        stare_history.clear()
        return False

    x1, y1 = int(bbox.origin_x), int(bbox.origin_y)
    x2, y2 = x1 + int(bbox.width), y1 + int(bbox.height)

    face_roi = frame[y1:y2, x1:x2]

    if face_roi.size == 0:
        stare_history.clear()
        return False

    gaze = is_staring(face_roi, timestamp_ms)

    if gaze is None:
        stare_history.clear()
        return False

    stare_history.append(gaze)

    return (
        len(stare_history) == STARE_CONFIRM_FRAMES
        and all(stare_history)
    )
