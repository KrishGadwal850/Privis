# screen.py

import cv2
import time
import math

import config
from recognizer import recognize
from gaze_estimator import detect_stare
from tracker import update_faces
from alert_sound import play_alert, sleep_system

from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions


# -------------------------------------------------
# Face detector
# -------------------------------------------------

MODEL_PATH = "blaze_face_short_range.tflite"

options = vision.FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=0.4
)

detector = vision.FaceDetector.create_from_options(options)


# -------------------------------------------------
# Webcam
# -------------------------------------------------

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not access webcam")

start_time = time.time()
last_ts = 0

SOCIAL_DISTANCE_PX = 140


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

# -------------------------------------------------
# Label helper (NEW)
# -------------------------------------------------

def draw_tracking_box(frame, x1, y1, x2, y2, label):
    # Box color logic
    if label == "USER":
        box_color = config.USER_COLOR
        tag_color = config.USER_COLOR
        text_color = config.TEXT_COLOR_USER
        text = "USER"
    else:
        box_color = config.OTHER_COLOR
        tag_color = config.OTHER_COLOR
        text_color = config.TEXT_COLOR_OTHER
        text = "UNKNOWN"

    # Draw face box
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

    # Draw label below box
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = config.FONT_SCALE
    thickness = config.FONT_THICKNESS

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    cv2.rectangle(
        frame,
        (x1, y2),
        (x1 + tw + 6, y2 + th + 8),
        tag_color,
        -2
    )

    cv2.putText(
        frame,
        text,
        (x1 + 3, y2 + th + 3),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )



# -------------------------------------------------
# Screen-off escalation
# -------------------------------------------------

SCREEN_OFF_THRESHOLD = 5.0  # seconds
screen_off = 0.0
last_frame_time = time.time()

print("[INFO] Secure View running (screen_off enabled)")


# -------------------------------------------------
# Main loop
# -------------------------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    fh, fw, _ = frame.shape

    # ⏱️ real delta time
    current_time = time.time()
    delta_time = current_time - last_frame_time
    last_frame_time = current_time

    # MediaPipe timestamp
    ts = int((current_time - start_time) * 1000)
    if ts <= last_ts:
        ts = last_ts + 1
    last_ts = ts

    mp_image = Image(
        image_format=ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    result = detector.detect_for_video(mp_image, ts)
    detections = result.detections or []

    # =================================================
    # PASS 1 — FIND USER
    # =================================================

    user_present = False
    user_close = False
    user_center = None

    for det in detections:
        bbox = det.bounding_box
        area_ratio = (bbox.width * bbox.height) / (fw * fh)

        if area_ratio < config.FACE_CLOSE_RATIO:
            continue

        x1 = int(bbox.origin_x)
        y1 = int(bbox.origin_y)
        x2 = min(fw, x1 + int(bbox.width))
        y2 = min(fh, y1 + int(bbox.height))

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        label, _ = recognize(face_crop)

        if label == "USER":
            user_present = True
            user_close = True
            user_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            break

    # =================================================
    # PASS 2 — PROCESS OTHERS
    # =================================================

    other_centers = []
    gaze_confirmed = False
    # alert_played_this_frame = False

    for det in detections:
        bbox = det.bounding_box
        area_ratio = (bbox.width * bbox.height) / (fw * fh)

        if area_ratio < 0.005:
            continue

        if area_ratio < config.FACE_FAR_RATIO:
            distance = "FAR"
        elif area_ratio < config.FACE_CLOSE_RATIO:
            distance = "MID"
        else:
            distance = "CLOSE"

        x1 = int(bbox.origin_x)
        y1 = int(bbox.origin_y)
        x2 = min(fw, x1 + int(bbox.width))
        y2 = min(fh, y1 + int(bbox.height))

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        # Skip USER in pass 2
        label, _ = recognize(face_crop)
        if user_center and dist((cx, cy), user_center) < SOCIAL_DISTANCE_PX:
            if label == "USER":
                draw_tracking_box(frame, x1, y1, x2, y2, label)
                continue

        gaze = detect_stare(frame, bbox, ts)

        # Sitting together → ignore
        if distance == "CLOSE" and user_close:
            if dist((cx, cy), user_center) < SOCIAL_DISTANCE_PX:
                gaze = False

        if gaze:
            other_centers.append((cx, cy))
            gaze_confirmed = True

            # HARD ALERT (only case screen_off should increase)
            if distance == "CLOSE" and not user_present:
                alert_played = play_alert()

                if alert_played:
                    screen_off += 1
                    # alert_played_this_frame = True
                    print("Screen timer ",screen_off)

                    if screen_off >= SCREEN_OFF_THRESHOLD:
                        print("[SECURITY] Screen-off threshold reached. Sleeping Mac.")
                        sleep_system()
                        screen_off = 0.0

                break  # stop face loop for this frame

        # Draw
        # cv2.rectangle(frame, (x1, y1), (x2, y2), config.OTHER_COLOR, 2)
        draw_tracking_box(frame, x1, y1, x2, y2, label)

    # =================================================
    # UPDATE LOGIC (notifications handled there)
    # =================================================

    if other_centers:
        update_faces(other_centers, is_other=True, gaze_confirmed=gaze_confirmed)

    # =================================================
    # RESET screen_off when safe
    # =================================================

    if user_present:
        screen_off = 0.0

    cv2.imshow("Secure View", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -------------------------------------------------
# Cleanup
# -------------------------------------------------

cap.release()
detector.close()
cv2.destroyAllWindows()
