# config.py

# -----------------------------------
# Face distance estimation
# -----------------------------------
# Ratio = (face_area / frame_area)

# Unknown face VERY close to screen
FACE_CLOSE_RATIO = 0.04   # ~2 feet

# Unknown face far away
FACE_FAR_RATIO = 0.02     # ~4–5 feet

# Between FAR and CLOSE = neutral


# -----------------------------------
# Visuals
# -----------------------------------

USER_COLOR = (255, 255, 255)      # Green
OTHER_COLOR = (0, 0, 255)     # Red

FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 1
TEXT_COLOR_USER = (0, 0, 0)
TEXT_COLOR_OTHER = (255, 255, 255)


# -----------------------------------
# Tracker / behavior tuning
# -----------------------------------

# Minimum time (seconds) of confirmed stare
# before an alert should be considered
ALARM_MIN_TIME = 3.0

# Whether alarm should require the face to be close
REQUIRE_CLOSE_FOR_ALARM = True
