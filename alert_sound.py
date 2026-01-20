# alerts.py

import time
import subprocess
import os

ALERT_SOUND = os.path.abspath("alert.wav")
ALERT_COOLDOWN = 2.1  # seconds

_last_alert_time = 0


def play_alert():
    global _last_alert_time
    now = time.time()

    if now - _last_alert_time < ALERT_COOLDOWN:
        return False  # alert NOT played

    _last_alert_time = now

    subprocess.Popen(
        ["afplay", ALERT_SOUND],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return True  # alert played


def sleep_system():
    """
    macOS-native sleep (works on Apple Silicon)
    """
    subprocess.Popen(
        ["pmset", "sleepnow"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
