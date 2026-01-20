# test_alert_and_sleep.py

import time
import alert_sound

print("Playing alert for 10 seconds, then sleeping...")

start = time.time()

while True:
    alert_sound.play_alert()
    time.sleep(2)

    if time.time() - start >= 10:
        alert_sound.sleep_system()
        break
