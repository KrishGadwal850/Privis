import os
import time

_last_notification_time = 0
COOLDOWN = 30  # seconds

def send_privacy_alert():
    global _last_notification_time

    now = time.time()
    if now - _last_notification_time < COOLDOWN:
        # print(_last_notification_time)
        return  # prevent notification spam

    title = "Privacy Alert"
    message = "Someone seems to be staring at your screen."

    command = f'''
    osascript -e 'display notification "{message}" with title "{title}"'
    '''

    os.system(command)

    _last_notification_time = now

