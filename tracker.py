# tracker.py

import time
import math
import notify
import config

MAX_TRACKED = 10
POSITION_TOLERANCE = 50      # pixels
MAX_MISSED_TIME = 1.5        # seconds


_tracks = {}
_next_id = 0


class Track:
    def __init__(self, cx, cy):
        self.cx = cx
        self.cy = cy
        self.start_time = time.time()
        self.last_seen = self.start_time
        self.seek_time = 0.0


def _distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _match_track(cx, cy):
    best_id = None
    best_dist = POSITION_TOLERANCE

    for tid, track in _tracks.items():
        d = _distance((cx, cy), (track.cx, track.cy))
        if d < best_dist:
            best_dist = d
            best_id = tid

    return best_id


def update_faces(face_centers, is_other=True, gaze_confirmed=False):
    """
    face_centers: list of (cx, cy) for OTHER faces only
    gaze_confirmed: True only if gaze detector confirms staring
    """

    global _next_id
    now = time.time()

    if not is_other:
        return

    seen_ids = set()

    # -----------------------------
    # Update or create tracks
    # -----------------------------
    for cx, cy in face_centers:
        tid = _match_track(cx, cy)

        if tid is not None:
            track = _tracks[tid]
            delta = now - track.last_seen

            # 🔑 Seek time increases ONLY if gaze is confirmed
            if gaze_confirmed:
                track.seek_time += delta

            track.cx = cx
            track.cy = cy
            track.last_seen = now
            seen_ids.add(tid)

            # 🔔 Alarm hook (future logic can refine this)
            if track.seek_time >= config.ALARM_MIN_TIME:
                notify.send_privacy_alert()

        else:
            _tracks[_next_id] = Track(cx, cy)
            seen_ids.add(_next_id)
            _next_id += 1

    # -----------------------------
    # Cleanup stale tracks
    # -----------------------------
    to_delete = []
    for tid, track in _tracks.items():
        if now - track.last_seen > MAX_MISSED_TIME:
            to_delete.append(tid)

    for tid in to_delete:
        del _tracks[tid]

    # -----------------------------
    # Enforce MAX_TRACKED
    # -----------------------------
    if len(_tracks) > MAX_TRACKED:
        sorted_tracks = sorted(
            _tracks.items(),
            key=lambda item: item[1].seek_time,
            reverse=True
        )
        _tracks.clear()
        for tid, track in sorted_tracks[:MAX_TRACKED]:
            _tracks[tid] = track
