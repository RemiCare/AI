import time
import math
import threading
from collections import deque
from enum import Enum
import camera_config as config


# ─── Fall Detector (B구역) ─────────────────────────────────────

class FallState(Enum):
    NORMAL = "normal"
    FALL_DETECTED = "fall"


class FallDetector:
    L_SHOULDER, R_SHOULDER = 5, 6
    L_HIP, R_HIP = 11, 12

    def __init__(self, on_fall_detected=None):
        self.state = FallState.NORMAL
        self.fall_frames = 0
        self.normal_frames = 0
        self.angle_history = deque(maxlen=config.FALL_ANGLE_WINDOW)
        self.on_fall_detected = on_fall_detected
        self._alerted = False  # 낙상 1회 감지당 1번만 알림

    def _torso_angle(self, kpts):
        ls = kpts[self.L_SHOULDER]
        rs = kpts[self.R_SHOULDER]
        lh = kpts[self.L_HIP]
        rh = kpts[self.R_HIP]

        if any(p[0] == 0 and p[1] == 0 for p in [ls, rs, lh, rh]):
            return None

        sx = (ls[0] + rs[0]) / 2
        sy = (ls[1] + rs[1]) / 2
        hx = (lh[0] + rh[0]) / 2
        hy = (lh[1] + rh[1]) / 2

        return abs(math.degrees(math.atan2(hx - sx, hy - sy)))

    def update(self, kpts):
        if kpts is None:
            return

        angle = self._torso_angle(kpts)
        if angle is None:
            return

        self.angle_history.append(angle)

        if self.state == FallState.FALL_DETECTED:
            if angle <= config.FALL_ANGLE_THRESHOLD:
                self.normal_frames += 1
                if self.normal_frames >= config.FALL_RESET_FRAMES:
                    self.state = FallState.NORMAL
                    self.fall_frames = 0
                    self.normal_frames = 0
                    self._alerted = False  # 낙상 해제 — 다음 낙상 감지 가능
            else:
                self.normal_frames = 0
            return

        window_delta = (
            max(self.angle_history) - min(self.angle_history)
            if len(self.angle_history) >= 2 else 0
        )
        is_falling = (
            angle > config.FALL_ANGLE_THRESHOLD
            and window_delta > config.FALL_ANGLE_WINDOW_DELTA
        )

        if is_falling:
            self.fall_frames += 1
            if self.fall_frames >= config.FALL_CONFIRM_FRAMES:
                prev = self.state
                self.state = FallState.FALL_DETECTED
                # 상태 전환 순간 1회만 백엔드 알림
                if prev != FallState.FALL_DETECTED and not self._alerted:
                    self._alerted = True
                    if self.on_fall_detected:
                        threading.Thread(target=self.on_fall_detected, daemon=True).start()
        else:
            self.fall_frames = max(0, self.fall_frames - 1)

    def reset(self):
        self.state = FallState.NORMAL
        self.fall_frames = 0
        self.normal_frames = 0
        self.angle_history.clear()
        self._alerted = False


# ─── Bathroom Tracker (C구역) ──────────────────────────────────

class BathroomState(Enum):
    OUTSIDE = "outside"
    APPROACHING = "approaching"
    MAYBE_IN = "maybe_in"
    IN_BATHROOM = "in_bathroom"
    ALERT = "alert"


class BathroomTracker:
    def __init__(self, c_zone, on_bathroom_alert=None):
        self.c_zone = c_zone
        self.state = BathroomState.OUTSIDE
        self.enter_time = None
        self.disappear_frames = 0
        self.on_bathroom_alert = on_bathroom_alert
        self._alerted = False  # 장시간 미복귀 1회당 1번만 알림

    def _in_c(self, centroid):
        x, y, w, h = self.c_zone
        cx, cy = centroid
        return x <= cx <= x + w and y <= cy <= y + h

    def update(self, centroid):
        now = time.time()
        visible = centroid is not None
        in_c = visible and self._in_c(centroid)

        if self.state == BathroomState.OUTSIDE:
            if in_c:
                self.state = BathroomState.APPROACHING

        elif self.state == BathroomState.APPROACHING:
            if in_c:
                self.disappear_frames = 0
            elif not visible:
                self.disappear_frames += 1
                if self.disappear_frames >= config.DISAPPEAR_FRAMES:
                    self.state = BathroomState.MAYBE_IN
            else:
                self._reset()

        elif self.state == BathroomState.MAYBE_IN:
            if not visible:
                self.disappear_frames += 1
                if self.disappear_frames >= config.CONFIRM_ENTER_FRAMES:
                    self.state = BathroomState.IN_BATHROOM
                    self.enter_time = now
            elif in_c:
                self._reset()
            else:
                self._reset()

        elif self.state == BathroomState.IN_BATHROOM:
            if in_c:
                self._reset()
            elif now - self.enter_time >= config.BATHROOM_ALERT_SECONDS:
                self.state = BathroomState.ALERT
                # 상태 전환 순간 1회만 백엔드 알림
                if not self._alerted:
                    self._alerted = True
                    elapsed = now - self.enter_time
                    if self.on_bathroom_alert:
                        threading.Thread(
                            target=self.on_bathroom_alert, args=(elapsed,), daemon=True
                        ).start()

        elif self.state == BathroomState.ALERT:
            if in_c:
                self._reset()

    def _reset(self):
        self.state = BathroomState.OUTSIDE
        self.enter_time = None
        self.disappear_frames = 0
        self._alerted = False  # 퇴장 시 초기화 — 다음 입장 감지 가능

    def elapsed_in_bathroom(self):
        if self.enter_time:
            return time.time() - self.enter_time
        return 0


# ─── Zone Manager ──────────────────────────────────────────────

class ZoneManager:
    def __init__(self, b_zone, c_zone, on_fall=None, on_bathroom_alert=None):
        self.b_zone = b_zone
        self.c_zone = c_zone
        self.fall_detector = FallDetector(on_fall_detected=on_fall)
        self.bathroom_tracker = BathroomTracker(c_zone, on_bathroom_alert=on_bathroom_alert)
        self.current_zone = "A"

    def _in_zone(self, centroid, zone):
        x, y, w, h = zone
        cx, cy = centroid
        return x <= cx <= x + w and y <= cy <= y + h

    def update(self, detections):
        if not detections:
            self.current_zone = "A"
            self.bathroom_tracker.update(None)
            return

        det = detections[0]
        centroid = det['centroid']
        kpts = det.get('keypoints')

        if self._in_zone(centroid, self.b_zone):
            self.current_zone = "B"
            self.fall_detector.update(kpts)
        elif self._in_zone(centroid, self.c_zone):
            self.current_zone = "C"
        else:
            self.current_zone = "A"

        self.bathroom_tracker.update(centroid)

    def get_fall_state(self):
        return self.fall_detector.state

    def get_bathroom_state(self):
        return self.bathroom_tracker.state

    def get_bathroom_elapsed(self):
        return self.bathroom_tracker.elapsed_in_bathroom()

    def get_current_zone(self):
        return self.current_zone
