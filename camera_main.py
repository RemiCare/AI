import cv2
import requests
import threading
from flask import Flask, Response
from detector import PersonDetector
from zone_monitor import ZoneManager, FallState, BathroomState
import camera_config as config

app = Flask(__name__)

# 최신 프레임 공유 (카메라 스레드 ↔ Flask 스레드)
latest_frame = None
frame_lock = threading.Lock()


# ─── 백엔드 알림 전송 ──────────────────────────────────────────

def send_alert(label, explanation):
    payload = {
        "elderlyId": config.ELDERLY_ID,
        "predictionLabel": label,
        "explanation": explanation,
    }
    try:
        resp = requests.post(config.ALERT_URL, json=payload, timeout=5)
        print(f"[ALERT 전송] {label} → HTTP {resp.status_code}")
    except Exception as e:
        print(f"[ALERT 전송 실패] {e}")


def on_fall():
    send_alert(
        label="Emergency (비정상) - 낙상",
        explanation="거실에서 낙상이 감지되었습니다. 즉시 확인이 필요합니다.",
    )


def on_bathroom_alert(elapsed):
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    send_alert(
        label="Emergency (비정상) - 화장실 장시간 미복귀",
        explanation=f"화장실에 {minutes}분 {seconds}초 이상 머물렀습니다. 확인이 필요합니다.",
    )


# ─── MJPEG 스트리밍 엔드포인트 ────────────────────────────────

def generate_frames():
    """프론트에서 <img src="/video/feed"> 로 수신"""
    global latest_frame
    while True:
        with frame_lock:
            if latest_frame is None:
                continue
            _, buffer = cv2.imencode('.jpg', latest_frame)
            frame_bytes = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
        )


@app.route('/video/feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ─── 화면 오버레이 ─────────────────────────────────────────────

def draw_overlay(frame, b_zone, c_zone, detections, manager):
    h, w = frame.shape[:2]
    fall_state = manager.get_fall_state()
    bath_state = manager.get_bathroom_state()
    current_zone = manager.get_current_zone()
    elapsed = manager.get_bathroom_elapsed()

    # B구역 (거실)
    b_color = (0, 0, 220) if fall_state == FallState.FALL_DETECTED else (0, 200, 0)
    bx, by, bw, bh = b_zone
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), b_color, 2)
    cv2.putText(frame, "B (거실)", (bx, by - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, b_color, 2)

    # C구역 (화장실 문)
    c_colors = {
        BathroomState.OUTSIDE:     (180, 180, 180),
        BathroomState.APPROACHING: (0, 200, 255),
        BathroomState.MAYBE_IN:    (0, 140, 255),
        BathroomState.IN_BATHROOM: (0, 200, 0),
        BathroomState.ALERT:       (0, 0, 220),
    }
    c_color = c_colors[bath_state]
    cx, cy, cw, ch = c_zone
    cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), c_color, 2)
    cv2.putText(frame, "C (화장실문)", (cx, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, c_color, 2)

    # 사람 박스 + 키포인트
    for det in detections:
        x1, y1, x2, y2 = det['box']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 220, 0), 2)
        kpts = det.get('keypoints')
        if kpts is not None:
            for kx, ky in kpts:
                if kx > 0 or ky > 0:
                    cv2.circle(frame, (int(kx), int(ky)), 3, (0, 255, 255), -1)

    # 상태 텍스트 (좌측 상단)
    cv2.putText(frame, f"구역: {current_zone}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"노인 ID: {config.ELDERLY_ID}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    bath_labels = {
        BathroomState.OUTSIDE:     "화장실: 외부",
        BathroomState.APPROACHING: "화장실: 접근중",
        BathroomState.MAYBE_IN:    "화장실: 입장 후보",
        BathroomState.IN_BATHROOM: f"화장실: 내부 ({int(elapsed)}초)",
        BathroomState.ALERT:       f"화장실: 위험! ({int(elapsed)}초)",
    }
    cv2.putText(frame, bath_labels[bath_state], (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, c_color, 2)

    # 낙상 감지 오버레이
    if fall_state == FallState.FALL_DETECTED:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h // 2 - 70), (w, h // 2 + 70), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, "낙상 감지!", (w // 2 - 120, h // 2 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        cv2.putText(frame, "거실에서 낙상이 감지되었습니다",
                    (w // 2 - 190, h // 2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # 화장실 장시간 미복귀 오버레이
    if bath_state == BathroomState.ALERT:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, f"화장실 미복귀 — {int(elapsed)}초 경과",
                    (w // 2 - 230, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return frame


def select_zone(frame, title):
    print(f"\n[{title}] 드래그로 구역 설정 후 Space/Enter 확인, ESC 취소")
    zone = cv2.selectROI(title, frame, showCrosshair=True)
    cv2.destroyWindow(title)
    return zone


# ─── 카메라 루프 (별도 스레드) ────────────────────────────────

def camera_loop(b_zone, c_zone):
    global latest_frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    detector = PersonDetector()
    manager = ZoneManager(
        b_zone, c_zone,
        on_fall=on_fall,
        on_bathroom_alert=on_bathroom_alert,
    )

    print("모니터링 시작 — 'q'로 종료\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        manager.update(detections)
        frame = draw_overlay(frame, b_zone, c_zone, detections, manager)

        # Flask 스트리밍용 프레임 갱신
        with frame_lock:
            latest_frame = frame.copy()

        cv2.imshow("Space Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    # 구역 설정 (첫 프레임으로 GUI 선택)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        print("프레임을 읽을 수 없습니다.")
        return

    print(f"=== Space Monitor (노인 ID: {config.ELDERLY_ID}) ===")
    print(f"백엔드 서버: {config.BACKEND_BASE_URL}")
    print(f"화장실 알림 기준: {config.BATHROOM_ALERT_SECONDS}초")
    print(f"스트리밍 주소: http://0.0.0.0:{config.STREAM_PORT}/video/feed\n")

    b_zone = select_zone(first_frame, "B구역 설정 — 거실 (낙상 감지)")
    if b_zone == (0, 0, 0, 0):
        print("B구역이 설정되지 않았습니다. 종료합니다.")
        return

    c_zone = select_zone(first_frame, "C구역 설정 — 화장실 문 앞")
    if c_zone == (0, 0, 0, 0):
        print("C구역이 설정되지 않았습니다. 종료합니다.")
        return

    print(f"B구역(거실):    x={b_zone[0]}, y={b_zone[1]}, w={b_zone[2]}, h={b_zone[3]}")
    print(f"C구역(화장실문): x={c_zone[0]}, y={c_zone[1]}, w={c_zone[2]}, h={c_zone[3]}\n")

    # 카메라 루프를 별도 스레드로 실행
    cam_thread = threading.Thread(target=camera_loop, args=(b_zone, c_zone), daemon=True)
    cam_thread.start()

    # Flask 스트리밍 서버 실행
    app.run(host='0.0.0.0', port=config.STREAM_PORT, threaded=True)


if __name__ == "__main__":
    main()
