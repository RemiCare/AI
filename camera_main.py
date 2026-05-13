import cv2
import requests
import threading
import time
import numpy as np
from PIL import ImageFont, ImageDraw, Image
from flask import Flask, Response

# 맥OS 한글 폰트
_FONT_PATH = "/System/Library/Fonts/AppleGothic.ttf"
def _get_font(size):
    try:
        return ImageFont.truetype(_FONT_PATH, size)
    except:
        return ImageFont.load_default()

def put_text_kr(frame, text, pos, font_size=20, color=(255, 255, 255)):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=_get_font(font_size), fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
from detector import PersonDetector
from zone_monitor import ZoneManager, FallState, BathroomState
import camera_config as config

app = Flask(__name__)

@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response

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
    global latest_frame
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_bytes = buffer.tobytes()
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
        )
        time.sleep(0.033)


@app.route('/video/feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route('/snapshot')
def snapshot():
    with frame_lock:
        frame = latest_frame
    if frame is None:
        return Response(status=503)
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(buffer.tobytes(), mimetype='image/jpeg')
    
@app.route('/update_config', methods=['POST'])
def update_config_endpoint():
    """앱에서 설정 변경 시 즉시 호출하는 엔드포인트"""
    global current_zones
    from flask import request
    
    data_json = request.get_json()
    new_id = data_json.get("elderlyId")
    
    if new_id:
        config.ELDERLY_ID = int(new_id)
        print(f"[UPDATE] 관리 대상을 어르신 ID {config.ELDERLY_ID}번으로 변경합니다.")
    
    # main에서 저장한 프레임 크기 사용 (없으면 기본값)
    h, w = (latest_frame.shape[:2]) if latest_frame is not None else (480, 640)
    
    b_new, c_new = get_zones_from_backend(config.ELDERLY_ID, w, h)
    if b_new is not None:
        current_zones['b'] = b_new
        current_zones['c'] = c_new
        current_zones['updated'] = True
        print(f"[UPDATE] 어르신 {config.ELDERLY_ID}번의 설정을 즉시 갱신했습니다.")
        return {"status": "success", "elderlyId": config.ELDERLY_ID}, 200
    return {"status": "fail"}, 500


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
    frame = put_text_kr(frame, "B (거실)", (bx, max(0, by - 26)), 20, b_color)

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
    frame = put_text_kr(frame, "C (화장실문)", (cx, max(0, cy - 26)), 20, c_color)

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
    frame = put_text_kr(frame, f"구역: {current_zone}", (10, 8), 22)
    frame = put_text_kr(frame, f"노인 ID: {config.ELDERLY_ID}", (10, 36), 18, (200, 200, 200))

    bath_labels = {
        BathroomState.OUTSIDE:     "화장실: 외부",
        BathroomState.APPROACHING: "화장실: 접근중",
        BathroomState.MAYBE_IN:    "화장실: 입장 후보",
        BathroomState.IN_BATHROOM: f"화장실: 내부 ({int(elapsed)}초)",
        BathroomState.ALERT:       f"화장실: 위험! ({int(elapsed)}초)",
    }
    frame = put_text_kr(frame, bath_labels[bath_state], (10, 64), 22, c_color)

    # 낙상 감지 오버레이
    if fall_state == FallState.FALL_DETECTED:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h // 2 - 70), (w, h // 2 + 70), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        frame = put_text_kr(frame, "낙상 감지!", (w // 2 - 80, h // 2 - 40), 36)
        frame = put_text_kr(frame, "거실에서 낙상이 감지되었습니다", (w // 2 - 180, h // 2 + 10), 24)

    # 화장실 장시간 미복귀 오버레이
    if bath_state == BathroomState.ALERT:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        frame = put_text_kr(frame, f"화장실 미복귀 — {int(elapsed)}초 경과", (w // 2 - 200, 20), 28)

    return frame


def get_zones_from_backend(elderly_id, frame_w, frame_h):
    url = f"{config.ZONE_URL}/{elderly_id}"
    try:
        print(f"\n[AI-ZONE] 백엔드 연결 시도: {url}")
        resp = requests.get(url, timeout=5)
        
        if resp.status_code == 200:
            result = resp.json()
            # 백엔드 ApiResponse는 'results'라는 리스트에 데이터를 담아 보냅니다.
            results = result.get("results", [])
            data = results[0] if results else None
            
            if data:
                # 비율 좌표를 픽셀 좌표로 변환 (int 처리)
                b_zone = (
                    int(data.get("bX", 0) * frame_w), int(data.get("bY", 0) * frame_h),
                    int(data.get("bW", 0) * frame_w), int(data.get("bH", 0) * frame_h)
                )
                c_zone = (
                    int(data.get("cX", 0) * frame_w), int(data.get("cY", 0) * frame_h),
                    int(data.get("cW", 0) * frame_w), int(data.get("cH", 0) * frame_h)
                )
                
                print(f"[AI-ZONE] 설정 로드 성공!")
                return b_zone, c_zone
            else:
                print("[AI-ZONE] 서버 연결 성공. 저장된 구역이 없어 기본값(전체)을 사용합니다.")
                return (0, 0, 0, 0), (0, 0, 0, 0)
        else:
            print(f"[AI-ZONE] 서버 응답 오류 (HTTP {resp.status_code})")
            
    except Exception as e:
        print(f"[AI-ZONE] 백엔드 통신 에러: {e}")
        
    return None, None


def select_zone(frame, title):
    print(f"\n[{title}] 드래그로 구역 설정 후 Space/Enter 확인, ESC 취소")
    zone = cv2.selectROI(title, frame, showCrosshair=True)
    cv2.destroyWindow(title)
    return zone


# 전역 변수로 구역 정보 관리
current_zones = {
    'b': (0, 0, 0, 0),
    'c': (0, 0, 0, 0),
    'updated': False
}

def sync_config_periodically(elderly_id, frame_w, frame_h):
    """10초마다 백엔드에서 최신 구역 설정을 가져오는 쓰레드 함수"""
    global current_zones
    while True:
        try:
            time.sleep(10)
            b_new, c_new = get_zones_from_backend(elderly_id, frame_w, frame_h)
            if b_new and c_new:
                if b_new != current_zones['b'] or c_new != current_zones['c']:
                    current_zones['b'] = b_new
                    current_zones['c'] = c_new
                    current_zones['updated'] = True
                    print("[SYNC] 정기 동기화로 구역 설정을 갱신했습니다.")
        except Exception as e:
            print(f"[SYNC] 동기화 중 오류 발생: {e}")

# ─── 카메라 루프 (별도 스레드) ────────────────────────────────

def camera_loop():
    global latest_frame, current_zones
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    detector = PersonDetector()
    manager = ZoneManager(
        current_zones['b'], current_zones['c'],
        on_fall=on_fall,
        on_bathroom_alert=on_bathroom_alert,
    )

    print("모니터링 시작 — 'q'로 종료\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 실시간 설정 반영 확인
        if current_zones['updated']:
            # ZoneManager의 구역 정보 강제 업데이트 (매니저 객체에 따라 방식이 다를 수 있으나, 보통 속성 변경 가능)
            manager.b_zone = current_zones['b']
            manager.c_zone = current_zones['c']
            current_zones['updated'] = False

        detections = detector.detect(frame)
        manager.update(detections)
        frame = draw_overlay(frame, current_zones['b'], current_zones['c'], detections, manager)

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

    h, w = first_frame.shape[:2]
    b_init, c_init = get_zones_from_backend(config.ELDERLY_ID, w, h)

    global current_zones
    if b_init is None or c_init is None:
        print("\n[AI-ZONE] 서버와 연결할 수 없습니다. 프로그램을 종료합니다.")
        return

    if b_init == (0, 0, 0, 0):
        current_zones['b'] = (0, 0, w, h)
        current_zones['c'] = (0, 0, w, h)
    else:
        current_zones['b'] = b_init
        current_zones['c'] = c_init

    # Flask를 별도 스레드로 실행
    flask_thread = threading.Thread(
        target=lambda: app.run(host='0.0.0.0', port=config.STREAM_PORT, threaded=True),
        daemon=True
    )
    flask_thread.start()

    # 동기화 쓰레드 실행
    sync_thread = threading.Thread(
        target=sync_config_periodically, 
        args=(config.ELDERLY_ID, w, h), 
        daemon=True
    )
    sync_thread.start()

    # 카메라 루프 실행
    camera_loop()


if __name__ == "__main__":
    main()
