import cv2
import requests
import threading
import time
import os
import re
import numpy as np
from datetime import datetime
from PIL import ImageFont, ImageDraw, Image
from flask import Flask, Response, request, jsonify
import pandas as pd
import joblib
import openai

from detector import PersonDetector
from zone_monitor import ZoneManager, FallState, BathroomState
import camera_config as config

# ── Flask 앱 ──────────────────────────────────────────────────────
app = Flask(__name__)
openai.api_key = os.getenv("OPENAI_API_KEY")

@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response

# ── XGBoost 모델 로드 ─────────────────────────────────────────────
_model_path = os.path.join(os.path.dirname(__file__), "xgboost_emergency_model.pkl")
try:
    model = joblib.load(_model_path)
    print(f"[MODEL] 모델 로드 성공: {_model_path}")
except Exception as e:
    model = None
    print(f"[MODEL] 모델 로드 실패: {e}")

# ── 공유 상태 ─────────────────────────────────────────────────────
latest_frame    = None
frame_lock      = threading.Lock()
emergency_status = {'fall_detected': False, 'bathroom_alert': False}
status_lock     = threading.Lock()
current_zones   = {'b': (0, 0, 0, 0), 'c': (0, 0, 0, 0), 'updated': False}

# ── 한글 폰트 ─────────────────────────────────────────────────────
_FONT_PATH = "/System/Library/Fonts/AppleGothic.ttf"

def _get_font(size):
    try:
        return ImageFont.truetype(_FONT_PATH, size)
    except:
        return ImageFont.load_default()

def put_text_kr(frame, text, pos, font_size=20, color=(255, 255, 255)):
    img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=_get_font(font_size), fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ── 건강 예측 헬퍼 ────────────────────────────────────────────────
_thresholds = {
    "Heartrate":          (60, 100),
    "Breathrate":         (12, 20),
    "SPO2":               (95, 100),
    "Walking_steps":      (3000, None),
    "Caloricexpenditure": (100, None),
}

def _detect_abnormal(data, timestamp_str):
    abnormal = {}
    try:
        ts = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M")
    except Exception:
        ts = None
    for key, value in data.items():
        if key in ["Walking_steps", "Caloricexpenditure"]:
            if not (ts and ts.hour == 23 and ts.minute == 59):
                continue
        lo, hi = _thresholds.get(key, (None, None))
        if lo is not None and value < lo:
            abnormal[key] = f"{value} ↓ (>= {lo})"
        elif hi is not None and value > hi:
            abnormal[key] = f"{value} ↑ (<= {hi})"
    return abnormal

def _clean_output(text):
    text = re.sub(r"사회복지사.+?다[.]", "", text)
    text = re.sub(r"(\d+)\.\s*", r"\n\1. ", text)
    text = re.sub(r"\.+", ".", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.endswith("다.다."):
        text = text[:-3] + "다."
    return text

# ── 알림 전송 ─────────────────────────────────────────────────────
def send_alert(label, explanation):
    payload = {"elderlyId": config.ELDERLY_ID, "predictionLabel": label, "explanation": explanation}
    try:
        resp = requests.post(config.ALERT_URL, json=payload, timeout=5)
        print(f"[ALERT] {label} → HTTP {resp.status_code}")
    except Exception as e:
        print(f"[ALERT 실패] {e}")

def on_fall():
    with status_lock:
        emergency_status['fall_detected'] = True
    send_alert("Emergency (비정상) - 낙상", "거실에서 낙상이 감지되었습니다. 즉시 확인이 필요합니다.")

def on_bathroom_alert(elapsed):
    m, s = int(elapsed // 60), int(elapsed % 60)
    with status_lock:
        emergency_status['bathroom_alert'] = True
    send_alert("Emergency (비정상) - 화장실 장시간 미복귀",
               f"화장실에 {m}분 {s}초 이상 머물렀습니다. 확인이 필요합니다.")

# ── 카메라 오버레이 ───────────────────────────────────────────────
def draw_overlay(frame, b_zone, c_zone, detections, manager):
    h, w       = frame.shape[:2]
    fall_state = manager.get_fall_state()
    bath_state = manager.get_bathroom_state()
    elapsed    = manager.get_bathroom_elapsed()

    b_color = (0, 0, 220) if fall_state == FallState.FALL_DETECTED else (0, 200, 0)
    bx, by, bw, bh = b_zone
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), b_color, 2)
    frame = put_text_kr(frame, "B (거실)", (bx, max(0, by - 26)), 20, b_color)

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

    for det in detections:
        x1, y1, x2, y2 = det['box']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 220, 0), 2)
        kpts = det.get('keypoints')
        for kx, ky in (kpts if kpts is not None else []):
            if kx > 0 or ky > 0:
                cv2.circle(frame, (int(kx), int(ky)), 3, (0, 255, 255), -1)

    frame = put_text_kr(frame, f"구역: {manager.get_current_zone()}", (10, 8), 22)
    frame = put_text_kr(frame, f"노인 ID: {config.ELDERLY_ID}", (10, 36), 18, (200, 200, 200))

    bath_labels = {
        BathroomState.OUTSIDE:     "화장실: 외부",
        BathroomState.APPROACHING: "화장실: 접근중",
        BathroomState.MAYBE_IN:    "화장실: 입장 후보",
        BathroomState.IN_BATHROOM: f"화장실: 내부 ({int(elapsed)}초)",
        BathroomState.ALERT:       f"화장실: 위험! ({int(elapsed)}초)",
    }
    frame = put_text_kr(frame, bath_labels[bath_state], (10, 64), 22, c_color)

    if fall_state == FallState.FALL_DETECTED:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h // 2 - 70), (w, h // 2 + 70), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        frame = put_text_kr(frame, "낙상 감지!", (w // 2 - 80, h // 2 - 40), 36)
        frame = put_text_kr(frame, "거실에서 낙상이 감지되었습니다", (w // 2 - 180, h // 2 + 10), 24)

    if bath_state == BathroomState.ALERT:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        frame = put_text_kr(frame, f"화장실 미복귀 — {int(elapsed)}초 경과", (w // 2 - 200, 20), 28)

    return frame

# ── 구역 백엔드 동기화 ────────────────────────────────────────────
def get_zones_from_backend(elderly_id, frame_w, frame_h):
    try:
        resp = requests.get(f"{config.ZONE_URL}/{elderly_id}", timeout=5)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            data    = results[0] if results else None
            if data:
                b_zone = (int(data.get("bX", 0) * frame_w), int(data.get("bY", 0) * frame_h),
                          int(data.get("bW", 0) * frame_w), int(data.get("bH", 0) * frame_h))
                c_zone = (int(data.get("cX", 0) * frame_w), int(data.get("cY", 0) * frame_h),
                          int(data.get("cW", 0) * frame_w), int(data.get("cH", 0) * frame_h))
                return b_zone, c_zone
            return (0, 0, 0, 0), (0, 0, 0, 0)
    except Exception as e:
        print(f"[AI-ZONE] 백엔드 통신 에러: {e}")
    return None, None

def sync_config_periodically(elderly_id, frame_w, frame_h):
    while True:
        try:
            time.sleep(10)
            b_new, c_new = get_zones_from_backend(elderly_id, frame_w, frame_h)
            if b_new and c_new and (b_new != current_zones['b'] or c_new != current_zones['c']):
                current_zones['b'] = b_new
                current_zones['c'] = c_new
                current_zones['updated'] = True
                print("[SYNC] 구역 설정 갱신")
        except Exception as e:
            print(f"[SYNC] 오류: {e}")

# ── MJPEG 스트리밍 ────────────────────────────────────────────────
def _make_placeholder():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Camera initializing...", (160, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()

def generate_frames():
    last_sent   = None
    placeholder = _make_placeholder()
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + placeholder + b'\r\n'
            time.sleep(0.5)
            continue
        if frame is last_sent:
            time.sleep(0.01)
            continue
        last_sent = frame
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'

# ── Flask 라우트 — 카메라 ─────────────────────────────────────────
@app.route('/video/feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route('/snapshot')
def snapshot():
    with frame_lock:
        frame = latest_frame
    if frame is None:
        return Response(status=503)
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(buf.tobytes(), mimetype='image/jpeg')

@app.route('/api/status')
def get_status():
    with status_lock:
        return jsonify(dict(emergency_status))

@app.route('/api/status/reset', methods=['POST'])
def reset_status():
    with status_lock:
        emergency_status['fall_detected']  = False
        emergency_status['bathroom_alert'] = False
    return jsonify({'status': 'ok'})

@app.route('/update_config', methods=['POST'])
def update_config_endpoint():
    data_json = request.get_json()
    new_id    = data_json.get("elderlyId")
    if new_id:
        config.ELDERLY_ID = int(new_id)
        print(f"[UPDATE] 어르신 ID → {config.ELDERLY_ID}")

    h, w = (latest_frame.shape[:2]) if latest_frame is not None else (480, 640)

    if "bX" in data_json:
        current_zones['b'] = (int(data_json["bX"] * w), int(data_json["bY"] * h),
                               int(data_json["bW"] * w), int(data_json["bH"] * h))
        current_zones['c'] = (int(data_json["cX"] * w), int(data_json["cY"] * h),
                               int(data_json["cW"] * w), int(data_json["cH"] * h))
        current_zones['updated'] = True
        print(f"[UPDATE] 구역 직접 설정 — B:{current_zones['b']} C:{current_zones['c']}")
        return jsonify({"status": "success", "source": "direct"}), 200

    b_new, c_new = get_zones_from_backend(config.ELDERLY_ID, w, h)
    if b_new is not None:
        current_zones['b'] = b_new
        current_zones['c'] = c_new
        current_zones['updated'] = True
        return jsonify({"status": "success"}), 200
    return jsonify({"status": "fail"}), 500

# ── Flask 라우트 — 건강 예측 ──────────────────────────────────────
@app.route('/ai/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "모델이 로드되지 않았습니다."}), 503
    try:
        data     = request.get_json()
        features = ["Heartrate", "Breathrate", "SPO2", "Walking_steps", "Caloricexpenditure"]
        elderly_id    = data.get("elderlyId")
        timestamp_str = data.get("timestamp")

        if not elderly_id:
            return jsonify({"error": "'elderlyId' is required."}), 400
        if not timestamp_str:
            return jsonify({"error": "'timestamp' is required."}), 400

        input_data = {}
        for feat in features:
            if feat not in data:
                return jsonify({"error": f"'{feat}' is required."}), 400
            try:
                input_data[feat] = float(data[feat])
            except ValueError:
                return jsonify({"error": f"'{feat}' must be a float."}), 400

        prob       = model.predict_proba(pd.DataFrame([input_data]))[0][1]
        prediction = int(prob > 0.7)
        label      = {0: "Non-Emergency (정상)", 1: "Emergency (비정상)"}[prediction]

        if prediction == 1:
            abnormal = _detect_abnormal(input_data, timestamp_str)
            abnormal_text = "\n".join([f"{k}: {v}" for k, v in abnormal.items()])
            top2 = ", ".join([f for f, _ in sorted(zip(model.feature_names_in_, model.feature_importances_),
                                                    key=lambda x: x[1], reverse=True)[:2]])
            feature_text = "\n".join([f"{k}: {input_data[k]}" for k in model.feature_names_in_])
            resp = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "당신은 독거노인의 건강을 모니터링하는 시스템입니다. 아래 생체 정보를 기반으로 사회복지사가 이해할 수 있도록 건강 상태를 간단히 설명하고, 필요한 생활 조치를 안내해주세요."},
                    {"role": "user",   "content": f"건강 데이터:\n{feature_text}\n\n이상 항목:\n{abnormal_text}\n\n중요 지표: '{top2}'"},
                ],
                temperature=0.7, max_tokens=800,
            )
            explanation = _clean_output(resp.choices[0].message.content)
        else:
            explanation = "환자 상태는 정상입니다. 별도의 조치가 필요 없습니다."

        payload = {"elderlyId": elderly_id, "predictionLabel": label, "explanation": explanation}
        try:
            requests.post(config.ALERT_URL, json=payload,
                          headers={"Content-Type": "application/json"}, timeout=5)
        except Exception as e:
            print(f"[PREDICT] 백엔드 전송 실패: {e}")

        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── 카메라 루프 ───────────────────────────────────────────────────
def camera_loop():
    global latest_frame

    cap = None
    for attempt in range(5):
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            break
        cap.release()
        print(f"[CAM] 카메라 열기 재시도 ({attempt + 1}/5)...")
        time.sleep(1)
    if not cap or not cap.isOpened():
        print("[CAM] 카메라를 열 수 없습니다.")
        return

    for _ in range(10):
        cap.read()

    detector = PersonDetector()
    manager  = ZoneManager(current_zones['b'], current_zones['c'],
                           on_fall=on_fall, on_bathroom_alert=on_bathroom_alert)
    print("모니터링 시작 — 'q'로 종료\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if current_zones['updated']:
            manager.b_zone = current_zones['b']
            manager.c_zone = current_zones['c']
            current_zones['updated'] = False

        detections = detector.detect(frame)
        manager.update(detections)
        frame = draw_overlay(frame, current_zones['b'], current_zones['c'], detections, manager)

        with frame_lock:
            latest_frame = frame.copy()

        cv2.imshow("Space Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ── 진입점 ────────────────────────────────────────────────────────
def main():
    print(f"=== RemiCare AI Server (노인 ID: {config.ELDERLY_ID}) ===")
    print(f"백엔드: {config.BACKEND_BASE_URL}  |  포트: {config.STREAM_PORT}")
    print(f"화장실 알림 기준: {config.BATHROOM_ALERT_SECONDS}초\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return
    for _ in range(5):
        cap.read()
    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        print("프레임을 읽을 수 없습니다.")
        return

    h, w = first_frame.shape[:2]

    # Flask 먼저 시작 (앱이 즉시 연결 가능하도록)
    threading.Thread(
        target=lambda: app.run(host='0.0.0.0', port=config.STREAM_PORT, threaded=True),
        daemon=True
    ).start()
    print(f"[SERVER] http://0.0.0.0:{config.STREAM_PORT} 에서 실행 중\n"
          f"  - 스트리밍: /video/feed\n"
          f"  - 건강예측: /ai/predict\n"
          f"  - 구역설정: /update_config\n")

    # 기본 구역: 전체 화면
    current_zones['b'] = (0, 0, w, h)
    current_zones['c'] = (0, 0, w, h)
    print("[ZONE] 기본 구역(전체 화면)으로 시작. 앱에서 구역을 설정하세요.")

    b_init, c_init = get_zones_from_backend(config.ELDERLY_ID, w, h)
    if b_init is not None and b_init != (0, 0, 0, 0):
        current_zones['b'] = b_init
        current_zones['c'] = c_init
        print("[ZONE] 백엔드 저장 구역 불러옴.")

    threading.Thread(target=sync_config_periodically,
                     args=(config.ELDERLY_ID, w, h), daemon=True).start()

    camera_loop()


if __name__ == "__main__":
    main()
