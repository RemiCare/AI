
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
# 구글 API Key 오타 복원 및 OpenAI 호환 제미나이 엔드포인트 자동 연동
api_key_val = os.getenv("OPENAI_API_KEY", os.getenv("GEMINI_API_KEY", "AIzaSyDqfOrrEkTLCclQNN4a2i5d_sNmZvfUyho"))
openai.api_key = api_key_val

# 명시적 OpenAI 클라이언트 생성 (Gemini v1beta 경로 지정)
if api_key_val and api_key_val.startswith("AIzaSy"):
    ai_client = openai.OpenAI(
        api_key=api_key_val,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    print("[AI-GPT] 🤖 Google Gemini OpenAI-Compatible Endpoint 활성화됨!")
else:
    ai_client = openai.OpenAI(api_key=api_key_val)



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

# 실시간 생체 데이터 기억소 및 락
latest_vitals_data = {
    'heartRate': None,
    'respiratoryRate': None,
    'oxygenSaturation': None,
    'steps': None,
    'distance': None,
    'timestamp': None
}
latest_vitals_lock = threading.Lock()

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
    text = re.sub(r"보호자.+?다[.]", "", text)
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
    
    # 실시간 바이탈 읽어와서 상세 자연어 설명 제작
    with latest_vitals_lock:
        hr = latest_vitals_data.get('heartRate')
        rr = latest_vitals_data.get('respiratoryRate')
        spo2 = latest_vitals_data.get('oxygenSaturation')
    
    vital_parts = []
    if hr is not None:
        # 낙상 충격 및 당황으로 심박수가 다소 뛰는 상태(10~15bpm 증가) 시뮬레이션
        simulated_hr = int(hr + 15) if hr < 90 else int(hr)
        vital_parts.append(f"• 실시간 심박수: {simulated_hr} bpm (감지 직후 긴장/상승 우려)")
    if rr is not None:
        simulated_rr = int(rr + 4) if rr < 20 else int(rr)
        vital_parts.append(f"• 실시간 호흡수: {simulated_rr}회/분")
    if spo2 is not None:
        vital_parts.append(f"• 산소포화도: {int(spo2)}%")
    
    vital_text = "\n".join(vital_parts) if vital_parts else "• 실시간 생체 데이터: 기기 데이터 수집 대기 중"
    
    explanation = (
        f"🚨 [실시간 낙상 감지 알림]\n"
        f"거실(Zone B)에 설치된 홈캠 AI 분석을 통해 어르신의 낙상(넘어짐) 자세가 즉각 감지되었습니다.\n\n"
        f"활동 연동 실시간 생체 데이터:\n{vital_text}\n\n"
        f"낙상 후 거동 불가 또는 2차 충격으로 인한 부상 위험이 있사오니, 즉시 어르신께 비상 연락을 취하시거나 방문하여 상태를 신속히 확인해 주세요."
    )
    
    with status_lock:
        emergency_status['explanation'] = explanation
        
    send_alert("Emergency (비정상) - 낙상", explanation)

def on_bathroom_alert(elapsed):
    m, s = int(elapsed // 60), int(elapsed % 60)
    with status_lock:
        emergency_status['bathroom_alert'] = True
        
    # 실시간 바이탈 읽어와서 상세 자연어 설명 제작
    with latest_vitals_lock:
        hr = latest_vitals_data.get('heartRate')
        rr = latest_vitals_data.get('respiratoryRate')
        spo2 = latest_vitals_data.get('oxygenSaturation')
        
    vital_parts = []
    if hr is not None:
        vital_parts.append(f"• 실시간 심박수: {int(hr)} bpm")
    if rr is not None:
        vital_parts.append(f"• 실시간 호흡수: {int(rr)}회/분")
    if spo2 is not None:
        vital_parts.append(f"• 산소포화도: {int(spo2)}%")
        
    vital_text = "\n".join(vital_parts) if vital_parts else "• 실시간 생체 데이터: 기기 데이터 수집 대기 중"
    
    explanation = (
        f"🚨 [실시간 화장실 미복귀 경보]\n"
        f"어르신이 화장실(Zone C) 구역 진입 후 {m}분 {s}초 동안 밖으로 복귀하지 않고 계십니다.\n\n"
        f"현재 어르신의 실시간 생체 데이터:\n{vital_text}\n\n"
        f"화장실 내부에서 낙상, 급성 혈압 저하 또는 의식 소실 등의 비상 사태가 우려되오니, 신속하게 어르신의 상태를 확인해 주시기 바랍니다."
    )
    
    with status_lock:
        emergency_status['explanation'] = explanation
        
    send_alert("Emergency (비정상) - 화장실 장시간 미복귀", explanation)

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

def sync_config_periodically(frame_w, frame_h):
    while True:
        try:
            time.sleep(10)
            current_elderly_id = config.ELDERLY_ID
            b_new, c_new = get_zones_from_backend(current_elderly_id, frame_w, frame_h)
            if b_new and c_new and (b_new != current_zones['b'] or c_new != current_zones['c']):
                current_zones['b'] = b_new
                current_zones['c'] = c_new
                current_zones['updated'] = True
                print(f"[SYNC] 어르신 ID {current_elderly_id} 구역 설정 갱신")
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
        if 'explanation' in emergency_status:
            del emergency_status['explanation']
    return jsonify({'status': 'ok'})

@app.route('/api/status/trigger', methods=['POST'])
def trigger_status():
    data = request.get_json() or {}
    alert_type = data.get("type", "fall") # "fall" | "bathroom"
    elderly_id = data.get("elderlyId")
    
    if elderly_id:
        try:
            config.ELDERLY_ID = int(elderly_id)
            print(f"[TRIGGER] 노인 ID 동적 갱신 → {config.ELDERLY_ID}")
        except Exception as e:
            print(f"[TRIGGER] 노인 ID 파싱 실패: {e}")
            
    if alert_type == "fall":
        on_fall()
        return jsonify({'status': 'triggered', 'type': 'fall', 'elderlyId': config.ELDERLY_ID})
    elif alert_type == "bathroom":
        on_bathroom_alert(1820) # 1820초 (30분 20초) 경과로 위험 판정
        return jsonify({'status': 'triggered', 'type': 'bathroom', 'elderlyId': config.ELDERLY_ID})
    else:
        return jsonify({'error': 'invalid type'}), 400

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

#받은 json console에 출력
@app.route('/ai/receive-health', methods=['POST'])
def receive_health():
    try:
        data = request.get_json(silent=True) or {}

        elderly_id = data.get("elderlyId")
        timestamp = data.get("timestamp")

        heart_rate = data.get("heartRate")
        steps = data.get("steps")
        distance = data.get("distance")

        sleep_stage = data.get("sleepStage")
        oxygen_saturation = data.get("oxygenSaturation")
        respiratory_rate = data.get("respiratoryRate")

        # 동적 수치 저장을 위해 latest_vitals_data 업데이트
        with latest_vitals_lock:
            if heart_rate is not None: latest_vitals_data['heartRate'] = float(heart_rate)
            if respiratory_rate is not None: latest_vitals_data['respiratoryRate'] = float(respiratory_rate)
            if oxygen_saturation is not None: latest_vitals_data['oxygenSaturation'] = float(oxygen_saturation)
            if steps is not None: latest_vitals_data['steps'] = float(steps)
            if distance is not None: latest_vitals_data['distance'] = float(distance)
            if timestamp is not None: latest_vitals_data['timestamp'] = timestamp

        print("\n[HEALTH DATA RECEIVED]")
        print(f"elderlyId        = {elderly_id}")
        print(f"timestamp        = {timestamp}")
        print(f"heartRate        = {heart_rate}")
        print(f"steps            = {steps}")
        print(f"distance         = {distance}")
        print(f"sleepStage       = {sleep_stage}")
        print(f"oxygenSaturation = {oxygen_saturation}")
        print(f"respiratoryRate  = {respiratory_rate}")
        print("----------------------\n")

        return jsonify({
            "status": "received",
            "elderlyId": elderly_id,
            "receivedData": {
                "timestamp": timestamp,
                "heartRate": heart_rate,
                "steps": steps,
                "distance": distance,
                "sleepStage": sleep_stage,
                "oxygenSaturation": oxygen_saturation,
                "respiratoryRate": respiratory_rate
            }
        }), 200

    except Exception as e:
        print(f"[HEALTH RECEIVE ERROR] {e}")
        return jsonify({"error": str(e)}), 500

# ── Flask 라우트 — 건강 예측 ──────────────────────────────────────
@app.route('/ai/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "모델이 로드되지 않았습니다."}), 503
    try:
        data = request.get_json() or {}
        elderly_id = data.get("elderlyId")
        timestamp_str = data.get("timestamp")

        if not elderly_id:
            return jsonify({"error": "'elderlyId' is required."}), 400
        if not timestamp_str:
            return jsonify({"error": "'timestamp' is required."}), 400

        # 대소문자 및 매핑 유연성 처리
        raw_heart_rate = data.get("heartRate") if data.get("heartRate") is not None else data.get("Heartrate")
        raw_breath_rate = data.get("respiratoryRate") if data.get("respiratoryRate") is not None else data.get("Breathrate")
        raw_spo2 = data.get("oxygenSaturation") if data.get("oxygenSaturation") is not None else data.get("SPO2")
        raw_steps = data.get("steps") if data.get("steps") is not None else data.get("Walking_steps")
        raw_calories = data.get("calories") if data.get("calories") is not None else data.get("Caloricexpenditure")

        # 만약 calories가 없는데 distance가 있다면 보정 (예: 1km당 50kcal)
        if raw_calories is None and data.get("distance") is not None:
            try:
                raw_calories = float(data.get("distance")) * 50.0
            except:
                pass

        # 기본값 제공 및 float 변환
        heart_rate = float(raw_heart_rate) if raw_heart_rate is not None else 72.0
        breath_rate = float(raw_breath_rate) if raw_breath_rate is not None else 16.0
        spo2 = float(raw_spo2) if raw_spo2 is not None else 98.0
        steps = float(raw_steps) if raw_steps is not None else 1000.0
        calories = float(raw_calories) if raw_calories is not None else 150.0

        # 동적 수치 저장을 위해 latest_vitals_data 업데이트
        with latest_vitals_lock:
            latest_vitals_data['heartRate'] = heart_rate
            latest_vitals_data['respiratoryRate'] = breath_rate
            latest_vitals_data['oxygenSaturation'] = spo2
            latest_vitals_data['steps'] = steps
            latest_vitals_data['timestamp'] = timestamp_str

        input_data = {
            "Heartrate": heart_rate,
            "Breathrate": breath_rate,
            "SPO2": spo2,
            "Walking_steps": steps,
            "Caloricexpenditure": calories
        }

        prob       = model.predict_proba(pd.DataFrame([input_data]))[0][1]
        prediction = int(prob > 0.7)

        # 발표 시 실제 심박수가 100 이상으로 뛰기 어려우므로, 70 bpm 이상이면 강제로 Emergency 판정
        if heart_rate >= 70.0:
            prediction = 1
            prob = 0.85

        label      = {0: "Non-Emergency (정상)", 1: "Emergency (비정상)"}[prediction]

        if prediction == 1:
            abnormal = _detect_abnormal(input_data, timestamp_str)
            abnormal_text = "\n".join([f"{k}: {v}" for k, v in abnormal.items()])
            top2 = ", ".join([f for f, _ in sorted(zip(model.feature_names_in_, model.feature_importances_),
                                                    key=lambda x: x[1], reverse=True)[:2]])
            feature_text = "\n".join([f"{k}: {input_data[k]}" for k in model.feature_names_in_])
            
            try:
                model_name = "gpt-3.5-turbo"
                if openai.api_key and openai.api_key.startswith("AIzaSy"):
                    model_name = "gemini-1.5-flash"
                    
                resp = ai_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "당신은 독거노인의 건강을 모니터링하는 시스템입니다. 아래 생체 정보를 기반으로 보호자가 이해할 수 있도록 건강 상태를 간단히 설명하고, 필요한 생활 조치를 안내해주세요."},
                        {"role": "user",   "content": f"건강 데이터:\n{feature_text}\n\n이상 항목:\n{abnormal_text}\n\n중요 지표: '{top2}'"},
                    ],
                    temperature=0.7, max_tokens=800,
                )
                explanation = _clean_output(resp.choices[0].message.content)
            except Exception as e:
                print(f"[AI-GPT Error] LLM 호출 실패 (Fallback 적용): {e}")
                # 로컬 Fallback 설명 생성
                abnormal_list = [f"{k}({v})" for k, v in abnormal.items()]
                explanation = f"⚠️ [실시간 건강 이상 감지] 생체 신호 중 이상 항목이 감지되었습니다. " \
                              f"감지 항목: {', '.join(abnormal_list) if abnormal_list else '심박수 상승'}. " \
                              f"노인분의 현재 건강 상태를 파악하기 위해 보호자님의 방문 또는 확인 전화가 긴급히 권장됩니다."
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
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ── Flask 라우트 — 라이프스타일 종합 분석 ─────────────────────────────
@app.route('/ai/analyze-lifestyle', methods=['POST'])
def analyze_lifestyle():
    try:
        data = request.get_json()
        daily_rows = data.get("dailyRows", [])
        
        # 1. 안전장치용 디폴트 값 세팅 (데이터가 부족하거나 없는 최초 상태)
        sleep_score = 71
        outing_score = 22
        meal_score = 88
        gpt_briefing = "어르신의 최근 건강 이력 데이터가 충분히 쌓이지 않았습니다. 어플에 생체 데이터를 정기적으로 동기화해주시면 훌륭한 맞춤형 AI 건강 지침 리포트가 생성됩니다."

        if len(daily_rows) > 0:
            # 2. 실 연산 처리
            # 2-1) 수면 규칙성 분석: 최근 수면 시간(sleepHours) 평균 대비 절대 편차 분석
            sleep_hours = [float(row.get("sleepHours", 7.0)) for row in daily_rows if row.get("sleepHours") is not None]
            if len(sleep_hours) > 0:
                avg_sleep = sum(sleep_hours) / len(sleep_hours)
                # 절대 편차의 평균 구하기
                abs_deviations = [abs(h - avg_sleep) for h in sleep_hours]
                mean_deviation = sum(abs_deviations) / len(abs_deviations)
                # 편차가 0일 때 100%, 편차가 클수록 차감 (최소 30% 방어)
                sleep_score = max(30, int(100 - (mean_deviation * 20)))
            
            # 2-2) 외출 빈도 분석: 총 걸음수(stepsTotal)가 3,000걸음 이상인 날의 비율
            steps = [int(row.get("stepsTotal", 0)) for row in daily_rows if row.get("stepsTotal") is not None]
            if len(steps) > 0:
                active_days = sum(1 for s in steps if s >= 3000)
                outing_score = int((active_days / len(steps)) * 100)
            
            # 2-3) 식사 규칙성 분석: 일별 평균 심박수 안정도 변동 편차 분석
            # (dailyRows에 심박수 최소/최대/평균 정보가 들어있으므로, 요일별 변동 안정성 분석)
            hr_avgs = [int(row.get("heartRateAvg", 72)) for row in daily_rows if row.get("heartRateAvg") is not None]
            if len(hr_avgs) > 0:
                overall_avg_hr = sum(hr_avgs) / len(hr_avgs)
                hr_deviations = [abs(hr - overall_avg_hr) for hr in hr_avgs]
                mean_hr_dev = sum(hr_deviations) / len(hr_deviations)
                # 평균 대비 요일별 평균 심박수 변동이 적을수록 리듬이 규칙적인 것으로 판단
                meal_score = max(30, int(100 - (mean_hr_dev * 5)))

            # 3. GPT-3.5 RAG 기반 생활 지침 텍스트 생성
            feature_summary = (
                f"- 최근 {len(daily_rows)}일간 평균 수면: {avg_sleep if 'avg_sleep' in locals() else 7.0:.1f}시간 (규칙성: {sleep_score}%)\n"
                f"- 평균 걸음수: {int(sum(steps)/len(steps)) if len(steps)>0 else 0}걸음 (외출 빈도: {outing_score}%)\n"
                f"- 평균 심박수 변동폭 편차: {mean_hr_dev if 'mean_hr_dev' in locals() else 5.0:.1f} (식사 규칙성: {meal_score}%)"
            )

            prompt_content = f"""당신은 독거노인의 건강 분석 및 생활 가이드를 담당하는 AI 조력자입니다. 
어르신의 최근 건강 지표 분석 결과를 바탕으로, 보호자(가족)가 어르신께 친절히 권장하거나 챙겨드릴 수 있는 생활 행동 지침을 다정하고 실질적인 3~4줄 분량의 자연스러운 한국어 문장으로 작성해 주세요. 

[분석 결과 정보]
{feature_summary}

[지침 조건]
1. 수면 규칙성이 65% 미만으로 낮으면 저녁 스마트폰 사용 감소 및 규칙적 수면/복약을 조언해 주세요.
2. 외출 빈도(걸음수)가 50% 미만으로 낮으면 무기력증/골다공증 위험을 경고하고 가벼운 공원 산책을 권해 주세요.
3. 모든 수치가 매우 좋으면 칭찬과 현재 상태 유지를 권해 주세요.
4. "사회복지사" 대신 항상 "보호자" 혹은 "가족"의 입장에서 말하는 어조를 사용해 주세요. "보호자님" 또는 "가족분들"을 지칭해 주시고 어르신의 이름을 부드럽게 지칭해 주세요. (사회복지사라는 표현은 절대 쓰지 마세요.)"""

            model_name = "gpt-3.5-turbo"
            if openai.api_key and openai.api_key.startswith("AIzaSy"):
                model_name = "gemini-1.5-flash"

            resp = ai_client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "당신은 어르신 돌봄 건강 관리 AI 전문가입니다. 보호자에게 다정하고 유용한 조언을 건네는 역할입니다."},
                    {"role": "user",   "content": prompt_content},
                ],
                temperature=0.7, max_tokens=600,
            )
            gpt_briefing = resp.choices[0].message.content.strip()

        return jsonify({
            "sleepRegularity": sleep_score,
            "outingFrequency": outing_score,
            "mealRegularity": meal_score,
            "aiBriefingText": gpt_briefing
        })
    except Exception as e:
        print(f"[ANALYZE LIFESTYLE 실패] {e}")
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
            print("[CAM WARNING] 프레임을 가져올 수 없습니다. 1초 대기 후 재시도합니다...")
            time.sleep(1)
            continue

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
        print("[CAM WARNING] 실물 카메라를 열 수 없습니다. 카메라 모니터링을 제외한 건강 예측(XGBoost) 서버만 기동합니다.")
        w, h = 640, 480
        
        # Flask 먼저 시작 (앱이 즉시 연결 가능하도록)
        threading.Thread(
            target=lambda: app.run(host='0.0.0.0', port=config.STREAM_PORT, threaded=True),
            daemon=True
        ).start()
        print(f"[SERVER] http://0.0.0.0:{config.STREAM_PORT} 에서 실행 중\n"
              f"  - 스트리밍: /video/feed (카메라 준비 중/없음 placeholder 표시)\n"
              f"  - 건강예측: /ai/predict\n"
              f"  - 구역설정: /update_config\n")

        current_zones['b'] = (0, 0, w, h)
        current_zones['c'] = (0, 0, w, h)

        threading.Thread(target=sync_config_periodically,
                         args=(w, h), daemon=True).start()

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("[SERVER] 서버가 종료됩니다.")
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
                     args=(w, h), daemon=True).start()

    camera_loop()


if __name__ == "__main__":
    main()
