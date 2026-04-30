# AI

Life Watch AI 서버 — 카메라 낙상/화장실 감지

---

## 구성

| 파일 | 설명 |
|---|---|
| `camera_main.py` | 웹캠 낙상/화장실 감지 + 스트리밍 Flask 서버 |
| `detector.py` | YOLOv8-pose 사람 감지 |
| `zone_monitor.py` | 낙상 감지 / 화장실 장시간 미복귀 감지 |
| `camera_config.py` | 카메라 관련 설정값 |
| `yolov8n-pose.pt` | 낙상 감지용 YOLO 포즈 모델 |

---

## 설치

```bash
pip install -r requirements.txt
```

---

## 실행

```bash
ELDERLY_ID=1 python camera_main.py
```

> **ELDERLY_ID**: 모니터링할 노인의 DB ID (필수 설정)

---

## 카메라 실행 순서

1. `ELDERLY_ID=1 python camera_main.py` 실행
2. 화면에서 **B구역(거실)** 드래그 → Space/Enter 확인
3. 화면에서 **C구역(화장실 문 앞)** 드래그 → Space/Enter 확인
4. 모니터링 시작 + 스트리밍 서버 자동 시작

---

## 백엔드 연동

위험 감지 시 `POST /api/alert/emergency` 로 자동 전송

**낙상 감지:**
```json
{
  "elderlyId": 1,
  "predictionLabel": "Emergency (비정상) - 낙상",
  "explanation": "거실에서 낙상이 감지되었습니다. 즉시 확인이 필요합니다."
}
```

**화장실 장시간 미복귀:**
```json
{
  "elderlyId": 1,
  "predictionLabel": "Emergency (비정상) - 화장실 장시간 미복귀",
  "explanation": "화장실에 30분 0초 이상 머물렀습니다. 확인이 필요합니다."
}
```

---

## 프론트 연동

`[카메라 피드 - 거실]` 자리에 아래 코드 추가:
```jsx
<img src="http://노트북IP/video/feed" alt="카메라 피드" />
```

노트북 IP 확인:
```bash
ifconfig | grep "inet " | grep -v 127.0.0.1
```

---

## 환경변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `ELDERLY_ID` | 1 | 모니터링할 노인 DB ID |
| `BACKEND_URL` | https://server.lifewatch.store | 백엔드 서버 주소 |
