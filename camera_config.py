import os

# YOLO
YOLO_MODEL = os.getenv("YOLO_MODEL_PATH", "yolov8n-pose.pt")
CONFIDENCE_THRESHOLD = 0.5

# 화장실 추적
BATHROOM_ALERT_SECONDS = 1800    # 30분 (테스트용: 10)
DISAPPEAR_FRAMES = 30
CONFIRM_ENTER_FRAMES = 60

# 낙상 감지
FALL_ANGLE_THRESHOLD = 45
FALL_ANGLE_WINDOW = 10
FALL_ANGLE_WINDOW_DELTA = 25
FALL_CONFIRM_FRAMES = 3
FALL_RESET_FRAMES = 5

# 백엔드
BACKEND_BASE_URL = os.getenv("BACKEND_URL", "http://192.168.219.167:8080")
ALERT_URL = f"{BACKEND_BASE_URL}/api/alert/emergency"
ZONE_URL = f"{BACKEND_BASE_URL}/api/camera/zone"


# 노인 ID — 카메라 설치 시 환경변수로 반드시 설정
# 예: ELDERLY_ID=3 python camera_main.py
ELDERLY_ID = int(os.getenv("ELDERLY_ID", 1))

# MJPEG 스트리밍 포트 (기존 main.py 는 8000번 사용 중)
STREAM_PORT = int(os.getenv("STREAM_PORT", 5000))
