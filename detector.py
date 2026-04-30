from ultralytics import YOLO
import camera_config as config


class PersonDetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL)

    def detect(self, frame):
        """Returns list of {'box': (x1,y1,x2,y2), 'keypoints': np.array(17,2), 'centroid': (cx,cy)}"""
        results = self.model(frame, verbose=False)[0]
        detections = []

        if results.boxes is None:
            return detections

        kpts_data = results.keypoints

        for i, box in enumerate(results.boxes):
            if int(box.cls) == 0 and float(box.conf) >= config.CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                kpts = None
                if kpts_data is not None and i < len(kpts_data.xy):
                    kpts = kpts_data.xy[i].cpu().numpy()

                detections.append({
                    'box': (x1, y1, x2, y2),
                    'keypoints': kpts,
                    'centroid': (cx, cy),
                })

        return detections
