from ultralytics import YOLO
import numpy as np

COCO_PERSON = 0
COCO_BACKPACK = 24
COCO_HAND_BAG = 26
COCO_SUITCASE = 28
KEEP = {COCO_PERSON, COCO_BACKPACK, COCO_HAND_BAG, COCO_SUITCASE}

class ObjectDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.35):
        self.model = YOLO(model_path)   # auto-downloads to ~/.cache
        self.conf = conf

    def infer_bgr(self, frame_bgr):
        """Return xyxy (N,4), class_ids (N,), confs (N,) filtered to KEEP."""
        results = self.model.predict(frame_bgr, conf=self.conf, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0:
            return np.empty((0,4), dtype=float), np.empty((0,), dtype=int), np.empty((0,), dtype=float)
        xyxy = results.boxes.xyxy.cpu().numpy()
        cls = results.boxes.cls.cpu().numpy().astype(int)
        conf = results.boxes.conf.cpu().numpy()
        mask = np.isin(cls, list(KEEP))
        return xyxy[mask], cls[mask], conf[mask]
