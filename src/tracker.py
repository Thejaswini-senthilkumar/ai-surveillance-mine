import supervision as sv
import numpy as np

class MultiObjectTracker:
    def __init__(self):
        self.bt = sv.ByteTrack()

    def track(self, xyxy: np.ndarray, class_ids: np.ndarray, confs: np.ndarray):
        """
        Returns dict list: [{id, cls, conf, xyxy}]
        """
        det = sv.Detections(xyxy=xyxy, class_id=class_ids, confidence=confs)
        tracked = self.bt.update_with_detections(det)
        out = []
        for i in range(len(tracked.xyxy)):
            out.append({
                "id": int(tracked.tracker_id[i]),
                "cls": int(tracked.class_id[i]),
                "conf": float(tracked.confidence[i]),
                "xyxy": tracked.xyxy[i].astype(float)
            })
        return out
