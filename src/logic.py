import math
from collections import defaultdict, deque

# Class IDs (COCO)
PERSON = 0
BAGLIKE = {24, 26, 28}  # backpack, handbag, suitcase

def center(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def euclid(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

class AnomalyEngine:
    """
    Simple rule-based engine:
      - Loitering: person moves < R pixels over T seconds
      - Abandoned object: bag has no person within D pixels for > T seconds
      - Running: person speed > run_speed_px_s for run_T seconds
      - Tamper helper: Laplacian variance + brightness check (staticmethod)
    """
    def __init__(self, fps,
                 loiter_T=40, loiter_R=35,
                 abandon_T=20, nearby_D=120,
                 tamper_N=30,
                 run_speed_px_s=180, run_T=1.0,
                 cooldown_sec=5.0):            # NEW
        self.fps = max(1, int(fps))
        self.loiter_frames = int(loiter_T * self.fps)
        self.loiter_R = loiter_R
        self.abandon_frames = int(abandon_T * self.fps)
        self.nearby_D = nearby_D
        self.tamper_N = tamper_N

        self.person_traj = defaultdict(lambda: deque(maxlen=self.loiter_frames))
        self.bag_lonely = defaultdict(int)

        self.run_speed_px_s = float(run_speed_px_s)
        self.run_frames = max(1, int(run_T * self.fps))
        self.fast_streak = defaultdict(int)

        # NEW: per-(event,id) cooldown
        self.cooldown_frames = int(cooldown_sec * self.fps)
        self.last_fired = {}  # key: (atype, tid) -> last_frame_idx

    def _should_fire(self, atype, tid, frame_idx):     # NEW
        key = (atype, tid)
        last = self.last_fired.get(key, -10**9)
        if frame_idx - last >= self.cooldown_frames:
            self.last_fired[key] = frame_idx
            return True
        return False

    def step(self, tracks, frame_idx=None):  # frame_idx is NEW
        persons = [(t["id"], center(t["xyxy"])) for t in tracks if t["cls"] == PERSON]
        bags    = [(t["id"], center(t["xyxy"])) for t in tracks if t["cls"] in BAGLIKE]

        loiter_alerts, run_alerts, abandoned_alerts = [], [], []

        # ---- LOITER + RUN ----
        for pid, c in persons:
            traj = self.person_traj[pid]
            traj.append(c)

            # loiter
            if len(traj) >= int(0.5 * self.loiter_frames):
                dmove = euclid(traj[0], traj[-1])
                if dmove < self.loiter_R and len(traj) >= self.loiter_frames:
                    if frame_idx is None or self._should_fire("loitering", pid, frame_idx):
                        loiter_alerts.append(("loitering", pid))

            # running (avg over last 3 steps)
            if len(traj) >= 4:
                d1 = euclid(traj[-4], traj[-3])
                d2 = euclid(traj[-3], traj[-2])
                d3 = euclid(traj[-2], traj[-1])
                avg_spd = ((d1 + d2 + d3) / 3.0) * self.fps
                if avg_spd > self.run_speed_px_s:
                    self.fast_streak[pid] += 1
                else:
                    self.fast_streak[pid] = max(0, self.fast_streak[pid] - 1)

                if self.fast_streak[pid] >= self.run_frames:
                    if frame_idx is None or self._should_fire("unusual_run", pid, frame_idx):
                        run_alerts.append(("unusual_run", pid))
                        self.fast_streak[pid] = 0

        # ---- ABANDONED OBJECT ----
        for bid, bc in bags:
            near = False
            for _, pc in persons:
                if euclid(bc, pc) < self.nearby_D:
                    near = True; break
            if near:
                self.bag_lonely[bid] = 0
            else:
                self.bag_lonely[bid] += 1
                if self.bag_lonely[bid] >= self.abandon_frames:
                    if frame_idx is None or self._should_fire("abandoned_object", bid, frame_idx):
                        abandoned_alerts.append(("abandoned_object", bid))

        return loiter_alerts + abandoned_alerts + run_alerts
    # ---- Tamper helper (still called from run.py)
    @staticmethod
    def tamper_flags(frame_bgr, blur_thr=60, dark_thr=25, bright_thr=230):
        import cv2
        import numpy as np
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F).var()
        mean = np.mean(gray)
        blur = lap < blur_thr
        dark = mean < dark_thr
        bright = mean > bright_thr
        return (blur or dark or bright), {"lap_var": float(lap), "mean": float(mean)}
