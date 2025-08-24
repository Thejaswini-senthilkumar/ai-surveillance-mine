import os, cv2, pandas as pd, time
from privacy import blur_faces_bgr

class AlertLogger:
    def __init__(self, root="data/alerts", camera="CamA", privacy=True):
        self.root = root
        self.camera = camera
        self.privacy = privacy
        os.makedirs(f"{root}/redacted", exist_ok=True)
        os.makedirs(f"{root}/evidence", exist_ok=True)

        # NEW: include crop_path column
        self.columns = ["ts","camera","type","track_id","frame_idx",
                        "redacted_path","evidence_path","crop_path"]
        self.csv_path = f"{root}/alerts.csv"

        # (re)create file if missing OR header mismatch
        if (not os.path.exists(self.csv_path)) or (self._header_mismatch()):
            pd.DataFrame(columns=self.columns).to_csv(self.csv_path, index=False)

    def _header_mismatch(self) -> bool:
        try:
            df = pd.read_csv(self.csv_path, nrows=0)
            return list(df.columns) != self.columns
        except Exception:
            return True

    def save(self, frame_bgr, frame_bgr_original, frame_idx,
             alert_type, track_id, extra=None):
        """
        extra: optional dict, may contain {"crop_img": <ndarray>}
        """
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        base = f"{int(time.time()*1000)}_{self.camera}_{alert_type}_id{track_id}_f{frame_idx}"

        redacted_fp = f"{self.root}/redacted/{base}.jpg"
        evidence_fp = f"{self.root}/evidence/{base}.jpg"
        crop_fp = ""  # default empty

        # 1) privacy-first (redacted) image
        redacted = blur_faces_bgr(frame_bgr.copy()) if self.privacy else frame_bgr.copy()
        cv2.imwrite(redacted_fp, redacted)

        # 2) original evidence image
        cv2.imwrite(evidence_fp, frame_bgr_original)

        # 3) optional crop
        if extra and isinstance(extra, dict) and extra.get("crop_img") is not None:
            crop_img = extra["crop_img"]
            crop_fp = f"{self.root}/evidence/{base}_crop.jpg"
            cv2.imwrite(crop_fp, crop_img)

        # 4) append CSV row
        row = {
            "ts": ts, "camera": self.camera, "type": alert_type,
            "track_id": track_id, "frame_idx": frame_idx,
            "redacted_path": redacted_fp, "evidence_path": evidence_fp,
            "crop_path": crop_fp
        }
        df = pd.read_csv(self.csv_path)
        df.loc[len(df)] = row
        df.to_csv(self.csv_path, index=False)

        # small console feedback
        print(f"[SAVED] {ts} {self.camera} {alert_type} id{track_id} -> "
              f"{os.path.basename(redacted_fp)} | {os.path.basename(evidence_fp)}"
              f"{' | ' + os.path.basename(crop_fp) if crop_fp else ''}")

        return redacted_fp, evidence_fp, crop_fp
