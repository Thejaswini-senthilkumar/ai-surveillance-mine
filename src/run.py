import argparse
import cv2
from src.detector import ObjectDetector
from src.tracker import MultiObjectTracker
from src.logic import AnomalyEngine
from src.logger import AlertLogger
from src.draw import draw_tracks, tag_alert

def _open_capture(src):
    """
    src can be a file path OR a numeric webcam index ("0","1",...).
    Tries Windows-friendly backends for webcams.
    """
    s = str(src)
    if s.isdigit():
        index = int(s)
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                return cap
        raise RuntimeError(f"No webcam found / cannot open webcam index {index} with DirectShow/MediaFoundation.")
    else:
        return cv2.VideoCapture(s)

def run(video_path, camera="CamA", privacy=True, conf=0.35,
        loiter_sec=8, abandon_sec=6, nearby_px=140,
        simulate_tamper=False,  tamper_every=8,
        run_speed=180, run_time=0.5, cooldown_sec=5.0):

    cap = _open_capture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    det = ObjectDetector(conf=conf)
    trk = MultiObjectTracker()
    eng = AnomalyEngine(fps=fps, loiter_T=loiter_sec, abandon_T=abandon_sec, run_speed_px_s=run_speed, run_T=run_time)
    eng.nearby_D = nearby_px
    logger = AlertLogger(camera=camera, privacy=privacy)

    tamper_count = 0
    frame_idx = 0
    last_tamper_logged = -10**9  # frame index of last tamper alert


    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        frame_orig = frame.copy()   # pristine for detection/evidence
        frame_disp = frame.copy()   # what we show/save visually

        # ---- window logic: 3s tamper every tamper_every seconds ----
        window_frames  = int(fps * 3)                       # 3 seconds visible tamper
        period_frames  = max(1, int(fps * tamper_every))    # avoid div-by-zero
        is_tamper_window = simulate_tamper and ((frame_idx % period_frames) < window_frames)

        # ---- if sim window: blur + darken + banner on DISPLAY ONLY ----
        if is_tamper_window:
            frame_disp = cv2.GaussianBlur(frame_disp, (51, 51), 0)
            frame_disp = (frame_disp * 0.2).astype(frame_disp.dtype)
            h, w = frame_disp.shape[:2]
            cv2.rectangle(frame_disp, (0, 0), (w, 40), (0, 0, 255), -1)
            cv2.putText(frame_disp, "TAMPER SIMULATION", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(frame_disp, (2, 2), (w-3, h-3), (0, 0, 255), 3)

        # ---- Tamper detection runs on what the operator sees (frame_disp) ----
        tamper_flag, info = AnomalyEngine.tamper_flags(frame_disp)
        tamper_active = is_tamper_window or tamper_flag  # strong signal if sim window

        # Count only while tamper is active
        tamper_count = tamper_count + 1 if tamper_active else 0

        # Lower requirement during simulated window (fires quickly), higher for real tamper
        need_frames = int(fps * (0.6 if is_tamper_window else 1.5))

        # Log at most once per window/period
        if tamper_active and tamper_count >= need_frames and (frame_idx - last_tamper_logged) > window_frames:
            tag_alert(frame_disp, f"camera_tamper {info}")
            logger.save(frame_disp, frame_orig, frame_idx, "camera_tamper", -1)
            last_tamper_logged = frame_idx
            tamper_count = 0

        # ---- Only run detection & behavior anomalies OUTSIDE tamper window ----
        if not is_tamper_window:
            # Detect + track on ORIGINAL frame so tracks are stable
            xyxy, cls, confs = det.infer_bgr(frame_orig)
            tracks = trk.track(xyxy, cls, confs)

            # Behavior anomalies (loiter, run, abandoned)
            for (atype, tid) in eng.step(tracks, frame_idx=frame_idx):
                tag_alert(frame_disp, f"{atype}: id{tid}")

                # highlight subject on both display & evidence
                from src.draw import highlight_track, crop_track
                highlight_track(frame_disp, tracks, tid)
                highlight_track(frame_orig, tracks, tid)

                # optional crop
                subj = crop_track(frame_orig, tracks, tid)
                extra = {"crop_img": subj} if subj is not None else None

                logger.save(frame_disp, frame_orig, frame_idx, atype, tid, extra=extra)

            # draw tracks for operator view
            frame_disp = draw_tracks(frame_disp, tracks)

        # ---- show frame ----
        cv2.imshow(f"{camera} - q to quit", frame_disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break



    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/sample_videos/sample.mp4",
                    help='path to video file, or "0"/"1"... for webcam')
    ap.add_argument("--camera", default="CamA")
    ap.add_argument("--privacy", action="store_true",
                    help="store redacted images by default")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLO confidence")
    ap.add_argument("--loiter-sec", type=int, default=8,
                    help="seconds of low movement to flag loitering")
    ap.add_argument("--abandon-sec", type=int, default=6,
                    help="seconds a bag must be alone to flag abandoned")
    ap.add_argument("--nearby-px", type=int, default=140,
                    help="person-bag distance (pixels) considered nearby")
    ap.add_argument("--simulate-tamper", action="store_true",
                    help="simulate camera tamper on file inputs")
    ap.add_argument("--tamper-every", type=int, default=8,
                    help="seconds between simulated tamper windows (2s each)")
    ap.add_argument("--run-speed", type=float, default=180, help="running speed threshold (px/sec)")
    ap.add_argument("--run-time", type=float, default=1.0, help="seconds above threshold to flag running")
    ap.add_argument("--cooldown-sec", type=float, default=5.0,
                help="minimum seconds between alerts for the same (event,id)")


    args = ap.parse_args()

    run(
        args.video,
        camera=args.camera,
        privacy=args.privacy,
        conf=args.conf,
        loiter_sec=args.loiter_sec,
        abandon_sec=args.abandon_sec,
        nearby_px=args.nearby_px,
        simulate_tamper=args.simulate_tamper,
        tamper_every=args.tamper_every,
        run_speed=args.run_speed,
        run_time=args.run_time,
        cooldown_sec=args.cooldown_sec,
    )
