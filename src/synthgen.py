#!/usr/bin/env python3
import sys
from pathlib import Path
# add project root (ai-surveillance) to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse, cv2, numpy as np
from pathlib import Path
from datetime import datetime, timedelta

# Use your existing modules for consistency
from logger import AlertLogger
from draw import tag_alert


def put_ts(frame, t):
    txt = t.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, txt, (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, txt, (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def simulate_scenario(frame, i, fps, scenario, bag_xy, person_xy, W, H):
    """
    Draws synthetic overlays depending on scenario and frame index.
    """
    frames = {}

    # ----- Abandoned bag -----
    if scenario == "abandoned":
        if i >= 2 * fps:  # bag appears at 2s
            cv2.rectangle(frame, (bag_xy[0]-20, bag_xy[1]-15),
                          (bag_xy[0]+20, bag_xy[1]+15), (0, 165, 255), 2)
        if i < 5 * fps:  # person leaves after 5s
            cv2.circle(frame, person_xy, 14, (36, 220, 36), 2)

    # ----- Loitering -----
    elif scenario == "loitering":
        cv2.circle(frame, person_xy, 14, (36, 220, 36), 2)  # person just stands

    # ----- Tampering -----
    elif scenario == "tampering":
        if i >= 1 * fps:
            cv2.rectangle(frame, (bag_xy[0]-20, bag_xy[1]-15),
                          (bag_xy[0]+20, bag_xy[1]+15), (0, 165, 255), 2)
        if 2 * fps <= i < 4 * fps:
            # person next to bag
            cv2.circle(frame, (bag_xy[0]-30, bag_xy[1]), 14, (36, 220, 36), 2)
        if 4 * fps <= i < 6 * fps:
            # simulate person moving bag
            new_pos = (bag_xy[0]+int((i-4*fps)*3), bag_xy[1])
            cv2.rectangle(frame, (new_pos[0]-20, new_pos[1]-15),
                          (new_pos[0]+20, new_pos[1]+15), (0, 0, 255), 2)

    # ----- Unusual run -----
    elif scenario == "run":
        if i < 2 * fps:
            pos = (int(W*0.1 + i*8), int(H*0.6))  # moves very fast across frame
            cv2.circle(frame, pos, 14, (0, 0, 255), 2)


def main():
    ap = argparse.ArgumentParser(description="Synthetic anomaly clip generator")
    ap.add_argument("--in", dest="inp", required=True, help="Background video")
    ap.add_argument("--out", dest="out", default="data/synth/synthetic.mp4")
    ap.add_argument("--scenario", choices=["abandoned", "loitering", "tampering", "run"],
                    required=True, help="Which anomaly to simulate")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--camera", default="SynthCam")
    ap.add_argument("--alerts-root", default="data/alerts")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.inp)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {args.inp}")
    ret, frame0 = cap.read()
    if not ret:
        raise RuntimeError("No frames in source video")
    H, W = frame0.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, args.fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer for {args.out}")

    # bag/person reference positions
    bag_xy = (int(W*0.6), int(H*0.6))
    person_xy = (int(W*0.3), int(H*0.65))

    # Logger
    logger = AlertLogger(root=args.alerts_root, camera=args.camera, privacy=True)

    fps = args.fps
    total_frames = int(args.duration * fps)
    t0 = datetime.utcnow()

    alert_fired = False
    for i in range(total_frames):
        t = t0 + timedelta(seconds=i / fps)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok: break

        simulate_scenario(frame, i, fps, args.scenario, bag_xy, person_xy, W, H)
        put_ts(frame, t)
        writer.write(frame)

        # Fire alert at right time
        now_s = i / fps
        if not alert_fired:
            if args.scenario == "abandoned" and now_s >= 7:
                disp = frame.copy()
                tag_alert(disp, "abandoned_object")
                logger.save(disp, frame, i, "abandoned_object", 999,
                            extra={"note": "synthetic:abandoned"})
                alert_fired = True
            elif args.scenario == "loitering" and now_s >= 6:
                disp = frame.copy()
                tag_alert(disp, "loitering")
                logger.save(disp, frame, i, "loitering", 1000,
                            extra={"note": "synthetic:loitering"})
                alert_fired = True
            elif args.scenario == "tampering" and now_s >= 6:
                disp = frame.copy()
                tag_alert(disp, "tampering")
                logger.save(disp, frame, i, "tampering", 1001,
                            extra={"note": "synthetic:tampering"})
                alert_fired = True
            elif args.scenario == "run" and now_s >= 2:
                disp = frame.copy()
                tag_alert(disp, "unusual_run")
                logger.save(disp, frame, i, "unusual_run", 1002,
                            extra={"note": "synthetic:run"})
                alert_fired = True

    cap.release()
    writer.release()
    print(f"[OK] Scenario '{args.scenario}' complete. Video saved at {args.out}")


if __name__ == "__main__":
    main()
