import cv2

COLORS = {
    0: (36,255,12),     # person
    24:(255,180,0),     # backpack
    26:(255,180,0),     # handbag
    28:(255,180,0)      # suitcase
}

def draw_tracks(frame, tracks):
    for t in tracks:
        x1,y1,x2,y2 = t["xyxy"].astype(int)
        cls = t["cls"]; tid = t["id"]; conf = t["conf"]
        cv2.rectangle(frame, (x1,y1), (x2,y2), COLORS.get(cls,(0,255,255)), 2)
        cv2.putText(frame, f"id{tid}:{cls}@{conf:.2f}", (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 2)
        cv2.putText(frame, f"id{tid}:{cls}@{conf:.2f}", (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    return frame

def tag_alert(frame, text):
    import cv2
    cv2.putText(frame, f"ALERT: {text}", (12,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 3)
    cv2.putText(frame, f"ALERT: {text}", (12,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    return frame

def highlight_track(frame, tracks, target_id, color=(0,0,255), thickness=4):
    """
    Draw a thick box + id label for the specific track.
    Returns True if drawn.
    """
    for t in tracks:
        if int(t["id"]) == int(target_id):
            x1,y1,x2,y2 = map(int, t["xyxy"])
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, thickness)
            cv2.putText(frame, f"id{target_id}", (x1, max(0,y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            # optional: center dot
            cx, cy = (x1+x2)//2, (y1+y2)//2
            cv2.circle(frame, (cx,cy), 5, color, -1)
            return True
    return False

def crop_track(frame, tracks, target_id, pad=10):
    """
    Return a cropped image around target_id, or None if not found.
    """
    for t in tracks:
        if int(t["id"]) == int(target_id):
            x1,y1,x2,y2 = map(int, t["xyxy"])
            h,w = frame.shape[:2]
            x1 = max(0, x1-pad); y1 = max(0, y1-pad)
            x2 = min(w-1, x2+pad); y2 = min(h-1, y2+pad)
            return frame[y1:y2, x1:x2].copy()
    return None
