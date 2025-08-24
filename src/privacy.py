import cv2

_face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def blur_faces_bgr(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = _face.detectMultiScale(gray, 1.2, 5, minSize=(24,24))
    for (x, y, w, h) in faces:
        roi = frame_bgr[y:y+h, x:x+w]
        frame_bgr[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (31,31), 0)
    return frame_bgr
