#A Gender and Age Detection program by Mahesh Sawant

import cv2
import math
import argparse
import threading
import time

def highlightFace(net, frame, conf_threshold=0.7):
    frameOpencvDnn=frame.copy()
    frameHeight=frameOpencvDnn.shape[0]
    frameWidth=frameOpencvDnn.shape[1]
    blob=cv2.dnn.blobFromImage(frameOpencvDnn, 1.0, (300, 300), [104, 117, 123], True, False)

    net.setInput(blob)
    detections=net.forward()
    faceBoxes=[]
    for i in range(detections.shape[2]):
        confidence=detections[0,0,i,2]
        if confidence>conf_threshold:
            x1=int(detections[0,0,i,3]*frameWidth)
            y1=int(detections[0,0,i,4]*frameHeight)
            x2=int(detections[0,0,i,5]*frameWidth)
            y2=int(detections[0,0,i,6]*frameHeight)
            faceBoxes.append([x1,y1,x2,y2])
            cv2.rectangle(frameOpencvDnn, (x1,y1), (x2,y2), (0,255,0), int(round(frameHeight/150)), 8)
    return frameOpencvDnn,faceBoxes


parser=argparse.ArgumentParser()
parser.add_argument('--image')

args=parser.parse_args()

faceProto="opencv_face_detector.pbtxt"
faceModel="opencv_face_detector_uint8.pb"
ageProto="age_deploy.prototxt"
ageModel="age_net.caffemodel"
genderProto="gender_deploy.prototxt"
genderModel="gender_net.caffemodel"

MODEL_MEAN_VALUES=(78.4263377603, 87.7689143744, 114.895847746)
ageList=['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList=['Male','Female']

faceNet=cv2.dnn.readNet(faceModel,faceProto)
ageNet=cv2.dnn.readNet(ageModel,ageProto)
genderNet=cv2.dnn.readNet(genderModel,genderProto)

# Threaded video capture to improve UI responsiveness
class VideoStream:
    def __init__(self, src=0):
        self.src = src
        self.cap = cv2.VideoCapture(src)
        self.stopped = False
        self.grabbed = False
        self.frame = None
        self.lock = threading.Lock()

    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        while not self.stopped:
            grabbed, frame = self.cap.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
            if not grabbed:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.grabbed, None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        try:
            self.cap.release()
        except:
            pass


padding=20

# Create a named window and configure it. Use `f` to toggle fullscreen, `q` or ESC to quit.
window_name = "Detecting age and gender"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
is_fullscreen = True
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)

# Start video (threaded). If an image path is provided, open it directly with cv2.VideoCapture wrapper.
video = VideoStream(args.image if args.image else 0).start()

# FPS calculation
fps = 0.0
frame_count = 0
fps_t0 = time.time()

def draw_label(img, text, left, top, bg_color=(0, 128, 255)):
    """Draw text with a filled rectangle background for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    margin = 6
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (left, top - h - margin), (left + w + margin, top + 4), bg_color, -1)
    cv2.putText(img, text, (left + 3, top - 3), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

def overlay_panel(img, lines, alpha=0.5):
    """Draw a semi-transparent panel at the top-left with the provided lines of text."""
    panel_w = 360
    panel_h = 18 + 22 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (50, 50, 50), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    y = 30
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1, cv2.LINE_AA)
        y += 22


while True:
    hasFrame, frame = video.read()
    if not hasFrame:
        # If using an image file and it wasn't read yet, wait a bit and continue
        time.sleep(0.01)
        continue

    resultImg, faceBoxes = highlightFace(faceNet, frame)
    if not faceBoxes:
        # Keep quiet in normal runs; only print occasionally to avoid log spam
        pass

    for faceBox in faceBoxes:
        face = frame[max(0, faceBox[1] - padding):
                     min(faceBox[3] + padding, frame.shape[0] - 1), max(0, faceBox[0] - padding)
                     :min(faceBox[2] + padding, frame.shape[1] - 1)]

        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
        genderNet.setInput(blob)
        genderPreds = genderNet.forward()
        gender = genderList[genderPreds[0].argmax()]

        ageNet.setInput(blob)
        agePreds = ageNet.forward()
        age = ageList[agePreds[0].argmax()]

        label = f'{gender}, {age}'
        draw_label(resultImg, label, max(5, faceBox[0]), max(30, faceBox[1]))

    # Update FPS every few frames
    frame_count += 1
    if frame_count >= 10:
        t1 = time.time()
        fps = frame_count / (t1 - fps_t0) if (t1 - fps_t0) > 0 else 0.0
        fps_t0 = t1
        frame_count = 0

    # Overlay panel with FPS and controls
    lines = [f'FPS: {fps:.1f}', "Controls: 'f' fullscreen, 'q' or ESC quit"]
    overlay_panel(resultImg, lines)

    cv2.imshow(window_name, resultImg)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    if key == ord('f'):
        is_fullscreen = not is_fullscreen
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)

# Cleanup
video.stop()
cv2.destroyAllWindows