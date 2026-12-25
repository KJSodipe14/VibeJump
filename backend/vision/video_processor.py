import numpy as np
import cv2 as cv

cap = cv.VideoCapture("sample_videos/triple_jump.MOV")

if not cap.isOpened():
    print("Error opening video")
else:
    print("Video opened successfully")
    while True:
        ret, frame = cap.read()
        if ret:
            cv.imshow("VibeJump", frame)
            if cv.waitKey(33) == ord('q'):
                break
        else:
            break
        
cap.release()
cv.destroyAllWindows()