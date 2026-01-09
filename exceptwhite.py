import cv2 # package of AI
import numpy as np

#Lets capture the camera. 0 for webcam. if you want other webcam then we can change to index to 1, 2
cap = cv2.VideoCapture(0)

#Lets load the frame
while True:
    _, frame = cap.read()
   
    #we convert this format to hsv , bgr library this is color format red, green, blue, we are frame with hsv which use to select the color

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    low = np.array([0,42,0])
    high = np.array([179,255,255])
    
    mask = cv2.inRange(hsv_frame, low, high)
    res = cv2.bitwise_and(frame, frame, mask=mask)
# Lets frame on the windows  
    cv2.imshow("Frame", frame)
    cv2.imshow('Result',res)
# weight key event which is 1 and which is 27 then break the loop that means we are going to stop the loop
    key = cv2.waitKey(1)
    if key == 27:
        break
