from ultralytics import YOLO
import cv2
import cvzone
import math

cap = cv2.VideoCapture("./videos/new.mp4")

model = YOLO('ambulance_n.pt') 

classNames = ['Ambulance','Car']

while True:
    success, img = cap.read()
    results = model(img, stream=True)   
    for r in results :
        boxes = r.boxes
        for box in boxes :

            x1,y1,x2,y2 = box.xyxy[0]
            x1,y1,x2,y2 = int(x1), int(y1), int(x2), int(y2) 
            w,h = x2-x1, y2-y1
            cvzone.cornerRect(img,(x1,y1,w,h))

            conf = math.ceil(box.conf[0]*100)/100
            print(conf)

            # classname 
            cls = int(box.cls[0])
            cvzone.putTextRect(img,f'{classNames[cls]} {conf}',(max(0,x1),max(38,y1)),scale=0.8,thickness=2,offset=3)


    cv2.imshow("Image", img)
    cv2.waitKey(1)





