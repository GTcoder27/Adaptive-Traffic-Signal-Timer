from ultralytics import YOLO
import cv2
import cvzone
import math

# Load YOLOv8 model
model = YOLO('yolov8n.pt')  

# Open video file
cap = cv2.VideoCapture("./videos/1.mp4")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Load & resize mask only once
mask = cv2.imread("./Images/mask.png")
ret, first_frame = cap.read()
if ret:
    mask = cv2.resize(mask, (first_frame.shape[1], first_frame.shape[0]))

# Define vehicle classes
VEHICLE_CLASSES = {"car", "truck", "bus", "motorbike"}

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    # Apply mask
    imgRegion = cv2.bitwise_and(img, mask)

    # Run inference (faster than stream=True)
    results = model.predict(imgRegion, conf=0.3, verbose=False)

    for r in results:
        for box in r.boxes:
            # Extract coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            # Confidence score
            conf = round(float(box.conf[0]), 2)

            # Get class name
            cls = int(box.cls[0])
            currentClass = model.names[cls]

            # Filter for vehicles with confidence > 0.3
            if currentClass in VEHICLE_CLASSES and conf > 0.3:
                # Draw bounding box & label
                cvzone.cornerRect(img, (x1, y1, w, h), l=10, rt=2, colorR=(0, 255, 0))
                cvzone.putTextRect(img, f'{currentClass} {conf:.2f}', (x1, max(35, y1 - 10)), scale=0.6, thickness=1, offset=3)

    # Display output
    cv2.imshow("Vehicle Detection", img)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
