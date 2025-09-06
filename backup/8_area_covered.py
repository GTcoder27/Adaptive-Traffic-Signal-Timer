import cv2
import numpy as np
import threading
from ultralytics import YOLO

# Load YOLOv8 model (Replace with your trained model if needed)
model = YOLO("yolov8n.pt")

# Define vehicle classes (COCO dataset indexes)
VEHICLE_CLASSES = [2, 3, 5, 7]  # Car, Motorcycle, Bus, Truck

# Global dictionary to store frames from multiple threads
video_frames = {}
lock = threading.Lock()

def process_video(video_path, index):
    cap = cv2.VideoCapture(video_path)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)  # Run YOLOv8 on the frame
        total_vehicle_area = 0

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])  # Get class index
                if cls in VEHICLE_CLASSES:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box
                    
                    # Calculate area of bounding box
                    area = (x2 - x1) * (y2 - y1)
                    total_vehicle_area += area
                    
                    conf = box.conf[0].item()  # Confidence score
                    label = f"{area}" 
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Display total vehicle area
        cv2.putText(frame, f"Area covered : {total_vehicle_area/1000} %", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)   # it can change according to size of lane or road

        # Resize frame and store in dictionary
        with lock:
            video_frames[index] = cv2.resize(frame, (960, 540))  # Resizing for Full HD split

    cap.release()


video_files = ["./videos/1.mp4", "./videos/2.mp4", "./videos/5.mp4", "./videos/4.mp4"]

# Start processing videos in separate threads
threads = []
for i, video in enumerate(video_files):
    thread = threading.Thread(target=process_video, args=(video, i))
    thread.start()
    threads.append(thread)

# OpenCV window setup
cv2.namedWindow("Multi-Video Vehicle Area Measurement", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Multi-Video Vehicle Area Measurement", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    with lock:
        frames = [video_frames.get(i, np.zeros((540, 960, 3), dtype=np.uint8)) for i in range(4)]

    # Create 2x2 grid
    top_row = cv2.hconcat(frames[:2])
    bottom_row = cv2.hconcat(frames[2:])
    combined = cv2.vconcat([top_row, bottom_row])

    # Show fullscreen output
    cv2.imshow("Multi-Video Vehicle Area Measurement", combined)  # This line was incorrect

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Wait for all threads to complete
for thread in threads:
    thread.join()

cv2.destroyAllWindows()


