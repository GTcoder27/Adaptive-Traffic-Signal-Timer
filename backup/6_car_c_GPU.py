from openvino.runtime import Core
import cv2
import numpy as np
import cvzone
import math
from car_counting.sort import Sort  # Make sure you have SORT tracker installed

# Load OpenVINO model
ie = Core()
model_path = "./gpu_yolo/yolov8n.xml"
model = ie.compile_model(model=model_path, device_name="GPU")  # Use "GPU" for Intel Iris Xe

# Get model input details
input_layer = model.input(0)
input_shape = input_layer.shape  # [1, 3, 640, 640]

# Class names (COCO dataset)
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "potted plant", "bed",
              "dining table", "toilet", "tv monitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair dryer", "toothbrush"]

# Open video
cap = cv2.VideoCapture("./videos/1.mp4")

mask = cv2.imread("./Images/mask.png")

# Tracking (SORT Tracker)
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# Counting line limits
limits = [250, 400, 820, 400]  # [x1, y1, x2, y2]
totalCount = []

def preprocess(frame):
    """
    Preprocess the frame to match OpenVINO model input requirements.
    """
    frame_resized = cv2.resize(frame, (input_shape[3], input_shape[2]))  # Resize to 640x640
    frame_transposed = frame_resized.transpose((2, 0, 1))  # Convert HWC to CHW
    frame_input = np.expand_dims(frame_transposed, axis=0).astype(np.float32)  # Add batch dimension
    return frame_input

while True:
    success, img = cap.read()
    if not success:
        break

    # Resize mask to video size
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

    # Apply mask
    imgRegion = img

    # Preprocess frame
    input_tensor = preprocess(imgRegion)

    # Run inference
    results = model([input_tensor])[model.outputs[0]]

    # Process model output
    detections = np.empty((0, 5))

    for result in results[0]:  # Iterate over detections
        x1, y1, x2, y2, conf, cls = result[:6]

        if conf > 0.3:  # Confidence threshold
            cls = int(cls)
            if classNames[cls] in ["car", "truck", "bus", "motorbike"]:
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))

    # Update tracker
    resultsTracker = tracker.update(detections)

    # Draw counting line
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)

    # Draw detections
    for result in resultsTracker:
        x1, y1, x2, y2, track_id = map(int, result)

        # Draw bounding box
        cvzone.cornerRect(img, (x1, y1, x2 - x1, y2 - y1), l=5, rt=2, colorR=(255, 0, 0))

        # Display tracking ID
        cvzone.putTextRect(img, f'ID {track_id}', (max(0, x1), max(35, y1)), scale=1, thickness=2, offset=10)

        # Compute center of the object
        cx, cy = x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        # Check if vehicle crossed counting line
        if limits[0] < cx < limits[2] and limits[1] - 10 < cy < limits[1] + 10:
            if track_id not in totalCount:
                totalCount.append(track_id)

    # Display total count
    cvzone.putTextRect(img, f'Count: {len(totalCount)}', (50, 50), scale=1, thickness=2, offset=10)

    # Show image
    cv2.imshow("Vehicle Counting", img)

    cv2.waitKey(1)
    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
