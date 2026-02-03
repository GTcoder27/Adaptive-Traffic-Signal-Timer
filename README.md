
# Adaptive Traffic Signal Timer🚦🚑

This project implements an intelligent traffic control system that combines a visual simulation of traffic flow with real-time computer vision detection. It is designed to optimize signal timing based on traffic density and prioritize emergency vehicles like ambulances.

## 📂 Project Overview

The system consists of three main components:

1. **Traffic Simulation:** A visual 4-way intersection simulation that adjusts signal timers dynamically based on vehicle density.
2. **Ambulance Detection:** An AI module to detect emergency vehicles from video feeds.
3. **Multi-Lane Traffic Counting:** A real-time system to count vehicles across four different camera feeds simultaneously using YOLOv8.

## 🛠️ Key Features

### 1. Dynamic Traffic Simulation (`simulation.py`)

* **Adaptive Timing:** Unlike static timers, this simulation calculates the green light duration based on the number and type of vehicles waiting in the lane.
* **Vehicle Types:** Simulates Cars, Buses, Trucks, Rickshaws, and Bikes, each with different speeds and "service times".
* **Visual Interface:** Uses Pygame to render a 4-way intersection, traffic lights, and moving vehicles.
* **Metrics:** Tracks total vehicles passed, lane-wise throughput, and efficiency metrics.

### 2. Emergency Vehicle Detection (`ambulance.py`)

* **YOLO Integration:** Uses a custom trained YOLO model (`ambulance_n.pt`) to specifically identify ambulances.
* **Real-time Bounding Boxes:** Draws bounding boxes and displays confidence scores for detected emergency vehicles.
* **Priority Handling:** Designed to act as the trigger for changing traffic signals to green when an ambulance is detected.

### 3. Four-Lane Density Analysis (`four_lane.py`)

* **Multi-Threading:** Processes four separate video feeds concurrently using Python threading.
* **Object Detection:** Uses `yolov8n.pt` to detect specific vehicle classes (Car, Motorcycle, Bus, Truck).
* **Grid Display:** Stitches four video outputs into a single 2x2 Full HD display window for monitoring an entire intersection.

## 💻 Tech Stack & Dependencies

The project is built using Python. You will need the following libraries:

* **Pygame:** For the simulation GUI.
* **Ultralytics (YOLO):** For object detection models.
* **OpenCV (`cv2`):** For video processing and image handling.
* **Cvzone:** For UI elements in the computer vision modules.
* **NumPy:** For matrix operations in video stitching.

## 📂 Directory Structure

Based on the code paths, your project directory should look like this:

```
├── simulation.py          # Main simulation logic
├── ambulance.py           # Ambulance detection script
├── four_lane.py           # 4-way traffic counting script
├── ambulance_n.pt         # Custom YOLO model for ambulances
├── yolov8n.pt             # Standard YOLO model
├── images/                # Assets for simulation.py
│   ├── intersection.png
│   ├── signals/           # (red.png, yellow.png, green.png)
│   ├── right/             # Vehicle images for right lane
│   ├── left/              # Vehicle images for left lane
│   ├── up/                # Vehicle images for up lane
│   └── down/              # Vehicle images for down lane
└── videos/                # Test footage
    ├── new.mp4
    ├── 1.mp4
    ├── 2.mp4
    ├── 4.mp4
    └── 5.mp4

```

## 🚀 How to Run

### 1. Running the Simulation

This script launches the Pygame window to simulate the adaptive traffic logic.

```bash
python simulation.py

```

*Note: Ensure all image assets are placed correctly in the `images/` folder as referenced in the code.*

### 2. Running Ambulance Detection

This script processes a video file to detect ambulances.

```bash
python ambulance.py

```

*Requirement: Ensure `ambulance_n.pt` is present in the root directory.*

### 3. Running Multi-View Traffic Counting

This script opens four video feeds and counts traffic in real-time.

```bash
python four_lane.py

```

*Requirement: Ensure video files (`1.mp4`, `2.mp4`, etc.) exist in the `./videos/` folder.*

## ⚙️ Configuration

* **Simulation Settings:** You can modify `simTime`, `defaultRed`, `defaultGreen`, and vehicle speeds directly in `simulation.py`.
* **Detection Confidence:** Adjust the confidence threshold in the YOLO loop within `ambulance.py` if detections are too strict or too loose.
* **Vehicle Classes:** To detect different objects in `four_lane.py`, modify the `VEHICLE_CLASSES` list (IDs based on COCO dataset).

---

**Disclaimer:** This project uses threading to handle simultaneous video processing and simulation logic. Performance may vary based on hardware capabilities (GPU recommended for YOLO).
