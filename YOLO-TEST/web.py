from ultralytics import YOLO

# Load a small, fast model (downloaded automatically on first run)
model = YOLO("yolov8n.pt")

# Open default webcam (0). Press Ctrl+C in the terminal to stop.
# A window will pop up with live detections and results auto-saved to runs/
model.predict(source=0, show=True, conf=0.5)
