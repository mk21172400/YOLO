from ultralytics import YOLO

# Load the pre-trained YOLOv8n model (nano version, fastest for beginners)
model = YOLO("yolov8n.pt")

# Run prediction on an image
results = model.predict(source="https://ultralytics.com/images/team.jpg", show=True)

# Save results in 'runs/predict' folder automatically
print("Detection complete. Results saved in 'runs/predict' folder.")
