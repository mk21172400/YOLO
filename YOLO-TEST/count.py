import cv2
from ultralytics import YOLO

# Load YOLOv8 pre-trained model (n = nano, fastest; s/m/l are bigger and more accurate)
model = YOLO("yolov8n.pt")

# Open webcam (change 0 to video file path if needed)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO on the frame (class 0 = person)
    results = model.predict(frame, conf=0.5, classes=[0], verbose=False)

    # Annotate detections
    annotated = results[0].plot()

    # Count number of people
    person_count = len(results[0].boxes)

    # Put count text on frame
    cv2.putText(annotated, f"People Count: {person_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    # Show frame
    cv2.imshow("Crowd Detection (YOLOv8)", annotated)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
