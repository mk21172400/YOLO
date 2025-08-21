from ultralytics import YOLO
import cv2

# Load YOLOv8 model (nano version = fast)
model = YOLO("yolov8n.pt")

# Open webcam (0 = default cam, change if multiple cameras)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO on the frame (only detect 'person' class = 0)
    results = model.predict(frame, classes=[0], conf=0.5, verbose=False)

    # Get annotated frame
    annotated = results[0].plot()

    # Count number of people
    person_count = len(results[0].boxes)

    # Decide alert color and text
    if person_count > 10:
        alert_color = (0, 0, 255)   # Red
        alert_text = f"ALERT! Crowd Count: {person_count}"
    else:
        alert_color = (0, 255, 0)   # Green
        alert_text = f"Safe: People Count = {person_count}"

    # Draw alert text on frame
    cv2.putText(annotated, alert_text, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, alert_color, 3)

    # Show frame
    cv2.imshow("Crowd Detection Alert - Webcam", annotated)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

