from ultralytics import YOLO
import cv2

# Load the pre-trained YOLOv8n model (nano version, fastest for beginners)
model = YOLO("yolov8n.pt")

# Run prediction on an image (detect people only, class=0)
results = model.predict(source="https://ultralytics.com/images/10-1.jpg", classes=[0], conf=0.5, save=False, show=False)

# Get the annotated image
annotated = results[0].plot()

# Count detected persons
person_count = len(results[0].boxes)

# Decide alert color and text
if person_count > 10:
    alert_color = (0, 0, 255)   # Red in BGR
    alert_text = f"ALERT! Crowd Count: {person_count}"
else:
    alert_color = (0, 255, 0)   # Green in BGR
    alert_text = f"Safe: People Count = {person_count}"

# Put alert text on the image
cv2.putText(annotated, alert_text, (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, alert_color, 3)

# Show the result
cv2.imshow("Crowd Detection Alert", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save annotated result
cv2.imwrite("crowd_alert_result.jpg", annotated)

print("✅ Detection complete. Result saved as 'crowd_alert_result.jpg'")
