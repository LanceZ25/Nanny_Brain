import cv2
from ultralytics import YOLO

# 1. Load the model
model = YOLO('yolov8n.pt') 

# 2. DEFINITIVE CLASS IDs for YOLOv8 (COCO Dataset)
# 0 = Person, 16 = Dog
TARGET_CLASSES = [0, 16] 

cap = cv2.VideoCapture(0)

print("--- AI Nanny Vision: Targeted Mode ---")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # REPLACED: Use 'classes' argument to filter out all objects except Person and Dog
    results = model(frame, conf=0.25, classes=TARGET_CLASSES, verbose=False)
    
    dog_found = False
    
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            name = model.names[class_id]
            x1, y1, x2, y2 = box.xyxy[0]

            if name == "dog":
                dog_found = True
                color = (0, 255, 0) # Green for target
                label = "TARGET: DOG"
            else:
                color = (255, 0, 0) # Blue for person
                label = "PERSON"

            # Draw only the filtered objects
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, label, (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Simple movement feedback on screen
    status_color = (0, 255, 0) if dog_found else (0, 0, 255)
    status_text = "DOG DETECTED" if dog_found else "SEARCHING..."
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    cv2.imshow("Nanny Vision - Dog Only", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()