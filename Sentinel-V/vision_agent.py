import cv2
from ultralytics import YOLO

class VisionAgent:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        # Detect vehicles, persons, and other industrial objects
        self.hazard_labels = ["car", "truck", "bus", "motorcycle", "forklift", "person"]
        print("✅ VisionAgent: YOLO model loaded successfully.")

    def process_frame(self, frame):
        """
        Run YOLO detection on a frame.
        Returns: (annotated_frame, list_of_detected_object_labels)
        """
        # conf=0.25: Balanced sensitivity — avoids too many false positives
        results = self.model(frame, conf=0.25, verbose=False)
        detected_objects = []

        for r in results:
            for box in r.boxes:
                label = self.model.names[int(box.cls)].lower()
                conf = float(box.conf)

                if label in self.hazard_labels:
                    detected_objects.append(label)

                    # Draw bounding box — RED for vehicles, YELLOW for persons
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    is_vehicle = label in ["car", "truck", "bus", "motorcycle", "forklift"]
                    color = (0, 0, 255) if is_vehicle else (0, 255, 255)
                    thickness = 4 if is_vehicle else 2

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                    tag = f"⚠ {label.upper()} {conf*100:.0f}%"
                    cv2.putText(frame, tag, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame, detected_objects