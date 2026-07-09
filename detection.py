import cv2
from ultralytics import YOLO


class DisasterDetector:
    """YOLOv8-based detector for disaster response use cases."""

    def __init__(self, model_path: str = "yolo26n.pt", conf_threshold: float = 0.25, iou_threshold: float = 0.45, image_size: int = 1280):
        self.model = YOLO(model_path)
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size

        # Target classes to track in alerts/output.
        self.target_classes = {
            "person",
            "fire",
            "flood",
            "collapsed_building",
        }

    def _normalize_label(self, label: str) -> str:
        return label.strip().lower().replace(" ", "_")

    def detect(self, image_path: str):
        """
        Runs detection on one image.

        Returns:
            annotated_image (numpy.ndarray)
            detections (list[dict]):
                {
                    "disaster_type": str,
                    "confidence": float,
                    "bbox": (x1, y1, x2, y2)
                }
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            verbose=False,
        )
        result = results[0]
        annotated = image.copy()
        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return annotated, detections

        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            raw_label = self.model.names.get(cls_id, str(cls_id))
            label = self._normalize_label(raw_label)

            if label not in self.target_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                {
                    "disaster_type": label,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                }
            )

            # Draw bounding box and confidence for disaster detections only.
            color = (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            draw_text = f"{label}: {conf:.2f}"
            cv2.putText(
                annotated,
                draw_text,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated, detections

    def detect_frame(self, frame):
        """
        Runs detection on an in-memory frame (BGR numpy array).

        Returns:
            annotated_frame (numpy.ndarray)
            detections (list[dict])
        """
        if frame is None:
            raise ValueError("Input frame is None")

        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            verbose=False,
        )
        result = results[0]
        annotated = frame.copy()
        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return annotated, detections

        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            raw_label = self.model.names.get(cls_id, str(cls_id))
            label = self._normalize_label(raw_label)

            if label not in self.target_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                {
                    "disaster_type": label,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                }
            )

            color = (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            draw_text = f"{label}: {conf:.2f}"
            cv2.putText(
                annotated,
                draw_text,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated, detections
