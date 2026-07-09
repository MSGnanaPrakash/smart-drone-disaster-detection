import csv
import os


class DetectionLogger:
    def __init__(self, csv_path: str = "detections_log.csv"):
        self.csv_path = csv_path
        self.headers = [
            "image_name",
            "disaster_type",
            "incident_type",
            "severity_level",
            "confidence",
            "latitude",
            "longitude",
            "timestamp",
        ]
        self._ensure_file()

    def _ensure_file(self):
        if (not os.path.exists(self.csv_path)) or os.path.getsize(self.csv_path) == 0:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self.headers)

    def log_detections(self, image_name: str, detections: list):
        if not detections:
            return

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for det in detections:
                writer.writerow(
                    [
                        image_name,
                        det["disaster_type"],
                        det.get("incident_type", "Unknown"),
                        det.get("severity_level", "Low"),
                        f"{det['confidence']:.4f}",
                        det["latitude"],
                        det["longitude"],
                        det["timestamp"],
                    ]
                )
