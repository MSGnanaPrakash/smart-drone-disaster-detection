import os
import smtplib
import time
from email.message import EmailMessage

class EmailAlertSystem:
    def __init__(
        self,
        smtp_server: str,
        smtp_port: int,
        sender_email: str,
        sender_password: str,
        receiver_email: str,
        cooldown_seconds: int = 15,
    ):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.sender_email = sender_email
        self.sender_password = sender_password
        self.receiver_email = receiver_email
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time = 0.0

    def _in_cooldown(self) -> bool:
        return (time.time() - self.last_alert_time) < self.cooldown_seconds

    def _image_subtype(self, image_path: str) -> str:
        ext = os.path.splitext(image_path)[1].lower()
        if ext in {".jpg", ".jpeg"}:
            return "jpeg"
        if ext == ".png":
            return "png"
        if ext == ".bmp":
            return "bmp"
        if ext in {".tif", ".tiff"}:
            return "tiff"
        return "octet-stream"

    def send_alert(self, detections: list, image_path: str = ""):
        """Send one alert email containing all detections for an image."""
        if not detections:
            return False, "No detections to alert."

        if self._in_cooldown():
            return False, "Alert skipped due to cooldown."

        primary_detection = detections[0]
        detected_class = primary_detection.get("disaster_type", "unknown")
        confidence = float(primary_detection.get("confidence", 0.0))
        latitude = primary_detection.get("latitude", "N/A")
        longitude = primary_detection.get("longitude", "N/A")
        incident_type = primary_detection.get("incident_type", "Unknown")
        severity_level = primary_detection.get("severity_level", "Low")

        msg = EmailMessage()
        msg["Subject"] = f"Disaster Alert - {incident_type}"
        msg["From"] = self.sender_email
        msg["To"] = self.receiver_email

        lines = [
            f"Subject: Disaster Alert - {incident_type}",
            "",
            f"Incident Type: {incident_type}",
            f"Severity Level: {severity_level}",
            f"Detected Class: {detected_class}",
            f"Confidence Score: {confidence:.2f}",
            f"GPS Location: {latitude}, {longitude}",
            "Image: attached" if image_path else "Image: not attached",
        ]

        msg.set_content("\n".join(lines))

        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:
                image_data = f.read()

            filename = os.path.basename(image_path)
            subtype = self._image_subtype(image_path)
            maintype = "image" if subtype != "octet-stream" else "application"
            msg.add_attachment(image_data, maintype=maintype, subtype=subtype, filename=filename)

        with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=30) as server:
            server.starttls()
            server.login(self.sender_email, self.sender_password)
            server.send_message(msg)

        self.last_alert_time = time.time()
        return True, "Alert sent."

