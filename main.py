import argparse
import os
import subprocess
import sys
from datetime import datetime

import cv2
from dotenv import load_dotenv

from alert import EmailAlertSystem
from detection import DisasterDetector
from gps import generate_random_gps
from logger import DetectionLogger

load_dotenv()

INPUT_DIR = "input_images"
OUTPUT_DIR = "output_images"
LOG_FILE = "detections_log.csv"
DETECTED_DIR="detected_only"
# Set your custom-trained model path if needed.
# Example: MODEL_PATH = "models/disaster_yolov8.pt"
MODEL_PATH = os.getenv("MODEL_PATH", "yolo26n.pt")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "1280"))

# Email config: Gmail defaults are automatic.
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SENDER_EMAIL = os.getenv("SENDER_EMAIL", "")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD", "")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL", "")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
LAUNCH_DASHBOARD_DEFAULT = os.getenv("LAUNCH_DASHBOARD", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}


def format_disaster_label(label: str) -> str:
    return label.replace("_", " ").title()


def infer_incident_and_severity(detections):
    if not detections:
        return "No Incident", "None"

    labels = [det.get("disaster_type", "unknown") for det in detections]
    max_conf = max(float(det.get("confidence", 0.0)) for det in detections)
    total = len(detections)
    person_count = labels.count("person")

    if "fire" in labels:
        incident = "Fire"
        severity = "High" if max_conf >= 0.8 or total >= 3 else "Medium"
    elif "flood" in labels:
        incident = "Flood"
        severity = "High" if max_conf >= 0.8 or total >= 3 else "Medium"
    elif "collapsed_building" in labels:
        incident = "Collapsed Building"
        severity = "High" if max_conf >= 0.75 or total >= 2 else "Medium"
    elif person_count > 0:
        incident = "Human Detected"
        if person_count >= 5 or max_conf >= 0.9:
            severity = "High"
        elif person_count >= 2 or max_conf >= 0.7:
            severity = "Medium"
        else:
            severity = "Low"
    else:
        incident = "Unknown"
        severity = "Low"

    return incident, severity


def draw_gps_overlay(image, detections):
    y = 25
    for idx, det in enumerate(detections, start=1):
        text = (
            f"{idx}. {det['disaster_type']} {det['confidence']:.2f} "
            f"GPS({det['latitude']}, {det['longitude']})"
        )
        cv2.putText(
            image,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 24


def build_alerter_or_none():
    required = {
        "SENDER_EMAIL": SENDER_EMAIL,
        "SENDER_PASSWORD": SENDER_PASSWORD,
        "RECEIVER_EMAIL": RECEIVER_EMAIL,
    }
    missing = [k for k, v in required.items() if not v]

    if missing:
        print(
            "Email alerts disabled. Missing environment variables: "
            f"{', '.join(missing)}"
        )
        return None

    return EmailAlertSystem(
        smtp_server=SMTP_SERVER,
        smtp_port=SMTP_PORT,
        sender_email=SENDER_EMAIL,
        sender_password=SENDER_PASSWORD,
        receiver_email=RECEIVER_EMAIL,
        cooldown_seconds=15,
    )


def launch_dashboard():
    app_path = os.path.join(os.getcwd(), "app.py")
    if not os.path.exists(app_path):
        print(f"[WARN] Streamlit app not found: {app_path}")
        return

    print(f"[INFO] Launching Streamlit dashboard: {app_path}")
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", app_path],
            check=False,
        )
    except Exception as e:
        print(f"[ERROR] Could not launch Streamlit dashboard: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Run disaster detection and optionally launch Streamlit dashboard."
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Skip launching Streamlit dashboard after detection.",
    )
    args = parser.parse_args()
    launch_dashboard_after_run = LAUNCH_DASHBOARD_DEFAULT and not args.no_dashboard

    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DETECTED_DIR,exist_ok=True)
    detector = DisasterDetector(
        model_path=MODEL_PATH,
        conf_threshold=CONF_THRESHOLD,
        iou_threshold=IOU_THRESHOLD,
        image_size=IMAGE_SIZE,
    )
    logger = DetectionLogger(csv_path=LOG_FILE)
    alerter = build_alerter_or_none()

    image_files = [
        f
        for f in os.listdir(INPUT_DIR)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]

    if not image_files:
        print(f"No input images found in '{INPUT_DIR}'.")
        if launch_dashboard_after_run:
            launch_dashboard()
        return

    total_detections = 0
    total_images_with_detections = 0

    for image_name in sorted(image_files):
        image_path = os.path.join(INPUT_DIR, image_name)

        try:
            annotated, detections = detector.detect(image_path)
        except Exception as e:
            print(f"[ERROR] {image_name}: {e}")
            continue

        timestamp = datetime.now().isoformat(timespec="seconds")

        for det in detections:
            lat, lon = generate_random_gps()
            det["latitude"] = lat
            det["longitude"] = lon
            det["timestamp"] = timestamp

        incident_type, severity_level = infer_incident_and_severity(detections)
        for det in detections:
            det["incident_type"] = incident_type
            det["severity_level"] = severity_level

        if detections:
            total_images_with_detections += 1
            total_detections += len(detections)
            draw_gps_overlay(annotated, detections)
            detected_path = os.path.join(DETECTED_DIR, image_name)
            cv2.imwrite(detected_path, annotated)
        output_path = os.path.join(OUTPUT_DIR, image_name)
        cv2.imwrite(output_path, annotated)
        logger.log_detections(image_name, detections)

        if alerter and detections:
            try:
                _, status = alerter.send_alert(detections, output_path)
                print(f"[ALERT] {image_name}: {status}")
            except Exception as e:
                print(f"[ALERT ERROR] {image_name}: {e}")

        if detections:
            print(f"[DETAILS] {image_name}")
            print(f"  Incident Type: {incident_type}")
            print(f"  Severity Level: {severity_level}")
            for idx, det in enumerate(detections, start=1):
                print(f"  Detection {idx}")
                print(f"  Detected Class: {format_disaster_label(det['disaster_type'])}")
                print(f"  Confidence Score: {det['confidence']:.2f}")
                print(f"  GPS Location: {det['latitude']}, {det['longitude']}")
                print("  Image: attached")
        else:
            print(f"[DETAILS] {image_name}")
            print("  No target class detected.")

        print(
            f"[PROCESSED] {image_name} | detections={len(detections)} | output={output_path}"
        )

    print("\n=== Detection Summary ===")
    print(f"Total images processed: {len(image_files)}")
    print(f"Images with detections: {total_images_with_detections}")
    print(f"Total detections: {total_detections}")
    print(f"CSV log: {LOG_FILE}")
    print(f"Annotated images folder: {OUTPUT_DIR}")

    if launch_dashboard_after_run:
        launch_dashboard()


if __name__ == "__main__":
    main()
