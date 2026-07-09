import os
import smtplib

from dotenv import load_dotenv

from alert import EmailAlertSystem

load_dotenv()

SENDER_EMAIL = os.getenv("SENDER_EMAIL", "")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD", "")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL", "")
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
TEST_IMAGE_PATH = os.getenv("TEST_IMAGE_PATH", "")


def main():
    required = {
        "SENDER_EMAIL": SENDER_EMAIL,
        "SENDER_PASSWORD": SENDER_PASSWORD,
        "RECEIVER_EMAIL": RECEIVER_EMAIL,
    }
    missing = [k for k, v in required.items() if not v]

    if missing:
        print("Missing environment variables:", ", ".join(missing))
        return

    alerter = EmailAlertSystem(
        smtp_server=SMTP_SERVER,
        smtp_port=SMTP_PORT,
        sender_email=SENDER_EMAIL,
        sender_password=SENDER_PASSWORD,
        receiver_email=RECEIVER_EMAIL,
        cooldown_seconds=0,
    )

    test_detections = [
        {
            "disaster_type": "Flood",
            "incident_type": "Flood",
            "severity_level": "Medium",
            "confidence": 0.73,
            "latitude": 18.28,
            "longitude": 142.69,
        }
    ]

    try:
        ok, msg = alerter.send_alert(test_detections, image_path=TEST_IMAGE_PATH)
        print("TEST RESULT:", msg if ok else f"FAILED: {msg}")
    except smtplib.SMTPAuthenticationError:
        print(
            "TEST RESULT: FAILED: Gmail rejected login. Use a Gmail App Password "
            "(Google Account -> Security -> App passwords)."
        )
    except Exception as exc:
        print(f"TEST RESULT: FAILED: {exc}")


if __name__ == "__main__":
    main()
