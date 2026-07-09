import argparse
import os
from datetime import datetime

import cv2
from dotenv import load_dotenv

from detection import DisasterDetector
from gps import generate_random_gps
from logger import DetectionLogger

load_dotenv()

LOG_FILE = "detections_log.csv"
MODEL_PATH = os.getenv("MODEL_PATH", "yolo26n.pt")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "1280"))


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


def detect_from_stream(
    source,
    detector,
    logger,
    display=True,
    output_video_path=None,
    log_every_n_frames=15,
    max_frames=0,
):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream/source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_video_path:
        os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_idx = 0
    total_logged = 0
    total_with_detections = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        annotated, detections = detector.detect_frame(frame)
        now = datetime.now().isoformat(timespec="seconds")
        incident_type, severity_level = infer_incident_and_severity(detections)

        for det in detections:
            lat, lon = generate_random_gps()
            det["latitude"] = lat
            det["longitude"] = lon
            det["timestamp"] = now
            det["incident_type"] = incident_type
            det["severity_level"] = severity_level

        if detections:
            total_with_detections += 1
            cv2.putText(
                annotated,
                f"{incident_type} | {severity_level} | count={len(detections)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if frame_idx % max(1, log_every_n_frames) == 0 and detections:
            log_name = f"stream_frame_{frame_idx:06d}.jpg"
            logger.log_detections(log_name, detections)
            total_logged += len(detections)

        if writer is not None:
            writer.write(annotated)

        if display:
            cv2.imshow("Disaster Live Detection (press 'q' to quit)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        frame_idx += 1
        if max_frames > 0 and frame_idx >= max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    if display:
        cv2.destroyAllWindows()

    return frame_idx, total_with_detections, total_logged


def main():
    parser = argparse.ArgumentParser(
        description="Run disaster detection on video file or webcam stream."
    )
    parser.add_argument(
        "--video",
        default="",
        help="Path to a video file. If omitted, webcam live stream is used.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam index for live stream mode (default: 0).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window.",
    )
    parser.add_argument(
        "--save-video",
        default="",
        help="Optional output path for annotated video (e.g., output_videos/live.mp4).",
    )
    parser.add_argument(
        "--log-every-n-frames",
        type=int,
        default=15,
        help="Log detections every N frames (default: 15).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames. 0 means process full stream (default: 0).",
    )
    args = parser.parse_args()

    detector = DisasterDetector(
        model_path=MODEL_PATH,
        conf_threshold=CONF_THRESHOLD,
        iou_threshold=IOU_THRESHOLD,
        image_size=IMAGE_SIZE,
    )
    logger = DetectionLogger(csv_path=LOG_FILE)

    source = args.video if args.video else args.camera_index
    mode = "video file" if args.video else "webcam live"
    print(f"Starting {mode} detection...")

    frames, frames_with_detections, logged = detect_from_stream(
        source=source,
        detector=detector,
        logger=logger,
        display=not args.no_display,
        output_video_path=args.save_video or None,
        log_every_n_frames=args.log_every_n_frames,
        max_frames=args.max_frames,
    )

    print("\n=== Video Detection Summary ===")
    print(f"Mode: {mode}")
    print(f"Frames processed: {frames}")
    print(f"Frames with detections: {frames_with_detections}")
    print(f"Logged detections: {logged}")
    if args.save_video:
        print(f"Annotated video saved to: {args.save_video}")
    print(f"CSV log: {LOG_FILE}")


if __name__ == "__main__":
    main()
