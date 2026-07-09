import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from detection import DisasterDetector
from gps import generate_random_gps
from logger import DetectionLogger

INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("output_images")
DETECTED_DIR = Path("detected_only")
LOG_FILE = Path("detections_log.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
LOG_COLUMNS = [
    "image_name",
    "disaster_type",
    "incident_type",
    "severity_level",
    "confidence",
    "latitude",
    "longitude",
    "timestamp",
]


def ensure_dirs() -> None:
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    DETECTED_DIR.mkdir(exist_ok=True)


def infer_incident_and_severity(detections: list[dict]) -> tuple[str, str]:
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


@st.cache_resource(show_spinner=False)
def get_detector(model_path: str, conf_threshold: float, iou_threshold: float, image_size: int):
    return DisasterDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        image_size=image_size,
    )


def load_logs() -> pd.DataFrame:
    if not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        df = pd.read_csv(LOG_FILE)
    except Exception:
        return pd.DataFrame(columns=LOG_COLUMNS)

    # Handle malformed/legacy logs where header row is missing.
    if not set(LOG_COLUMNS).issubset(set(df.columns)):
        try:
            df = pd.read_csv(LOG_FILE, header=None, names=LOG_COLUMNS)
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    # Drop accidental embedded header rows in data.
    if "image_name" in df.columns:
        df = df[df["image_name"] != "image_name"]

    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    return df


def process_image(image_path: Path, image_name: str, detector: DisasterDetector, logger: DetectionLogger):
    annotated, detections = detector.detect(str(image_path))
    timestamp = datetime.now().isoformat(timespec="seconds")
    incident_type, severity_level = infer_incident_and_severity(detections)

    for det in detections:
        lat, lon = generate_random_gps()
        det["latitude"] = lat
        det["longitude"] = lon
        det["timestamp"] = timestamp
        det["incident_type"] = incident_type
        det["severity_level"] = severity_level

    output_path = OUTPUT_DIR / image_name
    cv2.imwrite(str(output_path), annotated)
    logger.log_detections(image_name, detections)
    if detections:
        shutil.copy2(output_path, DETECTED_DIR / image_name)

    return output_path, detections, incident_type, severity_level


def dashboard():
    st.set_page_config(page_title="Disaster Management Dashboard", layout="wide")
    ensure_dirs()
    logger = DetectionLogger(csv_path=str(LOG_FILE))

    st.title("Disaster Management Dashboard")
    st.caption("YOLO-based detection for person, fire, flood, and collapsed building")

    with st.sidebar:
        st.header("Model Settings")
        model_path = st.text_input("Model path", value=os.getenv("MODEL_PATH", "yolo26n.pt"))
        conf_threshold = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
        iou_threshold = st.slider("IOU threshold", 0.10, 0.90, 0.45, 0.05)
        image_size = st.select_slider("Image size", options=[640, 960, 1280, 1536], value=1280)

        st.divider()
        st.subheader("Maintenance")
        clear_outputs = st.checkbox("Clear output_images")
        clear_detected = st.checkbox("Clear detected_only")
        clear_logs = st.checkbox("Clear detections_log.csv")
        if st.button("Apply Clear Actions", use_container_width=True):
            if clear_outputs:
                for p in OUTPUT_DIR.glob("*"):
                    if p.is_file():
                        p.unlink()
            if clear_detected:
                for p in DETECTED_DIR.glob("*"):
                    if p.is_file():
                        p.unlink()
            if clear_logs:
                LOG_FILE.write_text("", encoding="utf-8")
                DetectionLogger(csv_path=str(LOG_FILE))
            st.success("Clear actions completed.")

    detector = get_detector(model_path, conf_threshold, iou_threshold, image_size)

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Run Detection", "Logs & Analytics", "Detected Gallery"])

    with tab1:
        df = load_logs()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Input Images", len(list(INPUT_DIR.glob("*"))))
        col2.metric("Annotated Outputs", len(list(OUTPUT_DIR.glob("*"))))
        col3.metric("Detected-only Images", len(list(DETECTED_DIR.glob("*"))))
        col4.metric("Total Logged Detections", 0 if df.empty else len(df))

        st.markdown("### Active Setup")
        st.write(
            {
                "model_path": model_path,
                "confidence_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "image_size": image_size,
            }
        )

    with tab2:
        st.markdown("### Upload Images")
        files = st.file_uploader(
            "Select one or more images",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            accept_multiple_files=True,
        )

        st.markdown("### Or Use Existing input_images")
        existing = sorted(
            [p.name for p in INPUT_DIR.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        selected_existing = st.multiselect("Choose from input_images", options=existing)

        run = st.button("Run Detection", type="primary")

        if run:
            targets: list[tuple[Path, str]] = []

            for f in files or []:
                save_name = f.name
                save_path = INPUT_DIR / save_name
                if save_path.exists():
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_name = f"{Path(f.name).stem}_{stamp}{Path(f.name).suffix}"
                    save_path = INPUT_DIR / save_name
                save_path.write_bytes(f.getbuffer())
                targets.append((save_path, save_name))

            for name in selected_existing:
                targets.append((INPUT_DIR / name, name))

            if not targets:
                st.warning("No images selected.")
            else:
                for idx, (path, name) in enumerate(targets, start=1):
                    st.write(f"Processing {idx}/{len(targets)}: `{name}`")
                    try:
                        out_path, detections, incident, severity = process_image(
                            image_path=path,
                            image_name=name,
                            detector=detector,
                            logger=logger,
                        )
                    except Exception as exc:
                        st.error(f"{name}: {exc}")
                        continue

                    left, right = st.columns(2)
                    left.image(str(path), caption=f"Input: {name}", use_container_width=True)
                    right.image(str(out_path), caption=f"Output: {name}", use_container_width=True)
                    st.write(
                        {
                            "incident_type": incident,
                            "severity_level": severity,
                            "detections": len(detections),
                        }
                    )
                st.success("Detection run completed.")

    with tab3:
        df = load_logs()
        if df.empty:
            st.info("No detections logged yet.")
        else:
            st.markdown("### Filters")
            class_options = sorted(df["disaster_type"].dropna().unique().tolist())
            selected_classes = st.multiselect(
                "Disaster type", options=class_options, default=class_options
            )
            min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)

            filtered = df.copy()
            if selected_classes:
                filtered = filtered[filtered["disaster_type"].isin(selected_classes)]
            if "confidence" in filtered.columns:
                filtered = filtered[filtered["confidence"].fillna(0.0) >= min_conf]

            st.markdown("### Detections Table")
            st.dataframe(filtered, use_container_width=True)

            st.markdown("### Class Distribution")
            counts = filtered["disaster_type"].value_counts()
            st.bar_chart(counts)

    with tab4:
        images = sorted([p for p in DETECTED_DIR.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS])
        if not images:
            st.info("No detected images available.")
        else:
            cols = st.columns(3)
            for idx, path in enumerate(images):
                cols[idx % 3].image(str(path), caption=path.name, use_container_width=True)


if __name__ == "__main__":
    dashboard()
