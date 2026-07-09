import argparse
import csv
import os
from collections import defaultdict

import cv2
from dotenv import load_dotenv

from detection import DisasterDetector

load_dotenv()

INPUT_DIR = "input_images"
MODEL_PATH = os.getenv("MODEL_PATH", "yolo26n.pt")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "1280"))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
CLASSES = ["fire", "flood", "collapsed_building", "person", "no_detection", "unknown"]


def infer_ground_truth_from_filename(image_name: str) -> str:
    name = image_name.lower()

    if "fire" in name:
        return "fire"
    if "flood" in name:
        return "flood"
    if "earthquake" in name or "collapse" in name or "collapsed" in name:
        return "collapsed_building"
    if "person" in name or "human" in name or "rescue" in name:
        return "person"
    return "unknown"


def infer_predicted_class(detections: list[dict]) -> str:
    if not detections:
        return "no_detection"

    best_detection = max(detections, key=lambda item: float(item.get("confidence", 0.0)))
    return best_detection.get("disaster_type", "unknown")


def build_confusion_matrix(rows: list[tuple[str, str]]) -> list[list[int]]:
    index = {label: idx for idx, label in enumerate(CLASSES)}
    matrix = [[0 for _ in CLASSES] for _ in CLASSES]

    for actual, predicted in rows:
        actual_label = actual if actual in index else "unknown"
        predicted_label = predicted if predicted in index else "unknown"
        matrix[index[actual_label]][index[predicted_label]] += 1

    return matrix


def save_matrix_csv(matrix: list[list[int]], output_csv: str) -> None:
    with open(output_csv, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(["actual_vs_predicted"] + CLASSES)
        for idx, actual in enumerate(CLASSES):
            writer.writerow([actual] + matrix[idx])


def save_predictions_csv(rows: list[tuple[str, str, str]], output_csv: str) -> None:
    with open(output_csv, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(["image_name", "actual_class", "predicted_class"])
        writer.writerows(rows)


def render_confusion_matrix_image(matrix: list[list[int]], output_path: str) -> None:
    cell_size = 130
    left_margin = 280
    top_margin = 140
    width = left_margin + cell_size * len(CLASSES) + 40
    height = top_margin + cell_size * len(CLASSES) + 40
    image = 255 * (cv2.UMat(height, width, cv2.CV_8UC3).get() // 1)

    max_value = max(max(row) for row in matrix) if matrix else 0
    max_value = max(max_value, 1)

    cv2.putText(
        image,
        "Confusion Matrix",
        (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (20, 20, 20),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "Predicted",
        (left_margin + 220, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "Actual",
        (50, top_margin + 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    for col_idx, label in enumerate(CLASSES):
        x = left_margin + col_idx * cell_size + 10
        cv2.putText(
            image,
            label,
            (x, top_margin - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )

    for row_idx, actual in enumerate(CLASSES):
        y = top_margin + row_idx * cell_size
        cv2.putText(
            image,
            actual,
            (30, y + 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )

        for col_idx, value in enumerate(matrix[row_idx]):
            x = left_margin + col_idx * cell_size
            intensity = int(255 - (value / max_value) * 180)
            color = (intensity, intensity, 255)
            cv2.rectangle(image, (x, y), (x + cell_size, y + cell_size), color, -1)
            cv2.rectangle(image, (x, y), (x + cell_size, y + cell_size), (70, 70, 70), 2)
            cv2.putText(
                image,
                str(value),
                (x + 45, y + 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )

    cv2.imwrite(output_path, image)


def compute_metrics(matrix: list[list[int]]) -> tuple[int, int, float]:
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[idx][idx] for idx in range(len(CLASSES)))
    accuracy = (correct / total) if total else 0.0
    return total, correct, accuracy


def main():
    parser = argparse.ArgumentParser(
        description="Generate confusion matrix from input_images using filename-based ground truth."
    )
    parser.add_argument(
        "--input-dir",
        default=INPUT_DIR,
        help="Directory containing evaluation images (default: input_images).",
    )
    parser.add_argument(
        "--matrix-csv",
        default="confusion_matrix.csv",
        help="Output CSV file for matrix counts (default: confusion_matrix.csv).",
    )
    parser.add_argument(
        "--predictions-csv",
        default="confusion_predictions.csv",
        help="Output CSV file for per-image predictions (default: confusion_predictions.csv).",
    )
    parser.add_argument(
        "--matrix-image",
        default="confusion_matrix.png",
        help="Output image file for rendered matrix (default: confusion_matrix.png).",
    )
    args = parser.parse_args()

    detector = DisasterDetector(
        model_path=MODEL_PATH,
        conf_threshold=CONF_THRESHOLD,
        iou_threshold=IOU_THRESHOLD,
        image_size=IMAGE_SIZE,
    )

    image_files = [
        name
        for name in sorted(os.listdir(args.input_dir))
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]

    if not image_files:
        raise FileNotFoundError(f"No images found in: {args.input_dir}")

    matrix_rows = []
    prediction_rows = []
    class_totals = defaultdict(int)

    for image_name in image_files:
        image_path = os.path.join(args.input_dir, image_name)
        _, detections = detector.detect(image_path)
        actual_class = infer_ground_truth_from_filename(image_name)
        predicted_class = infer_predicted_class(detections)
        matrix_rows.append((actual_class, predicted_class))
        prediction_rows.append((image_name, actual_class, predicted_class))
        class_totals[actual_class] += 1
        print(
            f"[EVAL] {image_name} | actual={actual_class} | predicted={predicted_class} | detections={len(detections)}"
        )

    matrix = build_confusion_matrix(matrix_rows)
    save_matrix_csv(matrix, args.matrix_csv)
    save_predictions_csv(prediction_rows, args.predictions_csv)
    render_confusion_matrix_image(matrix, args.matrix_image)

    total, correct, accuracy = compute_metrics(matrix)
    print("\n=== Confusion Matrix Summary ===")
    print(f"Images evaluated: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Matrix CSV: {args.matrix_csv}")
    print(f"Predictions CSV: {args.predictions_csv}")
    print(f"Matrix image: {args.matrix_image}")

    print("\nClass distribution from filenames:")
    for class_name in CLASSES:
        if class_totals[class_name]:
            print(f"  {class_name}: {class_totals[class_name]}")


if __name__ == "__main__":
    main()
