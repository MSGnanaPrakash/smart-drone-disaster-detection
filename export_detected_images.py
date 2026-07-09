import argparse
import csv
import os
import shutil


def export_detected_images(
    csv_path: str = "detections_log.csv",
    source_dir: str = "output_images",
    target_dir: str = "detected_only",
):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV log not found: {csv_path}")
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    os.makedirs(target_dir, exist_ok=True)

    detected_names = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("image_name") or "").strip()
            if name:
                detected_names.add(name)

    copied = 0
    missing = 0
    for image_name in sorted(detected_names):
        src = os.path.join(source_dir, image_name)
        dst = os.path.join(target_dir, image_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            missing += 1

    return copied, missing, len(detected_names)


def main():
    parser = argparse.ArgumentParser(
        description="Copy detected images from output_images to detected_only."
    )
    parser.add_argument(
        "--csv",
        default="detections_log.csv",
        help="Path to detections CSV (default: detections_log.csv)",
    )
    parser.add_argument(
        "--source",
        default="output_images",
        help="Source folder with annotated images (default: output_images)",
    )
    parser.add_argument(
        "--target",
        default="detected_only",
        help="Target folder for detected images (default: detected_only)",
    )
    args = parser.parse_args()

    copied, missing, total = export_detected_images(
        csv_path=args.csv,
        source_dir=args.source,
        target_dir=args.target,
    )
    print(f"Detected images listed in CSV: {total}")
    print(f"Copied to '{args.target}': {copied}")
    print(f"Missing in source folder: {missing}")


if __name__ == "__main__":
    main()

