import argparse
import os

import cv2


def extract_frames(
    video_path: str,
    output_dir: str,
    every_n_frames: int = 30,
    max_frames: int = 0,
):
    if every_n_frames <= 0:
        raise ValueError("every_n_frames must be >= 1")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    saved = 0
    frame_idx = 0
    base = os.path.splitext(os.path.basename(video_path))[0]

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % every_n_frames == 0:
            out_name = f"{base}_frame_{frame_idx:06d}.jpg"
            out_path = os.path.join(output_dir, out_name)
            cv2.imwrite(out_path, frame)
            saved += 1

            if max_frames > 0 and saved >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from a video into input images."
    )
    parser.add_argument("video_path", help="Path to local video file (.mp4, .avi, etc.)")
    parser.add_argument(
        "--output-dir",
        default="input_images",
        help="Directory to save extracted frames (default: input_images)",
    )
    parser.add_argument(
        "--every-n-frames",
        type=int,
        default=30,
        help="Save one frame every N frames (default: 30)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum number of frames to save, 0 means no limit (default: 0)",
    )
    args = parser.parse_args()

    saved = extract_frames(
        video_path=args.video_path,
        output_dir=args.output_dir,
        every_n_frames=args.every_n_frames,
        max_frames=args.max_frames,
    )
    print(f"Saved {saved} frames to '{args.output_dir}'.")


if __name__ == "__main__":
    main()

