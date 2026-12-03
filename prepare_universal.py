"""
prepare_universal.py
--------------------
Universal video dataset processor for DeepXGuard.
Works with ANY dataset that has a simple real/ and fake/ folder structure.

Supported datasets:
  - Celeb-DF v2  (https://github.com/yuezunli/celeb-deepfakeforensics)
  - FaceForensics++ / FF++ (https://github.com/ondyari/FaceForensics)
  - Any custom real/fake video folder

Usage:
  python prepare_universal.py

Expected folder layout before running:
  dataset/
    celebdf/
      real/   <- .mp4 files
      fake/   <- .mp4 files
    ffpp/           (optional — only if you have FF++)
      real/
      fake/
"""

import cv2
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

IMAGE_SIZE = 256
FRAMES_PER_VIDEO = 15   # 15 frames per video provides an optimal quality/speed ratio
SAMPLE_INTERVAL = 8     # Step every 8th frame


def _get_face_cascade():
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if Path(cascade_path).exists():
            return cv2.CascadeClassifier(cascade_path)
    return None


FACE_CASCADE = _get_face_cascade()


def crop_face(frame):
    """
    Ultra-fast face detection using downscaled grayscale Haar Cascade.
    Processes in ~5ms per frame on CPU (100x faster than RetinaFace on CPU).
    """
    h, w = frame.shape[:2]
    if FACE_CASCADE is not None:
        try:
            detect_w = 400
            scale = w / float(detect_w)
            detect_h = int(h / scale)
            small_gray = cv2.cvtColor(cv2.resize(frame, (detect_w, detect_h)), cv2.COLOR_BGR2GRAY)

            faces = FACE_CASCADE.detectMultiScale(
                small_gray, scaleFactor=1.15, minNeighbors=4, minSize=(30, 30)
            )
            if len(faces) > 0:
                sx, sy, sw, sh = faces[0]
                x, y, w_box, h_box = int(sx * scale), int(sy * scale), int(sw * scale), int(sh * scale)
                margin = int(0.18 * w_box)
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(w, x + w_box + margin)
                y2 = min(h, y + h_box + margin)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop
        except Exception:
            pass

    # Fast portrait crop fallback
    crop_size = int(min(h, w) * 0.75)
    start_y = max(0, int((h - crop_size) * 0.35))
    start_x = max(0, (w - crop_size) // 2)
    return frame[start_y:start_y + crop_size, start_x:start_x + crop_size]


def process_dataset(source_dir, output_dir, dataset_name="dataset",
                    train_split=0.8, val_split=0.1, max_videos_per_class=None):
    """
    Processes a dataset with either:
      1. Standard structure:
         source_dir/real/*.mp4
         source_dir/fake/*.mp4
      OR
      2. Native Celeb-DF v2 structure:
         source_dir/Celeb-real/*.mp4, source_dir/YouTube-real/*.mp4  -> Real
         source_dir/Celeb-synthesis/*.mp4                           -> Fake

    Outputs face-cropped frames to:
      output_dir/
        train/ real/ fake/
        valid/ real/ fake/
        test/  real/ fake/
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    if not source_dir.exists():
        print(f"[!] Source directory not found: {source_dir}")
        print(f"    Please place {dataset_name} at '{source_dir}' first.")
        return False

    # Create output structure
    for split in ["train", "valid", "test"]:
        for label in ["real", "fake"]:
            (output_dir / split / label).mkdir(parents=True, exist_ok=True)

    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    # Detect folders for Real and Fake
    # Support both custom (real/fake) and native Celeb-DF names
    real_candidates = ["real", "Celeb-real", "YouTube-real"]
    fake_candidates = ["fake", "Celeb-synthesis"]

    real_videos = []
    fake_videos = []

    for rc in real_candidates:
        cand_path = source_dir / rc
        if cand_path.exists():
            vids = [f for f in cand_path.rglob("*") if f.suffix.lower() in video_extensions]
            print(f"  [+] Found {len(vids)} real videos in '{cand_path.name}'")
            real_videos.extend(vids)

    for fc in fake_candidates:
        cand_path = source_dir / fc
        if cand_path.exists():
            vids = [f for f in cand_path.rglob("*") if f.suffix.lower() in video_extensions]
            print(f"  [+] Found {len(vids)} fake videos in '{cand_path.name}'")
            fake_videos.extend(vids)

    # Fallback: check if source_dir itself contains real/fake subfolders directly
    if not real_videos and (source_dir / "real").exists():
        real_videos = [f for f in (source_dir / "real").rglob("*") if f.suffix.lower() in video_extensions]
    if not fake_videos and (source_dir / "fake").exists():
        fake_videos = [f for f in (source_dir / "fake").rglob("*") if f.suffix.lower() in video_extensions]

    if not real_videos and not fake_videos:
        print(f"[!] No videos found in {source_dir}.")
        print("    Ensure folders are named 'real'/'fake' or 'Celeb-real'/'Celeb-synthesis'.")
        return False

    category_mapping = [
        ("real", real_videos),
        ("fake", fake_videos)
    ]

    for category, videos in category_mapping:
        if not videos:
            print(f"[!] No videos found for {category.upper()}")
            continue

        random.seed(42)
        random.shuffle(videos)

        if max_videos_per_class and len(videos) > max_videos_per_class:
            videos = videos[:max_videos_per_class]
            print(f"  [i] Capped to {max_videos_per_class} videos for {category.upper()}")

        n = len(videos)
        n_train = int(n * train_split)
        n_val = int(n * val_split)

        splits = {
            "train": videos[:n_train],
            "valid": videos[n_train:n_train + n_val],
            "test":  videos[n_train + n_val:]
        }

        print(f"\n[{dataset_name}] Processing {category.upper()} "
              f"({n} videos) | "
              f"train={n_train} valid={n_val} test={n - n_train - n_val}")

        for split_name, vids in splits.items():
            save_folder = output_dir / split_name / category
            total_saved = 0

            for v_idx, vid_path in enumerate(vids):
                cap = cv2.VideoCapture(str(vid_path))
                frame_idx = 0
                saved = 0

                while cap.isOpened() and saved < FRAMES_PER_VIDEO:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_idx += 1
                    if frame_idx % SAMPLE_INTERVAL == 0:
                        crop = crop_face(frame)
                        if crop.size > 0:
                            crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))
                            out_name = f"{vid_path.stem}_f{saved}.jpg"
                            cv2.imwrite(str(save_folder / out_name), crop)
                            saved += 1

                cap.release()
                total_saved += saved

                if (v_idx + 1) % 50 == 0 or (v_idx + 1) == len(vids):
                    print(f"  [{split_name}] {v_idx+1}/{len(vids)} videos "
                          f"| {total_saved} frames saved so far")

    print(f"\n[+] {dataset_name} processing complete!")
    print(f"    Output: {output_dir}")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("DeepXGuard — Universal Video Dataset Processor")
    print("=" * 60)

    # ── Process Celeb-DF v2 (Primary Video Benchmark) ─────────────
    # Expected location: dataset/celebdf
    celeb_source = BASE_DIR / "dataset" / "celebdf"
    celebdf_ok = process_dataset(
        source_dir=celeb_source,
        output_dir=BASE_DIR / "dataset" / "celebdf_processed",
        dataset_name="Celeb-DF v2"
    )

    print("\n" + "=" * 60)
    if celebdf_ok:
        print("[+] Celeb-DF v2 successfully processed into dataset/celebdf_processed!")
        print("    Next step: Run 'python train.py' to train on Celeb-DF v2.")
    else:
        print("[!] Celeb-DF v2 source folder not found at: " + str(celeb_source))
        print("    Please create 'dataset/celebdf' and place your Celeb-DF v2 videos there.")
    print("=" * 60)
