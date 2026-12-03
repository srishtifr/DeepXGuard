import json
import cv2
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DFDC_DIR = BASE_DIR / "dataset" / "dfdc_raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "dfdc_processed"

IMAGE_SIZE = 256
FRAMES_PER_VIDEO = 30   
SAMPLE_INTERVAL = 8     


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
            # Downscale frame for ultra-fast face detection
            detect_w = 400
            scale = w / float(detect_w)
            detect_h = int(h / scale)
            small_gray = cv2.cvtColor(cv2.resize(frame, (detect_w, detect_h)), cv2.COLOR_BGR2GRAY)

            faces = FACE_CASCADE.detectMultiScale(
                small_gray, scaleFactor=1.15, minNeighbors=4, minSize=(30, 30)
            )
            if len(faces) > 0:
                sx, sy, sw, sh = faces[0]
                # Scale coordinates back to original resolution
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


def extract_faces_from_video(video_path, max_faces=FRAMES_PER_VIDEO):
    """Extracts cropped face frames from a single video."""
    cap = cv2.VideoCapture(str(video_path))
    face_crops = []
    frame_idx = 0

    while cap.isOpened() and len(face_crops) < max_faces:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % SAMPLE_INTERVAL == 0:
            crop = crop_face(frame)
            if crop.size > 0:
                crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))
                face_crops.append(crop)

    cap.release()
    return face_crops


def locate_dfdc_source():
    """Auto-detects where metadata.json and videos are located."""
    candidates = [
        RAW_DFDC_DIR / "train_sample_videos",
        RAW_DFDC_DIR,
    ]
    for cand in candidates:
        if (cand / "metadata.json").exists():
            return cand
    return None


def process_dfdc(train_split=0.8, val_split=0.1):
    """
    Reads metadata.json, extracts faces from videos,
    and organises them into train/valid/test splits (real & fake).
    """
    source_dir = locate_dfdc_source()

    if source_dir is None:
        print(f"[!] Error: metadata.json not found in '{RAW_DFDC_DIR}' or subfolders.")
        return

    metadata_file = source_dir / "metadata.json"
    print(f"[+] Found DFDC source folder: {source_dir}")

    with open(metadata_file, "r") as f:
        metadata = json.load(f)

    print(f"Loaded metadata with {len(metadata)} video entries.")
    print(f"Settings: FRAMES_PER_VIDEO={FRAMES_PER_VIDEO}, SAMPLE_INTERVAL={SAMPLE_INTERVAL}")

    for split in ["train", "valid", "test"]:
        for label in ["real", "fake"]:
            (PROCESSED_DIR / split / label).mkdir(parents=True, exist_ok=True)

    real_videos = []
    fake_videos = []

    for vid_name, info in metadata.items():
        vid_path = source_dir / vid_name
        if vid_path.exists():
            label = info.get("label", "").lower()
            if label == "real":
                real_videos.append(vid_path)
            elif label == "fake":
                fake_videos.append(vid_path)

    print(f"Found on disk -> Real videos: {len(real_videos)}, Fake videos: {len(fake_videos)}")

    if len(real_videos) == 0 and len(fake_videos) == 0:
        print("[!] No video files matched metadata.json. Check video filenames.")
        return

    for category, video_list in [("real", real_videos), ("fake", fake_videos)]:
        random.seed(42)
        random.shuffle(video_list)

        n_total = len(video_list)
        n_train = int(n_total * train_split)
        n_val = int(n_total * val_split)

        splits = {
            "train": video_list[:n_train],
            "valid": video_list[n_train:n_train + n_val],
            "test": video_list[n_train + n_val:]
        }

        print(f"\nProcessing {category.upper()} videos ({len(video_list)} total)...")
        for split_name, vids in splits.items():
            save_folder = PROCESSED_DIR / split_name / category
            saved_count = 0

            for v_idx, vid_path in enumerate(vids):
                crops = extract_faces_from_video(vid_path)
                for c_idx, crop in enumerate(crops):
                    out_name = f"{vid_path.stem}_crop_{c_idx}.jpg"
                    cv2.imwrite(str(save_folder / out_name), crop)
                    saved_count += 1

                if (v_idx + 1) % 25 == 0 or (v_idx + 1) == len(vids):
                    print(
                        f"  [{split_name.upper()}] Processed {v_idx+1}/{len(vids)} videos"
                        f" -> {saved_count} face crops saved"
                    )

    print("\n" + "=" * 50)
    print("[+] DFDC Video processing complete!")
    print(f"Processed dataset ready at: {PROCESSED_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    process_dfdc()
