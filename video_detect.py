import cv2
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from model_utils import BASE_DIR, device, load_model, get_transform, IMAGE_SIZE
from explain import generate_explanation

transform = get_transform(IMAGE_SIZE)

# ── Face detector: try RetinaFace → Haar Cascade → portrait crop ──────────────
try:
    from retinaface import RetinaFace as _RetinaFace
    _RETINAFACE_AVAILABLE = True
    print("[video_detect] RetinaFace detector loaded.")
except ImportError:
    _RETINAFACE_AVAILABLE = False
    print("[video_detect] RetinaFace not found — falling back to Haar Cascade.")


def _get_face_cascade():
    """Loads Haar cascade if available."""
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if Path(cascade_path).exists():
            return cv2.CascadeClassifier(cascade_path)
    return None


FACE_CASCADE = _get_face_cascade()


def crop_face_region(frame):
    """
    Extracts face region using the best available detector:
      1. RetinaFace  — most accurate, handles angles & lighting
      2. Haar Cascade — fast fallback
      3. Upper-centre portrait crop — last resort
    """
    # 1. RetinaFace
    if _RETINAFACE_AVAILABLE:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = _RetinaFace.detect_faces(rgb)
            if isinstance(faces, dict) and faces:
                face_data = list(faces.values())[0]
                x1, y1, x2, y2 = face_data["facial_area"]
                mx = int((x2 - x1) * 0.15)
                my = int((y2 - y1) * 0.15)
                x1 = max(0, x1 - mx)
                y1 = max(0, y1 - my)
                x2 = min(frame.shape[1], x2 + mx)
                y2 = min(frame.shape[0], y2 + my)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop
        except Exception:
            pass

    # 2. Haar Cascade
    if FACE_CASCADE is not None:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50)
            )
            if len(faces) > 0:
                x, y, w, h = faces[0]
                margin = int(0.15 * w)
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(frame.shape[1], x + w + margin)
                y2 = min(frame.shape[0], y + h + margin)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop
        except Exception:
            pass

    # 3. Portrait crop fallback (upper-centre region for talking-head videos)
    h, w = frame.shape[:2]
    crop_size = int(min(h, w) * 0.75)
    start_y = max(0, int((h - crop_size) * 0.35))
    start_x = max(0, (w - crop_size) // 2)
    return frame[start_y:start_y + crop_size, start_x:start_x + crop_size]


def detect_video(video_path, sample_rate=10):
    """
    Analyses a video frame-by-frame with face detection & cropping.
    Improvements over v1:
      - RetinaFace face detector (much more accurate than Haar)
      - sample_rate reduced from 20 → 10 (2× more frames analysed)
      - Horizontal-flip TTA on every frame inference
      - Confidence-weighted voting instead of fixed 25% ratio threshold
    """
    model, classes = load_model()
    model.eval()

    cap = cv2.VideoCapture(str(video_path))
    frame_count = 0
    fake_frames = 0
    real_frames = 0

    fake_confidences = []   # confidence scores for FAKE frames
    real_confidences = []   # confidence scores for REAL frames

    highest_fake_confidence = 0.0
    most_suspicious_face_path = None

    frames_dir = BASE_DIR / "uploads" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % sample_rate != 0:
            continue

        face_crop = crop_face_region(frame)
        if face_crop.size == 0:
            continue

        face_crop_resized = cv2.resize(face_crop, (IMAGE_SIZE, IMAGE_SIZE))
        face_crop_rgb = cv2.cvtColor(face_crop_resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(face_crop_rgb)
        img_tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            # Original pass
            probs = torch.softmax(model(img_tensor), dim=1)

            # TTA: horizontal flip averaging
            flipped = torch.flip(img_tensor, dims=[3])
            probs_flipped = torch.softmax(model(flipped), dim=1)
            probs = (probs + probs_flipped) / 2.0

            conf, pred = probs.max(dim=1)

        label = classes[pred.item()]
        confidence = conf.item() * 100

        temp_face_path = frames_dir / f"frame_{frame_count}.jpg"
        cv2.imwrite(str(temp_face_path), face_crop_resized)

        if label.upper() == "FAKE":
            fake_frames += 1
            fake_confidences.append(conf.item())
            if confidence > highest_fake_confidence:
                highest_fake_confidence = confidence
                most_suspicious_face_path = temp_face_path
        else:
            real_frames += 1
            real_confidences.append(conf.item())

    cap.release()

    total_analyzed = fake_frames + real_frames
    if total_analyzed == 0:
        return {
            "video_prediction": "NO_FACES_DETECTED",
            "fake_frames": 0,
            "real_frames": 0,
            "total_frames_analyzed": 0,
            "has_explanation": False
        }

    # ── Confidence-weighted voting (replaces crude 25% threshold) ──────────────
    fake_ratio = fake_frames / total_analyzed
    avg_fake_conf = float(np.mean(fake_confidences)) if fake_confidences else 0.0
    avg_real_conf = float(np.mean(real_confidences)) if real_confidences else 0.0

    fake_score = fake_ratio * avg_fake_conf
    real_score = (1.0 - fake_ratio) * avg_real_conf

    # Temporal flickering boost: high variance in fake-frame confidence = deepfake signal
    if len(fake_confidences) >= 3:
        conf_std = float(np.std(fake_confidences))
        if conf_std > 0.15:
            fake_score *= (1.0 + conf_std)

    verdict = "FAKE" if fake_score > real_score else "REAL"

    # ── Grad-CAM for most suspicious fake frame ────────────────────────────────
    has_explanation = False
    explanation_file = BASE_DIR / "uploads" / "explanation.jpg"

    target_explain_path = most_suspicious_face_path
    if target_explain_path is None and total_analyzed > 0:
        saved_frames = list(frames_dir.glob("*.jpg"))
        if saved_frames:
            target_explain_path = saved_frames[0]

    if target_explain_path and target_explain_path.exists():
        generate_explanation(str(target_explain_path), output_path=explanation_file)
        has_explanation = True

    return {
        "video_prediction": verdict,
        "fake_frames": fake_frames,
        "real_frames": real_frames,
        "fake_percentage": f"{fake_ratio * 100:.1f}%",
        "total_frames_analyzed": total_analyzed,
        "has_explanation": has_explanation
    }


if __name__ == "__main__":
    test_vid = BASE_DIR / "test_video.mp4"
    if test_vid.exists():
        result = detect_video(str(test_vid))
        print("Video Analysis Result:", result)
    else:
        print("test_video.mp4 not found for demo run.")
