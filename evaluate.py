import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from model_utils import BASE_DIR, device, load_model, get_transform, IMAGE_SIZE

transform = get_transform(IMAGE_SIZE)

print(f"Loading trained model on {device}...")
model, classes = load_model()
model.eval()

# ── Test set paths ─────────────────────────────────────────────────────────────
img_test_dir   = BASE_DIR / "dataset" / "8020" / "test"
celeb_test_dir = BASE_DIR / "dataset" / "celebdf_processed" / "test"


def evaluate_dataset(dataset_dir, name, use_tta=True):
    print(f"\nEvaluating: {name} (TTA={use_tta})...")
    ds = datasets.ImageFolder(dataset_dir, transform=transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1)

            if use_tta:
                flipped = torch.flip(images, dims=[3])
                probs = (probs + torch.softmax(model(flipped), dim=1)) / 2.0

            preds = probs.argmax(dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_prob.extend(probs[:, 1].cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    acc = accuracy_score(y_true, y_pred) * 100
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0

    print(f"  >>> {name} ACCURACY: {acc:.2f}% | AUC: {auc:.4f}")
    return y_true, y_pred, y_prob, acc, auc


print("\n" + "=" * 60)
print("  DeepXGuard — Full Evaluation Report")
print("=" * 60)

all_true_img, all_pred_img = [], []
all_true_vid, all_pred_vid = [], []

# ── 1. Image Deepfake Detection (Zenodo 8020) ─────────────────────────────────
if img_test_dir.exists():
    yt, yp, pr, acc_img, auc_img = evaluate_dataset(
        img_test_dir, "IMAGE DeepFake Detection (Zenodo 8020)"
    )
    print(classification_report(yt, yp, target_names=classes, digits=4))
    all_true_img.append(yt)
    all_pred_img.append(yp)
else:
    acc_img = None
    print("[!] Image test set not found.")

# ── 2. Video Frame Detection (Celeb-DF v2) ──────────────────────────────────
video_datasets = [
    (celeb_test_dir, "VIDEO Frame Detection (Celeb-DF v2)"),
]

for test_dir, label in video_datasets:
    if test_dir.exists():
        yt, yp, pr, acc, auc = evaluate_dataset(test_dir, label)
        print(classification_report(yt, yp, target_names=classes, digits=4))
        all_true_vid.append(yt)
        all_pred_vid.append(yp)

# ── 3. Summary Report ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS SUMMARY")
print("=" * 60)

if acc_img is not None:
    print(f"  [IMAGE]  DeepFake Detection Accuracy : {acc_img:.2f}%")

if all_true_vid:
    combined_vid_true = np.concatenate(all_true_vid)
    combined_vid_pred = np.concatenate(all_pred_vid)
    acc_vid = accuracy_score(combined_vid_true, combined_vid_pred) * 100
    print(f"  [VIDEO]  DeepFake Detection Accuracy : {acc_vid:.2f}%")
else:
    acc_vid = None
    print("  [VIDEO]  No video test sets found.")

if acc_img is not None and acc_vid is not None:
    n_img = sum(len(y) for y in all_true_img)
    n_vid = len(combined_vid_true)
    overall = (acc_img * n_img + acc_vid * n_vid) / (n_img + n_vid)
    print(f"  [OVERALL] System Accuracy            : {overall:.2f}%")
    print(f"            (Images: {n_img} samples | Videos: {n_vid} samples)")

print("=" * 60)
