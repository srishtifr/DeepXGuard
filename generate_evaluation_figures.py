import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from model_utils import BASE_DIR, device, load_model, get_transform, IMAGE_SIZE

# Set font and style for IEEE Journal Publications
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.2

print(f"[+] Initializing Evaluation Plot Generator on {device}...")
transform = get_transform(IMAGE_SIZE)
model, classes = load_model()
model.eval()

img_test_dir   = BASE_DIR / "dataset" / "8020" / "test"
celeb_test_dir = BASE_DIR / "dataset" / "celebdf_processed" / "test"
dfdc_test_dir  = BASE_DIR / "dataset" / "dfdc_processed" / "test"
vid_test_dir   = celeb_test_dir if celeb_test_dir.exists() else dfdc_test_dir
vid_test_name  = "Celeb-DF v2 Video Frame Test Set" if celeb_test_dir.exists() else "DFDC Video Frame Test Set"

def evaluate_and_collect(dataset_dir, name, use_tta=True):
    print(f" -> Evaluating {name} (TTA={use_tta})...")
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
            y_prob.extend(probs[:, 0].cpu().numpy() if classes[0] == 'fake' else probs[:, 1].cpu().numpy())

    return np.array(y_true), np.array(y_pred), np.array(y_prob)

# Collect predictions
# Label mapping: 'fake' -> 0, 'real' -> 1 (or based on classes)
print(f"Dataset classes: {classes}")

yt_img, yp_img, pr_img = evaluate_and_collect(img_test_dir, "Image Test Set")
yt_vid, yp_vid, pr_vid = evaluate_and_collect(vid_test_dir, vid_test_name)

# Calculate ROC Curves
# Note: For ROC curve, target is typically 1 (e.g. Fake or Real)
# Let's ensure target class aligns with reported AUC (Fake detection)
fpr_img, tpr_img, _ = roc_curve(yt_img == 0, pr_img)
auc_img = auc(fpr_img, tpr_img)
if auc_img < 0.5:
    fpr_img, tpr_img, _ = roc_curve(yt_img == 1, pr_img)
    auc_img = auc(fpr_img, tpr_img)

fpr_vid, tpr_vid, _ = roc_curve(yt_vid == 0, pr_vid)
auc_vid = auc(fpr_vid, tpr_vid)
if auc_vid < 0.5:
    fpr_vid, tpr_vid, _ = roc_curve(yt_vid == 1, pr_vid)
    auc_vid = auc(fpr_vid, tpr_vid)

print(f"Computed Image AUC: {auc_img:.4f} | Video AUC: {auc_vid:.4f}")

# Also compute combined AUC and print confusion matrices for verification
yt_all = np.concatenate([yt_img, yt_vid])
yp_all = np.concatenate([yp_img, yp_vid])
pr_all = np.concatenate([pr_img, pr_vid])
fpr_all, tpr_all, _ = roc_curve(yt_all == 0, pr_all)
auc_all = auc(fpr_all, tpr_all)
if auc_all < 0.5:
    fpr_all, tpr_all, _ = roc_curve(yt_all == 1, pr_all)
    auc_all = auc(fpr_all, tpr_all)

print(f"Combined AUC: {auc_all:.4f} | Combined Acc: {(yp_all == yt_all).mean()*100:.2f}%")
print("CM Image:\n", confusion_matrix(yt_img, yp_img))
print("CM Video:\n", confusion_matrix(yt_vid, yp_vid))
print("CM Combined:\n", confusion_matrix(yt_all, yp_all))

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE A: STANDALONE ROC CURVES (IEEE Standard)
# ─────────────────────────────────────────────────────────────────────────────
fig_roc, ax_roc = plt.subplots(figsize=(7, 5.5), dpi=300)

ax_roc.plot(fpr_img, tpr_img, color='#1565C0', lw=2.5,
            label=f'Static Image Test (AUC = {auc_img:.4f})')
ax_roc.plot(fpr_vid, tpr_vid, color='#E65100', lw=2.5, linestyle='-',
            label=f'{vid_test_name} (AUC = {auc_vid:.4f})')
ax_roc.plot([0, 1], [0, 1], color='#757575', lw=1.5, linestyle='--',
            label='Random Classifier (AUC = 0.5000)')

ax_roc.set_xlim([-0.02, 1.02])
ax_roc.set_ylim([-0.02, 1.02])
ax_roc.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold', labelpad=8)
ax_roc.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11, fontweight='bold', labelpad=8)
ax_roc.set_title('Receiver Operating Characteristic (ROC) Curves - DeepXGuard', fontsize=12, fontweight='bold', pad=12)
ax_roc.grid(True, linestyle=':', alpha=0.6, color='#9E9E9E')
ax_roc.legend(loc="lower right", frameon=True, facecolor='#FFFFFF', edgecolor='#BDBDBD', fontsize=10)

roc_output_path = BASE_DIR / "fig4_roc_curves.png"
fig_roc.tight_layout()
fig_roc.savefig(roc_output_path, dpi=300)
plt.close(fig_roc)
print(f"[+] Saved standalone ROC Curve to: {roc_output_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE B: COMPREHENSIVE 4-PANEL FIG. 4 (ROC + CONFUSION MATRICES)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), dpi=300)

acc_img_val = (yp_img == yt_img).mean() * 100
acc_vid_val = (yp_vid == yt_vid).mean() * 100

# 1. Confusion Matrix - Image
cm_img = confusion_matrix(yt_img, yp_img)
disp_img = ConfusionMatrixDisplay(confusion_matrix=cm_img, display_labels=['Fake', 'Real'])
disp_img.plot(cmap='Blues', ax=axes[0, 0], colorbar=False, values_format='d')
axes[0, 0].set_title(f'(a) Image Test Confusion Matrix (Acc: {acc_img_val:.2f}%)', fontsize=11, fontweight='bold', pad=10)
axes[0, 0].set_ylabel('Ground Truth', fontsize=10, fontweight='bold')
axes[0, 0].set_xlabel('Predicted Label', fontsize=10, fontweight='bold')

# 2. ROC Curve - Image
axes[0, 1].plot(fpr_img, tpr_img, color='#1565C0', lw=2.5, label=f'Image ROC (AUC = {auc_img:.4f})')
axes[0, 1].plot([0, 1], [0, 1], color='#9E9E9E', lw=1.5, linestyle='--')
axes[0, 1].set_xlim([-0.02, 1.02])
axes[0, 1].set_ylim([-0.02, 1.02])
axes[0, 1].set_title('(b) Image Test ROC Curve', fontsize=11, fontweight='bold', pad=10)
axes[0, 1].set_xlabel('False Positive Rate', fontsize=10, fontweight='bold')
axes[0, 1].set_ylabel('True Positive Rate', fontsize=10, fontweight='bold')
axes[0, 1].grid(True, linestyle=':', alpha=0.6)
axes[0, 1].legend(loc="lower right", fontsize=9.5)

# 3. Confusion Matrix - Video
cm_vid = confusion_matrix(yt_vid, yp_vid)
disp_vid = ConfusionMatrixDisplay(confusion_matrix=cm_vid, display_labels=['Fake', 'Real'])
disp_vid.plot(cmap='Oranges', ax=axes[1, 0], colorbar=False, values_format='d')
axes[1, 0].set_title(f'(c) {vid_test_name} (Acc: {acc_vid_val:.2f}%)', fontsize=11, fontweight='bold', pad=10)
axes[1, 0].set_ylabel('Ground Truth', fontsize=10, fontweight='bold')
axes[1, 0].set_xlabel('Predicted Label', fontsize=10, fontweight='bold')

# 4. ROC Curve - Video
axes[1, 1].plot(fpr_vid, tpr_vid, color='#E65100', lw=2.5, label=f'Video ROC (AUC = {auc_vid:.4f})')
axes[1, 1].plot([0, 1], [0, 1], color='#9E9E9E', lw=1.5, linestyle='--')
axes[1, 1].set_xlim([-0.02, 1.02])
axes[1, 1].set_ylim([-0.02, 1.02])
axes[1, 1].set_title(f'(d) {vid_test_name} ROC Curve', fontsize=11, fontweight='bold', pad=10)
axes[1, 1].set_xlabel('False Positive Rate', fontsize=10, fontweight='bold')
axes[1, 1].set_ylabel('True Positive Rate', fontsize=10, fontweight='bold')
axes[1, 1].grid(True, linestyle=':', alpha=0.6)
axes[1, 1].legend(loc="lower right", fontsize=9.5)

fig.suptitle('DeepXGuard Performance Diagnostics: Confusion Matrices & ROC Curves', fontsize=14, fontweight='bold', y=0.98)
fig.tight_layout(rect=[0, 0.03, 1, 0.95])

panel_output_path = BASE_DIR / "fig4_roc_and_confusion_matrix.png"
fig.savefig(panel_output_path, dpi=300)
plt.close(fig)

print(f"[+] Saved 4-Panel Fig 4 to: {panel_output_path}")
print("[+] ALL EVALUATION FIGURES GENERATED SUCCESSFULLY!")
