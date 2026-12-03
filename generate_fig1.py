import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Create figure with high resolution for IEEE journal
fig, ax = plt.subplots(figsize=(15, 9.2), dpi=300)
ax.set_xlim(0, 15)
ax.set_ylim(0, 9.2)
ax.axis('off')

# Font settings
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

# Color Palette (Professional Engineering / IEEE Journal theme)
c_bg = "#F8F9FA"
c_border = "#2B3A42"
c_input = "#E3F2FD"       # Light Blue
c_prep = "#E8F5E9"        # Light Green
c_model = "#FFF3E0"       # Light Orange / Amber
c_tta = "#EDE7F6"         # Light Purple
c_agg = "#FCE4EC"         # Light Pink
c_out = "#E0F2F1"         # Light Teal
c_xai = "#FFF8E1"         # Amber / Yellow
arrow_color = "#37474F"

def draw_box(ax, x, y, w, h, title, subtitle="", color="#FFFFFF", edge_color="#263238", radius=0.15, text_color="#1A237E"):
    # Rounded box
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={radius},rounding_size=0.2",
        ec=edge_color, fc=color, lw=1.8, zorder=2
    )
    ax.add_patch(box)
    
    # Title
    if subtitle:
        ax.text(x + w/2, y + h*0.62, title, ha='center', va='center', fontsize=10.5, fontweight='bold', color=text_color, zorder=3)
        ax.text(x + w/2, y + h*0.32, subtitle, ha='center', va='center', fontsize=8.2, color="#424242", zorder=3, multialignment='center')
    else:
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=10.5, fontweight='bold', color=text_color, zorder=3)

def draw_arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", lw=2, color=arrow_color, mutation_scale=15),
        zorder=4
    )
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.18, label, ha='center', va='bottom', fontsize=8, fontweight='bold', color="#37474F", zorder=5)

# Overall Stage Background Bands (Subtle structural grouping)
stage_boxes = [
    (0.5, 0.4, 2.7, 7.3, "1. DATA INGESTION", "#ECEFF1"),
    (3.5, 0.4, 2.7, 7.3, "2. FACE PREPROCESSING", "#E8EAF6"),
    (6.5, 0.4, 2.8, 7.3, "3. DEEP LEARNING (EfficientNet)", "#FFF8E1"),
    (9.6, 0.4, 2.5, 7.3, "4. TTA & TEMPORAL LOGIC", "#F3E5F5"),
    (12.4, 0.4, 2.2, 7.3, "5. EXPLAINABLE OUTPUTS", "#E0F2F1")
]

for sx, sy, sw, sh, stitle, scolor in stage_boxes:
    sbox = patches.FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.1,rounding_size=0.15", ec="#CFD8DC", fc=scolor, lw=1, ls="--", alpha=0.5, zorder=1)
    ax.add_patch(sbox)
    ax.text(sx + sw/2, sy + sh - 0.35, stitle, ha='center', va='center', fontsize=8.5, fontweight='bold', color="#546E7A", zorder=2)

# --- TOP STREAM: STILL FACIAL IMAGE PIPELINE ---
draw_box(ax, 0.7, 4.9, 2.3, 1.6, "Still Facial Image", "Zenodo Dataset / Upload\n(JPEG / PNG Format)", color=c_input, text_color="#0D47A1")
draw_box(ax, 3.7, 4.9, 2.3, 1.6, "Image Standardization", "RGB Conversion\nResize 256×256\nImageNet Normalization", color=c_prep, text_color="#1B5E20")

draw_arrow(ax, 3.0, 5.7, 3.7, 5.7)

# --- BOTTOM STREAM: VIDEO SEQUENCE PIPELINE ---
draw_box(ax, 0.7, 1.2, 2.3, 1.8, "Video Sequence", "Celeb-DF v2 / Upload\nContinuous Stream (.mp4)\nTemporal Frames", color=c_input, text_color="#0D47A1")
draw_box(ax, 3.7, 1.2, 2.3, 1.8, "Face Detection & Cropping", "RetinaFace / Haar Cascade\n+15% Bounding Margin\nPortrait Region Fallback", color=c_prep, text_color="#1B5E20")

draw_arrow(ax, 3.0, 2.1, 3.7, 2.1)

# Confluence Arrow into Model
draw_box(ax, 6.8, 2.6, 2.2, 3.2, "EfficientNet-B0\nBackbone", "Pretrained on ImageNet\nCompound Scaling (d=1,w=1)\nMBConv Feature Blocks\nFine-Tuned Top Layers\nDropout (p=0.3) + Linear", color=c_model, text_color="#E65100")

# Arrow from image to model
draw_arrow(ax, 6.0, 5.7, 6.8, 4.7)
ax.text(6.4, 5.65, "Single\nSample", ha='center', va='bottom', fontsize=7.8, fontweight='bold', color="#37474F", zorder=5)
# Arrow from video crops to model
draw_arrow(ax, 6.0, 2.1, 6.8, 3.6)
ax.text(6.4, 2.15, "Sampled\nFrames", ha='center', va='top', fontsize=7.8, fontweight='bold', color="#37474F", zorder=5)

# TTA Module
draw_box(ax, 9.8, 4.9, 2.1, 1.6, "Test-Time Augmentation\n(TTA)", "Dual-Pass Inference:\nOriginal + Horizontal Flip\nAverage Softmax Probs", color=c_tta, text_color="#4A148C")
draw_arrow(ax, 9.0, 4.5, 9.8, 5.7)

# Temporal Aggregation Module
draw_box(ax, 9.8, 1.2, 2.1, 1.8, "Temporal Aggregation", "Confidence-Weighted Voting\nRatio of Fake Frames\nTemporal Inconsistency\nVariance Analysis", color=c_agg, text_color="#880E4F")
draw_arrow(ax, 9.0, 3.7, 9.8, 2.1)

# Connect TTA & Aggregation to Classification Output
draw_box(ax, 12.6, 4.7, 1.8, 1.8, "Classification Verdict", "VERDICT: REAL / FAKE\nConfidence Score (%)\n(Images: 96.00% Acc\nVideos: 97.44% Acc)", color=c_out, text_color="#004D40")
draw_arrow(ax, 11.9, 5.7, 12.6, 5.6)
draw_arrow(ax, 11.9, 2.1, 12.6, 4.7)

# Connect Model directly to Explainability (Grad-CAM)
draw_box(ax, 12.6, 1.2, 1.8, 2.0, "Explainable AI\n(Grad-CAM)", "Target Class Gradients\nLast MBConv Activations\n2D Saliency Heatmap\nLocalization of Seams\n& Facial Inconsistencies", color=c_xai, text_color="#B71C1C")

# Grad-CAM Arrow directly from model backbone
ax.annotate(
    "", xy=(12.6, 2.2), xytext=(9.0, 3.1),
    arrowprops=dict(arrowstyle="-|>", lw=2, color="#C62828", ls="--", mutation_scale=15),
    zorder=4
)
ax.text(10.8, 3.45, "Feature Gradients", ha='center', va='bottom', fontsize=7.8, fontweight='bold', color="#C62828", zorder=5)

# Flask Web UI Banner cleanly above stage boxes
draw_box(ax, 2.5, 8.1, 10.0, 0.75, "Flask Forensic Decision Support Dashboard (Web Interface)", "Client Browser Media Upload | Real-Time Inference | Diagnostic Report & Saliency Display", color="#FFFFFF", edge_color="#1565C0", text_color="#0D47A1")

# Save diagram
output_dir = Path(r"C:\DeepXGuard")
output_path = output_dir / "fig1_system_architecture.png"
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"[+] Successfully generated Fig 1 Architecture Diagram at: {output_path}")
