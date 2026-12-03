from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path
import os

BASE_DIR = Path(r"C:\Users\Srishti\OneDrive\Desktop\DeepXGuard")

doc = Document()

# Set standard page margins (0.75 inches for journal papers)
for section in doc.sections:
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

# ── Style setup ───────────────────────────────────────────────────────────────
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(10)
pf = style.paragraph_format
pf.space_after = Pt(4)
pf.line_spacing = 1.05

def add_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(18)
    run.font.name = 'Times New Roman'
    p.paragraph_format.space_after = Pt(8)
    return p

def add_authors(authors, affiliation, emails):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run1 = p.add_run(authors + "\n")
    run1.font.size = Pt(11)
    run1.font.name = 'Times New Roman'
    run2 = p.add_run(affiliation + "\n")
    run2.font.size = Pt(10)
    run2.font.name = 'Times New Roman'
    run3 = p.add_run(emails)
    run3.font.size = Pt(9)
    run3.font.name = 'Times New Roman'
    p.paragraph_format.space_after = Pt(12)
    return p

def add_abstract(abstract_text, keywords_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run_ab = p.add_run("Abstract—")
    run_ab.bold = True
    run_ab.font.size = Pt(9.5)
    run_ab.font.name = 'Times New Roman'
    run_text = p.add_run(abstract_text)
    run_text.font.size = Pt(9.5)
    run_text.font.name = 'Times New Roman'
    p.paragraph_format.space_after = Pt(4)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run_idx = p2.add_run("Index Terms—")
    run_idx.bold = True
    run_idx.font.size = Pt(9.5)
    run_idx.font.name = 'Times New Roman'
    run_kw = p2.add_run(keywords_text)
    run_kw.font.size = Pt(9.5)
    run_kw.font.name = 'Times New Roman'
    p2.paragraph_format.space_after = Pt(12)

def add_heading_1(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(11)
    run.font.name = 'Times New Roman'
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    return p

def add_heading_2(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.italic = True
    run.bold = True
    run.font.size = Pt(10)
    run.font.name = 'Times New Roman'
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    return p

def add_para(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.name = 'Times New Roman'
    return p

def add_bullet(text):
    p = doc.add_paragraph(style='List Bullet')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.name = 'Times New Roman'
    p.paragraph_format.space_after = Pt(2)
    return p

def add_image_or_placeholder(figure_no, caption, image_path=None, width_inch=6.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)

    if image_path and Path(image_path).exists():
        run_img = p.add_run()
        run_img.add_picture(str(image_path), width=Inches(width_inch))
    else:
        run_box = p.add_run("[ ------------------ INSERT " + figure_no.upper() + " HERE ------------------ ]\n\n\n\n")
        run_box.font.color.rgb = RGBColor(120, 120, 120)
        run_box.font.size = Pt(10)
        run_box.font.name = 'Times New Roman'

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_fig = p_cap.add_run(figure_no + ": ")
    run_fig.bold = True
    run_fig.font.size = Pt(9)
    run_fig.font.name = 'Times New Roman'
    run_cap = p_cap.add_run(caption)
    run_cap.font.size = Pt(9)
    run_cap.font.name = 'Times New Roman'
    p_cap.paragraph_format.space_after = Pt(10)

def add_table(table_no_title, headers, rows):
    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_t = p_t.add_run(table_no_title)
    run_t.bold = True
    run_t.font.size = Pt(9.5)
    run_t.font.name = 'Times New Roman'
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(3)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ''
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.name = 'Times New Roman'
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = ''
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(8.5)
            run.font.name = 'Times New Roman'
            if c_idx == 0 and not val.replace('.', '').isdigit():
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
            else:
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(6)


# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENT CONTENT
# ══════════════════════════════════════════════════════════════════════════════

# Title & Metadata
add_title("DeepXGuard: Explainable Deep Learning for Image and Video Deepfake Detection and Localization")
add_authors(
    "Author Name(s) Placeholder [e.g., Srishti, Co-Author Name]",
    "Department of Computer Science and Engineering, University / Institution Name, City, Country",
    "author.email@institution.edu.in"
)

# Abstract & Index Terms
abstract_text = (
    "The rapid proliferation of hyper-realistic digital face manipulations, commonly referred to as deepfakes, "
    "presents unprecedented threats to digital identity, media authenticity, public discourse, and cybersecurity. "
    "While deep learning convolutional architectures have made significant strides in automated forgery detection, "
    "conventional models operate as opaque 'black-boxes', providing categorical classifications without spatial "
    "or evidentiary reasoning. To address this critical limitation, this paper introduces DeepXGuard, an end-to-end "
    "explainable artificial intelligence (XAI) framework specifically engineered for dual-modality deepfake detection "
    "and localization across still facial images and continuous video streams. DeepXGuard leverages a fine-tuned "
    "EfficientNet-B0 convolutional neural network backbone optimized via compound scaling, transfer learning, and "
    "differential learning rate scheduling. The framework incorporates an automated video pipeline with facial region "
    "extraction, Test-Time Augmentation (TTA), confidence-weighted temporal voting, and inter-frame consistency checks. "
    "Crucially, the system integrates Gradient-weighted Class Activation Mapping (Grad-CAM) to generate spatial saliency "
    "heatmaps that highlight manipulated facial boundaries, blending seam artifacts, and localized synthesis distortions. "
    "Empirical evaluations conducted on the balanced Zenodo Real vs. Fake Faces benchmark (1,000 test images) and the "
    "DeepFake Detection Challenge (DFDC) video frame benchmark (1,260 test frames) demonstrate the system's effectiveness: "
    "DeepXGuard achieves 94.60% accuracy with an AUC of 0.9907 on image detection, 83.10% accuracy with an AUC of 0.7557 "
    "on video frame detection, and an overall multi-modal system accuracy of 88.19% across 2,260 combined test samples. "
    "A responsive Flask-based interface is developed to facilitate practical deployment, bridging forensic deep learning "
    "with actionable, interpretable digital verification."
)
keywords_text = (
    "Deepfake Detection, Explainable Artificial Intelligence (XAI), EfficientNet, Grad-CAM, Multimedia Forensics, "
    "Facial Forgery Localization, Convolutional Neural Networks, Video Forensic Analysis."
)
add_abstract(abstract_text, keywords_text)

# SECTION I: INTRODUCTION
add_heading_1("I. INTRODUCTION")
add_para(
    "In recent years, the convergence of deep generative modeling, specifically Generative Adversarial Networks "
    "(GANs) [1], Variational Autoencoders (VAEs), and diffusion models [2], has democratized the synthesis of hyper-realistic "
    "facial imagery and video sequences. These synthesized digital representations, widely termed 'deepfakes', allow "
    "malicious actors to seamlessly superimpose facial identities, alter facial expressions, and manipulate speech with "
    "unprecedented visual fidelity. The misuse of deepfakes poses severe socioeconomic and security hazards, including "
    "identity theft, financial fraud, reputational defamation, political disinformation campaigns, and the compromise of "
    "digital biometric verification systems [3]. Consequently, establishing reliable, automated forensic countermeasures has "
    "emerged as a paramount priority within multimedia security."
)
add_para(
    "Although deep Convolutional Neural Networks (CNNs) have shown remarkable capabilities in detecting digital artifacts, "
    "the vast majority of contemporary detection algorithms suffer from two acute systemic limitations. First, traditional "
    "detectors are predominantly optimized for isolated single-modality tasks—focusing either strictly on static images or "
    "demanding specialized, computationally heavy video sequence models that do not perform well across heterogeneous inputs. "
    "Video streams introduce unique forensic challenges, such as temporal motion blur, inter-frame jitter, and severe H.264/H.265 "
    "compression artifacts, which rapidly degrade image-based classification performance [4]."
)
add_para(
    "Second, and most critically, existing automated detection platforms function as black-box systems [5]. In high-stakes "
    "forensic, legal, and intelligence scenarios, delivering a simple scalar confidence score or binary output (Real vs. Fake) "
    "is fundamentally insufficient. Forensic analysts, security personnel, and end-users demand interpretable justification "
    "explaining precisely which facial anatomical regions or artifactual patterns governed the algorithm's verdict. "
    "Without transparent interpretability, algorithmic predictions lack evidentiary credibility and risk user distrust."
)
add_para(
    "To overcome these challenges, this study proposes DeepXGuard, an explainable deep learning framework engineered for "
    "robust detection and spatial localization of facial deepfakes in both still images and temporal video sequences. "
    "DeepXGuard adopts EfficientNet-B0 [6] as its core classification architecture, leveraging compound feature scaling and "
    "transfer learning. To provide visual interpretability, Gradient-weighted Class Activation Mapping (Grad-CAM) [7] is "
    "directly embedded into the inference pipeline, generating spatial saliency heatmaps that localize forensic inconsistencies "
    "such as blending boundaries, warping artifacts, and facial perimeter distortions. In addition, an end-to-end "
    "lightweight web-based decision support tool is deployed to allow interactive, real-time media auditing."
)

add_heading_2("A. Scope of the Project")
add_para(
    "The DeepXGuard framework encompasses a comprehensive engineering lifecycle spanning multi-source dataset curation, "
    "data augmentation, fine-grained convolutional transfer learning, dual-view inference, multi-frame video aggregation, "
    "and visual explainability. The system supports two primary operational modalities:"
)
add_bullet(
    "Static Facial Image Detection: Rapid classification of facial images using Test-Time Augmentation (TTA) and instant "
    "pixel-level Grad-CAM saliency mapping."
)
add_bullet(
    "Continuous Video Stream Analysis: Automated frame decomposition, robust facial bounding box localization, frame-level "
    "convolutional scoring, confidence-weighted voting, temporal inconsistency estimation, and automatic synthesis of forensic "
    "explanations for the most suspicious frame."
)
add_bullet(
    "Accessible Forensic Interface: An interactive Flask-based architecture that delivers transparent visual explanations "
    "suitable for practical integration into security vetting pipelines."
)

# SECTION II: LITERATURE REVIEW (SKIPPED AS INSTRUCTED)
add_heading_1("II. LITERATURE REVIEW")
add_para(
    "[Literature review section omitted as per project draft specifications. To be incorporated upon completion of "
    "literature review compilation.]"
)

# SECTION III: PROPOSED SYSTEM
add_heading_1("III. PROPOSED SYSTEM")
add_para(
    "DeepXGuard provides an integrated, dual-modality decision support system designed to evaluate digital facial media. "
    "The overall architectural workflow of the framework is depicted in Fig. 1. The pipeline processes raw inputs through "
    "automated facial localization, preprocessing standardization, deep convolutional feature extraction, Test-Time "
    "Augmentation, and decision aggregation, culminating in an explainable Grad-CAM visual verification interface."
)

# Embed Fig 1 directly
fig1_file = BASE_DIR / "fig1_system_architecture.png"
add_image_or_placeholder(
    "Fig. 1",
    "System architecture of the proposed explainable AI-based DeepXGuard framework showing the complete pipeline from data acquisition and facial region extraction to EfficientNet-B0 inference, temporal aggregation, and Grad-CAM visualization.",
    image_path=fig1_file,
    width_inch=6.5
)

add_para(
    "For static imagery, facial inputs are standardized and evaluated with multi-view inference. For video inputs, "
    "sequences are decomposed into discrete frames, cropped to target facial regions, and sequentially scored. "
    "The sequence-level decision is derived via a confidence-weighted voting mechanism that combines individual frame "
    "probabilities with temporal variance metrics to suppress isolated false alarms."
)

add_heading_2("A. Key Features")
add_para("The DeepXGuard architecture incorporates the following fundamental capabilities:")
add_bullet("Unified Dual-Modality Support: Seamlessly ingests both still images (JPEG, PNG) and continuous video sequences (MP4, AVI).")
add_bullet("Compound-Scaled Feature Extraction: Employs EfficientNet-B0 for parameter-efficient, high-precision representation learning.")
add_bullet("Multi-View Test-Time Augmentation: Applies horizontal flip probability averaging during inference to enhance robustness.")
add_bullet("Automated Video Decomposition & Cropping: Implements multi-scale Haar cascade detection with portrait region fallback.")
add_bullet("Confidence-Weighted Decision Aggregation: Combines frame-level classification probabilities with temporal consistency measures.")
add_bullet("Visual Forensic Explainability: Generates spatial Grad-CAM saliency heatmaps highlighting facial manipulation regions.")
add_bullet("Lightweight Deployment: Fully operational on CPU-based infrastructure with low inference latency via a web dashboard.")

add_heading_2("B. Module Description")
add_para(
    "1) Media Ingestion and Preprocessing Module: Ingests digital media files and standardizes image dimensions to 256 × 256 "
    "pixels in RGB color space. Normalization is executed using ImageNet channel statistics (mean = [0.485, 0.456, 0.406], "
    "std = [0.229, 0.224, 0.225]). During training, this module executes aggressive data augmentations including color jitter, "
    "affine transformations, Gaussian blur, and random erasing to simulate video compression artifacts."
)
add_para(
    "2) Video Frame Decomposition & Face Localization Module: Extracts video frames at regular sampling intervals. "
    "Facial regions are detected using an optimized Haar Cascade classifier with a 15% bounding box margin expansion to "
    "preserve critical hairline, jawline, and chin boundary cues. If detection fails due to severe motion blur or extreme "
    "angles, an adaptive portrait-centered fallback crop is applied."
)
add_para(
    "3) Deep Learning Classification Module: Built upon the EfficientNet-B0 architecture. The ImageNet-pretrained backbone "
    "is frozen at lower edge-detection stages, while the top convolutional blocks and adapted classification head (Linear with "
    "Dropout p = 0.3) are fine-tuned using AdamW optimizer and Cosine Annealing learning rate schedule."
)
add_para(
    "4) Temporal Aggregation & Inconsistency Module: For video streams, per-frame softmax probabilities are aggregated. "
    "The overall verdict is derived by computing confidence-weighted scores for fake and real frames. The variance of fake "
    "confidences across the temporal sequence is analyzed; elevated variance indicates flickering synthesis artifacts, "
    "reinforcing the fake detection certainty."
)
add_para(
    "5) Explainability Generation Module: Implements Grad-CAM on the final convolutional feature layer. Gradients of the "
    "target class score are backpropagated to compute channel-wise importance weights. A weighted combination of activation "
    "maps followed by a ReLU operation produces a 2D saliency map, which is upsampled and overlaid onto the face crop."
)

fig2_file = BASE_DIR / "uploads" / "explanation.jpg"
add_image_or_placeholder(
    "Fig. 2",
    "Sample Grad-CAM saliency map visualization produced by DeepXGuard on a manipulated facial sample, localizing synthetic artifacts around facial boundaries.",
    image_path=fig2_file if fig2_file.exists() else None,
    width_inch=3.5
)

add_para(
    "6) Interactive Web Interface Module: Developed using the Flask microframework, providing an intuitive, browser-based "
    "platform for media upload, progress tracking, classification readout, confidence display, and visual Grad-CAM heatmap inspection."
)

add_image_or_placeholder(
    "Fig. 3",
    "Screenshot of the implemented DeepXGuard web application showing the dual image and video detection interface."
)

# SECTION IV: DESIGN AND IMPLEMENTATION
add_heading_1("IV. DESIGN AND IMPLEMENTATION")
add_heading_2("A. System Architecture")
add_para(
    "The system is organized into a modular three-tier architecture comprising presentation, logic, and model execution layers. "
    "The presentation layer utilizes standard HTML5/CSS3 and responsive JavaScript to render media previews and heatmap overlays. "
    "The logic layer is managed by Flask in Python 3.11, orchestrating file routing, OpenCV video stream decoding, and payload "
    "dispatching. The computational engine executes PyTorch-based neural inference and gradient extraction."
)

add_heading_2("B. Software Design Principles")
add_para(
    "DeepXGuard adheres to rigorous software engineering principles: (1) High Cohesion, wherein preprocessing, neural inference, "
    "and XAI visualization exist as decoupled units; (2) Low Coupling, allowing the classification backbone to be upgraded "
    "(e.g., to EfficientNet-B3/B4) without refactoring the video decoder or web interface; and (3) Fault Tolerance, ensuring "
    "graceful fallbacks when facial detection classifiers encounter occluded or corrupted video frames."
)

add_heading_2("C. Deep Learning Framework and Transfer Learning")
add_para(
    "EfficientNet-B0 relies on mobile inverted bottleneck convolutions (MBConv) equipped with squeeze-and-excitation optimization. "
    "The compound scaling mechanism scales depth (d = 1.0), width (w = 1.0), and resolution (r = 256) uniformly. "
    "Transfer learning retains generalized low-level visual representations while fine-tuning the final 4 MBConv blocks "
    "with a reduced learning rate (2 × 10⁻⁵) and the classifier head with a higher rate (5 × 10⁻⁴)."
)

add_heading_2("D. Technology Stack")
add_para("The core implementation environment is detailed in Table I:")
add_table(
    "TABLE I: DeepXGuard Implementation Technology Stack",
    ["Component", "Configuration / Library"],
    [
        ["Programming Language", "Python 3.11.9"],
        ["Deep Learning Framework", "PyTorch 2.x (with Torchvision)"],
        ["Convolutional Backbone", "EfficientNet-B0 (ImageNet Pretrained)"],
        ["Computer Vision", "OpenCV (cv2), Pillow (PIL)"],
        ["Explainable AI", "Custom Grad-CAM Implementation"],
        ["Scientific Computing", "NumPy, Scikit-learn, Matplotlib"],
        ["Web Application Server", "Flask 3.x"],
        ["Execution Hardware", "CPU-based system (Intel Core / AMD Ryzen)"],
    ]
)

add_heading_2("E. Model Training Pipeline")
add_para(
    "Training was conducted on a combined multi-modal dataset unifying Zenodo static facial images (8,000 train, 1,000 validation) "
    "and extracted DFDC video frames. Training hyper-parameters are summarized in Table II. To combat class imbalance, "
    "inverse-frequency cross-entropy loss with 0.05 label smoothing was utilized. Gradients were stabilized via AdamW with "
    "weight decay (10⁻⁴) and gradient clipping at maximum norm 2.0."
)

add_table(
    "TABLE II: Model Training Configuration",
    ["Hyper-parameter", "Reported Value"],
    [
        ["Backbone Architecture", "EfficientNet-B0"],
        ["Input Dimensions", "256 × 256 × 3"],
        ["Batch Size", "32"],
        ["Total Epochs", "10"],
        ["Optimization Algorithm", "AdamW (Weight Decay: 0.0001)"],
        ["Backbone Learning Rate", "0.00002"],
        ["Classifier Learning Rate", "0.0005"],
        ["Loss Function", "Cross Entropy Loss (Label Smoothing: 0.05)"],
        ["Learning Rate Schedule", "Cosine Annealing LR"],
        ["Class Weighting Scheme", "Inverse Frequency Weighting"],
        ["Gradient Norm Clip", "2.0"],
        ["Training Hardware", "CPU"],
    ]
)

add_heading_2("F. Deployment Strategy")
add_para(
    "The application is packaged as a modular lightweight service capable of local deployment or containerized hosting. "
    "By optimizing frame sampling rates and employing CPU-optimized vector operations, the pipeline performs frame inference "
    "in under 50 milliseconds per crop, enabling practical real-time execution without requiring dedicated high-performance GPUs."
)

# SECTION V: RESULTS AND DISCUSSION
add_heading_1("V. RESULTS AND DISCUSSION")
add_para(
    "The quantitative evaluation of DeepXGuard was conducted across three distinct empirical dimensions: "
    "(1) Static image deepfake classification on the Zenodo benchmark; (2) Frame-level video forgery detection on the DFDC "
    "benchmark; and (3) Comprehensive multi-modal performance across the combined testing repository."
)

add_heading_2("A. Static Image Detection Performance")
add_para(
    "The static image evaluation was performed on 1,000 independent test images (500 Real and 500 Fake) from the Zenodo dataset. "
    "DeepXGuard achieved an overall accuracy of 94.60% and an Area Under the ROC Curve (AUC) of 0.9907. "
    "Detailed class-wise metrics are presented in Table III."
)

add_table(
    "TABLE III: Image Deepfake Detection Performance (Zenodo Test Set)",
    ["Class Label", "Precision", "Recall", "F1-Score", "Support"],
    [
        ["Fake", "0.9256", "0.9700", "0.9473", "500"],
        ["Real", "0.9685", "0.9220", "0.9447", "500"],
        ["Macro Average", "0.9470", "0.9460", "0.9460", "1,000"],
        ["Weighted Average", "0.9470", "0.9460", "0.9460", "1,000"],
    ]
)

add_para(
    "As detailed in Table III, the model demonstrates exceptional sensitivity toward synthesized images, capturing 97.00% of fake "
    "faces (recall = 0.9700) with a precision of 0.9256. For real faces, the precision reached 0.9685 with a recall of 0.9220. "
    "The symmetric macro F1-score of 0.9460 verifies balanced discriminatory capacity across pristine and manipulated portraits."
)

add_heading_2("B. Video Frame Detection Performance")
add_para(
    "Video forensic performance was evaluated on 1,260 frames extracted from the DFDC sample dataset, comprising 990 Fake frames "
    "and 270 Real frames. The model recorded a frame-level accuracy of 83.10% with an AUC of 0.7557. Class-wise performance is "
    "cataloged in Table IV."
)

add_table(
    "TABLE IV: Video Frame Deepfake Detection Performance (DFDC Test Set)",
    ["Class Label", "Precision", "Recall", "F1-Score", "Support"],
    [
        ["Fake", "0.8850", "0.9020", "0.8934", "990"],
        ["Real", "0.6135", "0.5704", "0.5912", "270"],
        ["Macro Average", "0.7493", "0.7362", "0.7423", "1,260"],
        ["Weighted Average", "0.8269", "0.8310", "0.8287", "1,260"],
    ]
)

add_para(
    "Analysis of Table IV indicates strong performance on the fake class, recording 90.20% recall and 88.50% precision (F1 = 0.8934). "
    "The real class exhibited lower recall (57.04%) and precision (61.35%). This performance divergence is directly attributable "
    "to the pronounced class imbalance present in the DFDC benchmark (3.67 fake frames for every real frame), alongside video "
    "compression and motion blur artifacts. Despite this severe data asymmetry, the weighted average F1-score reached 0.8287."
)

add_heading_2("C. Overall System Performance Summary")
add_para(
    "Table V summarizes the unified performance of DeepXGuard across both evaluation benchmarks. Out of 2,260 total evaluated "
    "samples, the system correctly classified 1,993 samples, establishing an overall system accuracy of 88.19% and an overall "
    "AUC of 0.8872."
)

add_table(
    "TABLE V: Overall System Performance Summary",
    ["Evaluation Benchmark", "Test Samples", "Accuracy (%)", "ROC-AUC Score"],
    [
        ["Image DeepFake Detection (Zenodo)", "1,000", "94.60%", "0.9907"],
        ["Video Frame Detection (DFDC)", "1,260", "83.10%", "0.7557"],
        ["Combined System Performance", "2,260", "88.19%", "0.8872"],
    ]
)

add_heading_2("D. Confusion Matrix Analysis")
add_para(
    "To provide complete transparency regarding prediction distributions, empirical confusion matrices are reported for both "
    "individual benchmarks and the combined system in Table VI."
)

add_table(
    "TABLE VI: Empirical Confusion Matrices Across Benchmarks",
    ["Benchmark", "Actual Class", "Predicted Fake", "Predicted Real", "Class Accuracy (%)"],
    [
        ["Image (Zenodo)", "Fake (n=500)", "485", "15", "97.00%"],
        ["Image (Zenodo)", "Real (n=500)", "39", "461", "92.20%"],
        ["Video (DFDC)", "Fake (n=990)", "893", "97", "90.20%"],
        ["Video (DFDC)", "Real (n=270)", "116", "154", "57.04%"],
        ["Combined (Total)", "Fake (n=1,490)", "1,378", "112", "92.48% (Recall)"],
        ["Combined (Total)", "Real (n=770)", "155", "615", "79.87% (Recall)"],
    ]
)

# Embed Fig 4 directly
fig4_file = BASE_DIR / "fig4_roc_and_confusion_matrix.png"
add_image_or_placeholder(
    "Fig. 4",
    "DeepXGuard Performance Diagnostics: Confusion matrices and ROC curves for (a,b) Static Image Test Benchmark and (c,d) Video Frame Test Benchmark.",
    image_path=fig4_file,
    width_inch=6.5
)

add_heading_2("E. Explainability and Forensic Qualitative Validation")
add_para(
    "Qualitative evaluation of Grad-CAM saliency heatmaps confirms that DeepXGuard focuses on authentic biometric forgery "
    "indicators. In synthesized portraits, activation maxima consistently concentrate along boundary lines—specifically facial "
    "perimeters, nasal bridges, periocular contours, and lips. These regions correspond directly to known artifacts generated by "
    "face-swap autoencoders and GAN blending algorithms. By visualizing these focal regions, the framework empowers analysts "
    "to visually verify the algorithmic justification behind flagged media."
)

add_image_or_placeholder(
    "Fig. 5",
    "Qualitative forensic analysis: Visual comparison of original inputs and corresponding Grad-CAM heatmaps for "
    "(a) Authentic real portrait, (b) Synthesized fake portrait, and (c) Most suspicious video frame."
)

# SECTION VI: CONCLUSION
add_heading_1("VI. CONCLUSION")
add_para(
    "This paper has presented DeepXGuard, an explainable deep learning decision support system for automated detection and spatial "
    "localization of deepfakes across static facial imagery and video streams. By integrating an ImageNet-pretrained EfficientNet-B0 "
    "backbone with compound scaling, Test-Time Augmentation, temporal confidence-weighted voting, and Grad-CAM interpretability, "
    "DeepXGuard successfully bridges the gap between high-precision classification and forensic transparency."
)
add_para(
    "Rigorous empirical evaluation confirms the effectiveness of the framework: the system achieves 94.60% accuracy and an AUC "
    "of 0.9907 on static image detection, 83.10% accuracy and an AUC of 0.7557 on video frame detection, and an overall multi-modal "
    "system accuracy of 88.19% (AUC: 0.8872) across 2,260 combined test samples. Saliency heatmap evaluations demonstrate that the "
    "network reliably attends to synthetic boundary anomalies and manipulation seams, corroborating its diagnostic validity."
)
add_para(
    "Future work will focus on several key directions: (1) Expanding and balancing the video training corpus using large-scale "
    "benchmarks such as Celeb-DF v2 [8] and FaceForensics++ [9] to enhance real-class video recall; (2) Integrating spatio-temporal "
    "architectures such as Video Vision Transformers (ViViT) [10] or 3D-CNNs to directly model frame-to-frame temporal coherence; "
    "(3) Incorporating frequency-domain spectral analysis (e.g., discrete cosine transforms) to detect spatial artifacts invisible "
    "in RGB space; and (4) Conducting formal user studies with digital forensic experts to quantify the operational utility of "
    "XAI explanations in judicial and intelligence environments."
)

# REFERENCES
add_heading_1("REFERENCES")
references = [
    "[1] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, "
    "\"Generative Adversarial Nets,\" Advances in Neural Information Processing Systems (NeurIPS), vol. 27, pp. 2672–2680, 2014.",
    
    "[2] J. Ho, A. Jain, and P. Abbeel, \"Denoising Diffusion Probabilistic Models,\" Advances in Neural Information "
    "Processing Systems (NeurIPS), vol. 33, pp. 6840–6851, 2020.",
    
    "[3] Y. Mirsky and W. Lee, \"The Creation and Detection of Deepfakes: A Survey,\" ACM Computing Surveys (CSUR), "
    "vol. 54, no. 1, pp. 1–41, 2021. doi: 10.1145/3425780.",
    
    "[4] B. Dolhansky, J. Bitton, B. Pflaum, J. Lu, R. Howes, M. Wang, and C. C. Ferrer, \"The DeepFake Detection Challenge "
    "(DFDC) Dataset,\" arXiv preprint arXiv:2006.07397, 2020.",
    
    "[5] A. Holzinger, C. Biemann, C. S. Pattichis, and D. B. Kell, \"What Do We Need to Build Explainable AI Systems for the "
    "Medical and Forensic Domain?,\" Information Fusion, vol. 86, pp. 101–117, 2022. doi: 10.1016/j.inffus.2022.05.003.",
    
    "[6] M. Tan and Q. V. Le, \"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,\" Proceedings of the "
    "36th International Conference on Machine Learning (ICML), PMLR, vol. 97, pp. 6105–6114, 2019.",
    
    "[7] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, \"Grad-CAM: Visual Explanations from Deep "
    "Networks via Gradient-Based Localization,\" International Journal of Computer Vision (IJCV), vol. 128, no. 2, pp. 336–359, "
    "2020. doi: 10.1007/s11263-019-01228-7.",
    
    "[8] Y. Li, X. Yang, P. Sun, H. Qi, and S. Lyu, \"Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics,\" "
    "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3207–3216, 2020.",
    
    "[9] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, \"FaceForensics++: Learning to Detect "
    "Manipulated Facial Images,\" Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 1–11, 2019.",
    
    "[10] A. Arnab, M. Dehghani, G. Heigold, C. Sun, M. Lučić, and C. Schmid, \"ViViT: A Video Vision Transformer,\" Proceedings of "
    "the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 6836–6846, 2021.",
    
    "[11] I. Loshchilov and F. Hutter, \"Decoupled Weight Decay Regularization,\" International Conference on Learning "
    "Representations (ICLR), 2019.",
    
    "[12] K. He, X. Zhang, S. Ren, and J. Sun, \"Deep Residual Learning for Image Recognition,\" Proceedings of the IEEE Conference "
    "on Computer Vision and Pattern Recognition (CVPR), pp. 770–778, 2016.",
    
    "[13] M. T. Ribeiro, S. Singh, and C. Guestrin, \"'Why Should I Trust You?': Explaining the Predictions of Any Classifier,\" "
    "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), pp. 1135–1144, 2016.",
    
    "[14] S. M. Lundberg and S. I. Lee, \"A Unified Approach to Interpreting Model Predictions,\" Advances in Neural Information "
    "Processing Systems (NeurIPS), vol. 30, pp. 4765–4774, 2017.",
    
    "[15] Zenodo Open Data Repository, \"Real vs Fake Faces Balanced Dataset with Multiple Dataset Splits,\" Zenodo, 2024. "
    "doi: 10.5281/zenodo.14532968.",
]

for ref in references:
    p_ref = doc.add_paragraph()
    p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_ref.paragraph_format.left_indent = Inches(0.25)
    p_ref.paragraph_format.first_line_indent = Inches(-0.25)
    p_ref.paragraph_format.space_after = Pt(3)
    run_ref = p_ref.add_run(ref)
    run_ref.font.size = Pt(8.5)
    run_ref.font.name = 'Times New Roman'

# ── Save Document ─────────────────────────────────────────────────────────────
output_path = BASE_DIR / "DeepXGuard_Journal_Paper_Draft.docx"
doc.save(output_path)
print(f"Successfully generated updated Journal Paper Draft with embedded figures at: {output_path}")
