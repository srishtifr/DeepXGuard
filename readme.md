# DeepXGuard: Explainable Deep Learning for Deepfake Detection

DeepXGuard is an explainable deep learning framework designed to detect manipulated facial images and sampled video frames. It combines deep learning-based classification with visual explanations to provide insights into the image regions that influence the model's predictions.

The framework uses a shared **EfficientNet-B0 classifier** for both image and video-frame inputs and generates visual explanations using **Grad-CAM**.

## Overview

Deepfake technology enables the creation of highly realistic manipulated facial content. Although deep learning models can identify manipulated media, they often provide predictions without explaining the visual evidence behind their decisions.

DeepXGuard addresses this limitation by combining deepfake classification with explainable AI techniques. It aims to make predictions more interpretable by generating heatmaps that highlight image regions influencing the classifier.

## Key Features

- **Image Deepfake Detection:** Classifies facial images as real or fake.
- **Video Frame Analysis:** Samples frames from videos and performs frame-level deepfake classification.
- **Shared Classification Model:** Uses a single EfficientNet-B0 classifier for both input pipelines.
- **Face Localization:** Uses RetinaFace with fallback detection to locate faces in video frames.
- **Test-Time Augmentation (TTA):** Applies horizontal-flip augmentation during inference.
- **Grad-CAM Explainability:** Generates heatmaps to visualize image regions influencing predictions.
- **Frame-Level Prediction Aggregation:** Combines individual frame predictions to produce an aggregated video-related result.

## System Architecture

DeepXGuard consists of two input pipelines that share the same classification model.

### 1. Image Detection Pipeline

1. Input facial image.
2. Image preprocessing.
3. EfficientNet-B0 classification.
4. Test-time horizontal-flip augmentation.
5. Real/Fake prediction.
6. Grad-CAM heatmap generation.

### 2. Video Detection Pipeline

1. Input video.
2. Frame sampling.
3. Face localization using RetinaFace with fallback detection.
4. Face preprocessing.
5. Shared EfficientNet-B0 classification.
6. Frame-level prediction.
7. Prediction aggregation.
8. Grad-CAM-based visual explanation.

## Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | EfficientNet-B0 |
| Face Detection | RetinaFace |
| Explainable AI | Grad-CAM |
| Image Processing | OpenCV |
| Data Processing | NumPy |
| Data Visualization | Matplotlib |

## Dataset

DeepXGuard was evaluated using two datasets:

| Dataset | Evaluation Samples | Input Type |
|---|---:|---|
| Zenodo | 1,000 | Facial images |
| Celeb-DF v2 | 9,360 | Sampled video frames |
| **Total** | **10,360** | Images and video frames |

The datasets were evaluated separately to measure image-level and video-frame-level classification performance.

## Performance Results

DeepXGuard achieved the following evaluation results:

| Evaluation Metric | Image Dataset (Zenodo) | Video-Frame Dataset (Celeb-DF v2) |
|---|---:|---:|
| Accuracy | 96.00% | 97.44% |
| ROC-AUC | 0.9928 | 0.9719 |
| Test Samples | 1,000 | 9,360 |

**Sample-count-weighted accuracy across both evaluation sets: 97.30%.**

These results represent image-level and video-frame-level classification performance. They do not establish whole-video accuracy.

## Explainable AI with Grad-CAM

DeepXGuard integrates Gradient-weighted Class Activation Mapping (Grad-CAM) to improve the interpretability of deepfake predictions.

Grad-CAM generates visual heatmaps highlighting the image regions that influenced the classifier's prediction.

This helps users understand which facial regions contributed to a real or fake classification rather than relying only on a prediction label.

## Project Objectives

- Develop a deep learning framework for detecting manipulated facial images.
- Extend classification to sampled video frames using a shared model.
- Localize faces in video frames before classification.
- Improve inference using test-time augmentation.
- Provide visual explanations through Grad-CAM.
- Make deepfake classification more interpretable.

## Limitations

- Video evaluation is based on sampled frames rather than whole-video ground-truth classification.
- Frame-level results do not establish temporal consistency or whole-video detection accuracy.
- Grad-CAM highlights influential image regions but does not provide pixel-level ground-truth manipulation masks.
- Performance may vary on datasets and manipulated media not represented in the evaluation data.

## Future Scope

- Improve detection robustness across different deepfake generation techniques.
- Explore temporal feature analysis for video-level detection.
- Evaluate the framework on additional independent datasets.
- Improve face localization and visual explanation methods.
- Enhance the system for practical real-world deployment.

## Conclusion

DeepXGuard combines deep learning-based deepfake classification with explainable AI to improve the interpretability of manipulated facial media detection. By using a shared EfficientNet-B0 classifier for facial images and sampled video frames, along with face localization, test-time augmentation, and Grad-CAM visualizations, the framework provides a unified approach to image- and frame-level deepfake analysis.