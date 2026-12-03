import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Auto-detect device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 256


def get_transform(image_size=IMAGE_SIZE):
    """Standard evaluation/inference transformation matching ImageNet stats."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def build_model(arch="efficientnet_b3", num_classes=2, pretrained=True):
    """
    Builds the model architecture.
    Options:
      'efficientnet_b3' — Best accuracy (~90%+), recommended
      'efficientnet_b0' — Lighter, still good (~87%)
      'mobilenet_v2'    — Lightest, lowest accuracy (legacy)
    """
    if arch == "efficientnet_b3":
        weights = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b3(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    elif arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(model.last_channel, num_classes)
        )

    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    return model


def load_model(model_filename="deepxguard_model.pth"):
    """
    Loads the trained model checkpoint.
    Supports efficientnet_b3, efficientnet_b0, and legacy mobilenet_v2 checkpoints.
    """
    model_path = BASE_DIR / "models" / model_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run train.py first."
        )

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    classes = checkpoint.get("classes", ["fake", "real"])
    arch = checkpoint.get("arch", "mobilenet_v2")

    model = build_model(arch=arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, classes
