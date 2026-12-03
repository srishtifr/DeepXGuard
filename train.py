import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms
from pathlib import Path
from model_utils import BASE_DIR, device, build_model, IMAGE_SIZE

print(f"DeepXGuard Training Engine initialized on: {device}")

# ================= Configuration =================
# Options:
#  'combined'          -> Recommended: Merges Zenodo Images (8k) + Celeb-DF v2 Videos
#  'celebdf_processed' -> Only Celeb-DF v2 video frames
#  '8020'              -> Only Zenodo image faces
DATASET_CHOICE = "combined"

# Check Celeb-DF v2 availability
celeb_train_dir = BASE_DIR / "dataset" / "celebdf_processed" / "train"
celeb_val_dir   = BASE_DIR / "dataset" / "celebdf_processed" / "valid"
USE_CELEBDF = celeb_train_dir.exists()

print(f"Celeb-DF v2 processed frames available: {USE_CELEBDF}")

ARCH = "efficientnet_b0"
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE_BACKBONE = 2e-5
LEARNING_RATE_HEAD = 5e-4
WEIGHT_DECAY = 1e-4

MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SAVE_PATH = MODELS_DIR / "deepxguard_model.pth"

# ================= Data Augmentation & Loading =================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.90, 1.10)),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomApply(
        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), value="random"),
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Paths
img_train_dir = BASE_DIR / "dataset" / "8020" / "train"
img_val_dir   = BASE_DIR / "dataset" / "8020" / "valid"

if DATASET_CHOICE == "combined":
    print("Loading Hybrid Dataset: Zenodo (Images) + Celeb-DF v2 (Videos)...")
    if not USE_CELEBDF:
        raise FileNotFoundError(
            f"Celeb-DF v2 processed dataset not found at '{celeb_train_dir}'. "
            "Please run 'python prepare_universal.py' first!"
        )

    ds_img = datasets.ImageFolder(img_train_dir, transform=train_transform)
    ds_celeb = datasets.ImageFolder(celeb_train_dir, transform=train_transform)

    train_dataset = ConcatDataset([ds_img, ds_celeb])
    classes = ds_img.classes
    targets = [s[1] for s in ds_img.samples] + [s[1] for s in ds_celeb.samples]

    val_img = datasets.ImageFolder(img_val_dir, transform=val_transform)
    val_celeb = datasets.ImageFolder(celeb_val_dir, transform=val_transform)
    val_dataset = ConcatDataset([val_img, val_celeb])

    print(f"  [+] Zenodo Images: {len(ds_img)} train samples")
    print(f"  [+] Celeb-DF v2:   {len(ds_celeb)} train samples")

elif DATASET_CHOICE == "celebdf_processed":
    print("Loading Video-Only Dataset: Celeb-DF v2...")
    if not USE_CELEBDF:
        raise FileNotFoundError(
            f"Celeb-DF v2 processed dataset not found at '{celeb_train_dir}'. "
            "Please run 'python prepare_universal.py' first!"
        )

    train_dataset = datasets.ImageFolder(celeb_train_dir, transform=train_transform)
    val_dataset   = datasets.ImageFolder(celeb_val_dir, transform=val_transform)
    classes = train_dataset.classes
    targets = [s[1] for s in train_dataset.samples]

else:  # '8020' (Zenodo only)
    print("Loading Image-Only Dataset: Zenodo 8020...")
    train_dataset = datasets.ImageFolder(img_train_dir, transform=train_transform)
    val_dataset   = datasets.ImageFolder(img_val_dir, transform=val_transform)
    classes = train_dataset.classes
    targets = [s[1] for s in train_dataset.samples]
    classes = train_dataset.classes
    targets = [s[1] for s in train_dataset.samples]

print(f"Dataset Mode: {DATASET_CHOICE.upper()}")
print(f"Classes: {classes}")
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Resolution: {IMAGE_SIZE}x{IMAGE_SIZE}")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# Compute class weights automatically
class_counts = [targets.count(i) for i in range(len(classes))]
total_samples = len(targets)
class_weights = torch.tensor(
    [total_samples / (len(class_counts) * max(c, 1)) for c in class_counts],
    dtype=torch.float
).to(device)

print(f"Class distribution: {dict(zip(classes, class_counts))}")
print(f"Class weights: {class_weights.tolist()}")

# ================= Model Setup =================
print(f"\nBuilding model architecture: {ARCH} (Pretrained on ImageNet)...")
model = build_model(arch=ARCH, num_classes=len(classes), pretrained=True)

# Freeze low-level edge extractors
for param in model.features.parameters():
    param.requires_grad = False

# Unfreeze last 4 blocks for fine-grained deepfake cues
# (works for both efficientnet_b0 and efficientnet_b3)
if ARCH in ("efficientnet_b0", "efficientnet_b3"):
    for block in model.features[-4:]:
        for param in block.parameters():
            param.requires_grad = True
    trainable_features = model.features[-4:].parameters()
elif ARCH == "mobilenet_v2":
    for block in model.features[-6:]:
        for param in block.parameters():
            param.requires_grad = True
    trainable_features = model.features[-6:].parameters()

model = model.to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

optimizer = torch.optim.AdamW([
    {
        "params": trainable_features,
        "lr": LEARNING_RATE_BACKBONE,
        "weight_decay": WEIGHT_DECAY
    },
    {
        "params": model.classifier.parameters(),
        "lr": LEARNING_RATE_HEAD,
        "weight_decay": WEIGHT_DECAY * 5
    }
])

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=1e-6
)

# ================= Training Loop =================
best_accuracy = 0.0

print(f"\nStarting training on {DATASET_CHOICE} for {EPOCHS} epochs...")
print("-" * 55)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    correct_train = 0
    total_train = 0

    for batch_no, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

        if (batch_no + 1) % 50 == 0 or (batch_no + 1) == len(train_loader):
            print(
                f"Epoch {epoch+1:02d}/{EPOCHS:02d} | "
                f"Batch {batch_no+1:03d}/{len(train_loader)} | "
                f"Train Loss: {loss.item():.4f}"
            )

    train_accuracy = 100.0 * correct_train / total_train
    average_loss = total_loss / len(train_loader)

    # Validation Phase
    model.eval()
    correct_val = 0
    total_val = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            correct_val += (predictions == labels).sum().item()
            total_val += labels.size(0)

    val_accuracy = 100.0 * correct_val / total_val
    average_val_loss = val_loss / len(val_loader)

    scheduler.step()

    print(f"\n>>> Epoch {epoch+1:02d}/{EPOCHS:02d} Summary:")
    print(f"    Train Loss: {average_loss:.4f} | Train Acc: {train_accuracy:.2f}%")
    print(f"    Val Loss:   {average_val_loss:.4f} | Val Acc:   {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "arch": ARCH,
                "image_size": IMAGE_SIZE,
                "best_accuracy": best_accuracy,
                "dataset": DATASET_CHOICE
            },
            MODEL_SAVE_PATH
        )
        print(f"    [+] New Best Model Saved! (Val Accuracy: {best_accuracy:.2f}%)")

    print("-" * 55)

print("\nTraining completed!")
print(f"Best Validation Accuracy achieved: {best_accuracy:.2f}%")
print(f"Saved model path: {MODEL_SAVE_PATH}")
