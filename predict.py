import torch
from PIL import Image
from pathlib import Path
from model_utils import BASE_DIR, device, load_model, get_transform, IMAGE_SIZE

transform = get_transform(IMAGE_SIZE)


def predict_image(image_path, use_tta=True):
    model, classes = load_model()
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)

        if use_tta:
            flipped_tensor = torch.flip(image_tensor, dims=[3])
            outputs_flipped = model(flipped_tensor)
            probs_flipped = torch.softmax(outputs_flipped, dim=1)
            probs = (probs + probs_flipped) / 2.0

        confidence, predicted = probs.max(dim=1)

    label = classes[predicted.item()]
    confidence_val = confidence.item() * 100

    return label.upper(), round(confidence_val, 2)


if __name__ == "__main__":
    test_img = BASE_DIR / "test_image.jpg"
    if test_img.exists():
        label, confidence = predict_image(str(test_img))
        print("Prediction:", label)
        print("Confidence:", confidence, "%")