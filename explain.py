import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from model_utils import BASE_DIR, device, load_model, get_transform, IMAGE_SIZE

transform = get_transform(IMAGE_SIZE)


def generate_explanation(image_path, output_path=None):
    image_path = Path(image_path)
    if output_path is None:
        upload_dir = BASE_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        output_path = upload_dir / "explanation.jpg"
    else:
        output_path = Path(output_path)

    model, classes = load_model()
    model.eval()

    image = Image.open(image_path).convert("RGB")
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(f"Could not read image from {image_path}")

    orig_h, orig_w = original.shape[:2]
    image_tensor = transform(image).unsqueeze(0).to(device)

    activations = []
    gradients = []

    target_layer = model.features[-1]

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    handle1 = target_layer.register_forward_hook(forward_hook)
    handle2 = target_layer.register_full_backward_hook(backward_hook)

    try:
        output = model(image_tensor)
        predicted = output.argmax(dim=1)

        model.zero_grad()
        output[0, predicted.item()].backward()
    finally:
        handle1.remove()
        handle2.remove()

    grads = gradients[0]
    acts = activations[0]

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1)
    cam = torch.relu(cam)
    cam = cam.squeeze().detach().cpu().numpy()

    # Overlay precisely on original resolution
    cam = cv2.resize(cam, (orig_w, orig_h))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    result = cv2.addWeighted(original, 0.65, heatmap, 0.35, 0)
    cv2.imwrite(str(output_path), result)

    predicted_label = classes[predicted.item()].upper()
    return predicted_label


if __name__ == "__main__":
    test_img = BASE_DIR / "test_image.jpg"
    if test_img.exists():
        prediction = generate_explanation(str(test_img))
        print("Prediction:", prediction)
        print("Explanation saved in uploads/explanation.jpg")