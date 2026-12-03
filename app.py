from flask import Flask, render_template_string, request, send_file
from pathlib import Path

from predict import predict_image
from explain import generate_explanation
from video_detect import detect_video

app = Flask(__name__)

UPLOAD_FOLDER = Path(__file__).resolve().parent / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>DeepXGuard</title>
<style>
body {
    font-family: 'Segoe UI', Arial, sans-serif;
    background: #eef2f7;
    text-align: center;
    padding: 40px;
    margin: 0;
}
.container {
    background: white;
    padding: 35px;
    width: 60%;
    margin: auto;
    border-radius: 14px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
}
h1 {
    color: #1a365d;
    margin-bottom: 5px;
}
h3 {
    color: #4a5568;
    margin-top: 5px;
}
.card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 15px;
    border-radius: 10px;
    margin: 20px 0;
}
button {
    background: #2b6cb0;
    color: white;
    padding: 10px 24px;
    border: none;
    border-radius: 6px;
    font-size: 15px;
    cursor: pointer;
    transition: 0.2s;
}
button:hover {
    background: #2c5282;
}
input {
    margin: 12px;
}
.result-box {
    margin-top: 25px;
    padding: 15px;
    border-radius: 8px;
    font-size: 20px;
    font-weight: bold;
}
.badge-fake {
    background: #fed7d7;
    color: #9b2c2c;
    border: 1px solid #feb2b2;
}
.badge-real {
    background: #c6f6d5;
    color: #22543d;
    border: 1px solid #9ae6b4;
}
.badge-neutral {
    background: #edf2f7;
    color: #4a5568;
}
.explanation-section {
    margin-top: 25px;
}
.explanation-img {
    border-radius: 8px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.15);
    margin-top: 10px;
}
</style>
</head>
<body>

<div class="container">
<h1>DeepXGuard</h1>
<h3>Explainable Deepfake Detection & Localization System</h3>

<div class="card">
    <form action="/image" method="POST" enctype="multipart/form-data">
        <h3>Image Deepfake Detection</h3>
        <input type="file" name="file" accept="image/*" required>
        <br>
        <button type="submit">Analyze Image</button>
    </form>
</div>

<div class="card">
    <form action="/video" method="POST" enctype="multipart/form-data">
        <h3>Video Deepfake Detection</h3>
        <input type="file" name="file" accept="video/*" required>
        <br>
        <button type="submit">Analyze Video</button>
    </form>
</div>

{% if result_text %}
<div class="result-box {{ result_class }}">
    {{ result_text }}
</div>
{% endif %}

{% if explanation %}
<div class="explanation-section">
    <h3>Explainability: Grad-CAM Saliency Map</h3>
    <p style="color: #718096; font-size: 14px;">Highlights facial manipulation and boundary artifacts driving the decision.</p>
    <img src="/explanation" class="explanation-img" width="360">
</div>
{% endif %}

</div>

</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(
        HTML,
        result_text="",
        result_class="badge-neutral",
        explanation=False
    )


@app.route("/image", methods=["POST"])
def image_detection():
    file = request.files.get("file")
    if not file or file.filename == "":
        return "Please select an image."

    path = UPLOAD_FOLDER / "uploaded_image.jpg"
    file.save(str(path))

    label, confidence = predict_image(str(path))
    generate_explanation(str(path))

    result_text = f"Prediction: {label} | Confidence: {confidence}%"
    result_class = "badge-fake" if label == "FAKE" else "badge-real"

    return render_template_string(
        HTML,
        result_text=result_text,
        result_class=result_class,
        explanation=True
    )


@app.route("/explanation")
def explanation_image():
    explanation_file = UPLOAD_FOLDER / "explanation.jpg"
    return send_file(str(explanation_file))


@app.route("/video", methods=["POST"])
def video_detection():
    file = request.files.get("file")
    if not file or file.filename == "":
        return "Please select a video."

    path = UPLOAD_FOLDER / "uploaded_video.mp4"
    file.save(str(path))

    result = detect_video(str(path))

    verdict = result.get("video_prediction", "UNKNOWN")
    fake_frames = result.get("fake_frames", 0)
    total_frames = result.get("total_frames_analyzed", 0)
    fake_pct = result.get("fake_percentage", "0%")

    result_text = (
        f"Video Verdict: {verdict} | "
        f"Manipulated Frames: {fake_frames}/{total_frames} ({fake_pct})"
    )

    result_class = "badge-fake" if verdict == "FAKE" else "badge-real"
    has_explanation = result.get("has_explanation", False)

    return render_template_string(
        HTML,
        result_text=result_text,
        result_class=result_class,
        explanation=has_explanation
    )


if __name__ == "__main__":
    app.run(debug=True)
