#!/usr/bin/env python3
"""Flask web app: upload grid photo, get green mask + count."""
import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, render_template_string
from werkzeug.utils import safe_join

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GridNet
from rectify import rectify, sheet_corners
from predict import read_geometric

app = Flask(__name__)
HOME = os.path.dirname(os.path.abspath(__file__))
IMG = 160

# Load model once at startup
model = GridNet()
model.load_state_dict(torch.load(os.path.join(HOME, "model.pt"), map_location="cpu", weights_only=True)["state_dict"])
model.eval()

HTML = """
<!DOCTYPE html>
<html>
<head><title>Seagrass Grid Reader</title>
<style>
body { font-family: sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; }
.upload { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; }
.upload:hover { border-color: #4CAF50; }
img { max-width: 100%; margin: 10px 0; }
.grid { font-family: monospace; font-size: 14px; line-height: 1.2; background: #f0f0f0; padding: 10px; white-space: pre; }
.result { background: #e8f5e9; padding: 15px; margin: 10px 0; border-left: 4px solid #4CAF50; }
</style>
</head>
<body>
<h1>Seagrass Grid Reader</h1>
<p>Upload an underwater photo of the 10×10 seagrass grid. The model will count green squares.</p>

<form method="post" action="/" enctype="multipart/form-data">
<div class="upload">
<input type="file" name="image" accept="image/*" required>
<button type="submit">Analyze</button>
</div>
</form>

{% if result %}
<div class="result">
<h2>Result</h2>
<p><b>Green squares:</b> {{ result.count }}</p>
<p><b>Sheet detected:</b> {{ "Yes" if result.found else "No" }}</p>
<p><b>Confidence:</b> {{ "%.3f" | format(result.min_margin) }} (higher = more certain)</p>
</div>

<h3>Predicted Mask</h3>
<div class="grid">{{ result.grid_display }}</div>

<h3>Original Image</h3>
<img src="data:image/png;base64,{{ result.original_b64 }}" alt="original">

<h3>Rectified Image</h3>
<img src="data:image/png;base64,{{ result.rectified_b64 }}" alt="rectified">
{% endif %}

<h3>Test Images</h3>
<p>Try these synthetic samples:</p>
{% for img in test_images %}
<a href="/test/{{ img }}"><img src="/test/{{ img }}" style="width: 120px; margin: 5px;"></a>
{% endfor %}
</body>
</html>
"""

class Result:
    def __init__(self, mask, count, found, min_margin, original_b64, rectified_b64):
        self.mask = mask
        self.count = count
        self.found = found
        self.min_margin = min_margin
        self.original_b64 = original_b64
        self.rectified_b64 = rectified_b64
        self.grid_display = "\n".join(" ".join("#" if c else "." for c in row) for row in mask.astype(int))

@app.route("/", methods=["GET", "POST"])
def index():
    test_dir = os.path.join(HOME, "test_images")
    test_images = sorted(f for f in os.listdir(test_dir)
                         if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))) \
        if os.path.isdir(test_dir) else []
    if request.method == "GET":
        return render_template_string(HTML, result=None, test_images=test_images)

    file = request.files.get("image")
    if not file:
        return "No file", 400

    try:
        raw = Image.open(file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return "Not a readable image", 400
    original_b64 = _img_to_b64(raw)
    found = sheet_corners(raw) is not None
    canon = rectify(raw, IMG)
    rectified_b64 = _img_to_b64(canon)

    arr = np.asarray(canon, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        probs = torch.sigmoid(model(x)).squeeze(0).numpy().reshape(10, 10)

    min_margin = float((np.abs(probs - 0.5)).min())
    if min_margin < 0.2:
        geo = read_geometric(canon)
        uncertain = (probs > 0.25) & (probs < 0.75)
        probs = np.where(uncertain, 0.5 * probs + 0.5 * geo.astype(np.float32), probs)

    mask = probs > 0.5
    count = int(mask.sum())
    result = Result(mask, count, found, min_margin, original_b64, rectified_b64)
    return render_template_string(HTML, result=result, test_images=test_images)

@app.route("/test/<path:filename>")
def test_img(filename):
    path = safe_join(os.path.join(HOME, "test_images"), filename)
    if path is None or not os.path.isfile(path):
        return "Not found", 404
    try:
        raw = Image.open(path).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return "Not a readable image", 404
    original_b64 = _img_to_b64(raw)
    found = sheet_corners(raw) is not None
    canon = rectify(raw, IMG)
    rectified_b64 = _img_to_b64(canon)

    arr = np.asarray(canon, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        probs = torch.sigmoid(model(x)).squeeze(0).numpy().reshape(10, 10)

    min_margin = float((np.abs(probs - 0.5)).min())
    if min_margin < 0.2:
        geo = read_geometric(canon)
        uncertain = (probs > 0.25) & (probs < 0.75)
        probs = np.where(uncertain, 0.5 * probs + 0.5 * geo.astype(np.float32), probs)

    mask = probs > 0.5
    count = int(mask.sum())
    result = Result(mask, count, found, min_margin, original_b64, rectified_b64)
    return render_template_string(HTML, result=result, test_images=[])

def _img_to_b64(img):
    import base64
    from io import BytesIO
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

if __name__ == "__main__":
    # localhost only, no debugger; PORT overrides for preview harness / busy 5000
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
