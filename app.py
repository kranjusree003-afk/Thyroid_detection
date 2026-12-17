import base64
import io
import os
import secrets
import tempfile
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from utils.inference import run_inference

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,  # 8 MB per upload
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "true").lower() == "true",
)
ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "BMP": "image/bmp", "WEBP": "image/webp"}

@app.errorhandler(413)
def too_large(_error):
    return render_template("upload.html", error="That image is larger than 8 MB. Please choose a smaller file."), 413

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/personal-info", methods=["GET", "POST"])
def personal_info():
    # This prototype intentionally does not collect or store patient-identifying information.
    if request.method == "POST":
        return redirect(url_for("upload"))
    return render_template("personal_info.html")

@app.route("/upload", methods=["GET"])
def upload():
    return render_template("upload.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return render_template("upload.html", error="Please choose an image before continuing."), 400

    safe_name = secure_filename(uploaded.filename) or "uploaded-image"
    image_bytes = uploaded.read()
    if not image_bytes:
        return render_template("upload.html", error="The selected file is empty."), 400
    if len(image_bytes) > app.config["MAX_CONTENT_LENGTH"]:
        return render_template("upload.html", error="That image is larger than 8 MB. Please choose a smaller file."), 413

    # Validate the actual image content; do not trust the filename or browser accept filter.
    try:
        with Image.open(io.BytesIO(image_bytes)) as check_image:
            image_format = check_image.format
            check_image.verify()
        if image_format not in ALLOWED_FORMATS:
            raise ValueError("Unsupported image format")
        mime_type = ALLOWED_FORMATS[image_format]
    except (UnidentifiedImageError, OSError, ValueError):
        return render_template("upload.html", error="This file is not a supported image. Please upload a PNG, JPG, BMP, or WEBP image."), 400

    # Inference uses a private temporary file, never a public static/uploads path.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="thyroid_", suffix="." + image_format.lower(), delete=False) as temp_file:
            temp_file.write(image_bytes)
            temp_path = temp_file.name
        results = run_inference(temp_path)
        results["image_data_uri"] = "data:" + mime_type + ";base64," + base64.b64encode(image_bytes).decode("ascii")
        results["original_filename"] = safe_name
        return render_template("results.html", results=results)
    except FileNotFoundError:
        app.logger.exception("Model file is missing")
        return render_template("error.html", message="The AI model files are not available on the server yet. Please contact the project administrator."), 503
    except Exception:
        app.logger.exception("Image analysis failed")
        return render_template("error.html", message="The image could not be processed. Please try another supported image."), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                app.logger.exception("Could not remove temporary upload file")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
