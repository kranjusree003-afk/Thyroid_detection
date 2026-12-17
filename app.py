
import os
import urllib.request

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from flask import Flask, render_template, request
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
import numpy as np

# TensorFlow configuration
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Model paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VERIFIER_PATH = os.path.join(
    BASE_DIR, "models", "improved_image_verifier.keras"
)

CLASSIFIER_PATH = os.path.join(
    BASE_DIR, "models", "fine_tuned_dual_output_model.keras"
)

# GitHub Release download
MODEL_URL = (
    "https://github.com/kranjusree003-afk/"
    "Thyroid_detection/releases/download/"
    "v1.0-models/fine_tuned_dual_output_model.keras"
)

# Download classifier if it is not already available
def download_classifier():
    if not os.path.exists(CLASSIFIER_PATH):
        os.makedirs(os.path.dirname(CLASSIFIER_PATH), exist_ok=True)
        print("Downloading thyroid classifier...")

        urllib.request.urlretrieve(
            MODEL_URL,
            CLASSIFIER_PATH
        )

        print("Classifier downloaded successfully.")

# Load models
download_classifier()

verifier = tf.keras.models.load_model(
    VERIFIER_PATH,
    compile=False
)

classifier = tf.keras.models.load_model(
    CLASSIFIER_PATH,
    compile=False
)

print("Both thyroid models loaded successfully.")

# Image preprocessing
def preprocess_image(file):
    image = Image.open(file).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array

# Main route
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    details = None
    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:
            error = "Please select an image."

        else:
            try:
                image_array = preprocess_image(file)

                # Stage 1: Image verifier
                verifier_output = verifier(
                    image_array,
                    training=False
                )

                # Stage 2: Dual-output classifier
                classifier_output = classifier(
                    image_array,
                    training=False
                )

                # Preserve raw outputs until their
                # meanings and thresholds are verified.
                verifier_values = np.asarray(
                    verifier_output
                ).flatten().tolist()

                binary_values = np.asarray(
                    classifier_output[0]
                ).flatten().tolist()

                tirads_values = np.asarray(
                    classifier_output[1]
                ).flatten().tolist()

                details = {
                    "verifier_raw_output": verifier_values,
                    "binary_raw_output": binary_values,
                    "tirads_raw_output": tirads_values
                }

                prediction = (
                    "Image processed successfully. "
                    "Experimental model outputs are available below."
                )

            except (UnidentifiedImageError, OSError, ValueError):
                error = "The uploaded file could not be processed as an image."

            except Exception as exc:
                print("Prediction error:", str(exc))
                error = "Something went wrong while processing the image."

    return render_template(
        "index.html",
        prediction=prediction,
        details=details,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000)),
        debug=False,
        use_reloader=False
    )
