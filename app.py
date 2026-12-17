
import os
import urllib.request

# TensorFlow configuration
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from flask import Flask, render_template, request
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
import numpy as np

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

VERIFIER_PATH = os.path.join(
    MODEL_DIR,
    "improved_image_verifier.keras"
)

CLASSIFIER_PATH = os.path.join(
    MODEL_DIR,
    "fine_tuned_dual_output_model.keras"
)

# GitHub Release URL for dual-output classifier
CLASSIFIER_URL = (
    "https://github.com/kranjusree003-afk/"
    "Thyroid_detection/releases/download/"
    "v1.0-models/fine_tuned_dual_output_model.keras"
)

IMAGE_SIZE = (224, 224)

# IMPORTANT:
# Keep False until training preprocessing is confirmed.
NORMALIZE_IMAGES = False


# --------------------------------------------------
# TENSORFLOW SETTINGS
# --------------------------------------------------

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# --------------------------------------------------
# DOWNLOAD CLASSIFIER
# --------------------------------------------------

def download_classifier():

    if os.path.exists(CLASSIFIER_PATH):
        print("Dual-output classifier already exists.")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Downloading dual-output classifier...")

    temporary_path = CLASSIFIER_PATH + ".download"

    try:
        urllib.request.urlretrieve(
            CLASSIFIER_URL,
            temporary_path
        )

        if os.path.getsize(temporary_path) == 0:
            raise RuntimeError("Downloaded classifier is empty.")

        os.replace(temporary_path, CLASSIFIER_PATH)

        print("Classifier downloaded successfully.")

    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


# --------------------------------------------------
# CHECK MODEL FILES
# --------------------------------------------------

if not os.path.exists(VERIFIER_PATH):
    raise FileNotFoundError(
        "Image verifier is missing from the models folder: "
        + VERIFIER_PATH
    )

download_classifier()


# --------------------------------------------------
# LOAD BOTH MODELS
# --------------------------------------------------

print("Loading image verifier...")

verifier = tf.keras.models.load_model(
    VERIFIER_PATH,
    compile=False
)

print("Loading dual-output classifier...")

classifier = tf.keras.models.load_model(
    CLASSIFIER_PATH,
    compile=False
)

print("Both thyroid models loaded successfully.")

print("Verifier input shape:", verifier.input_shape)
print("Classifier input shape:", classifier.input_shape)

print("Verifier output shape:", verifier.output_shape)
print("Classifier output shape:", classifier.output_shape)


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(uploaded_file):

    image = Image.open(uploaded_file)

    image.verify()

    uploaded_file.stream.seek(0)

    image = Image.open(uploaded_file).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if NORMALIZE_IMAGES:
        image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# CONVERT MODEL OUTPUTS
# --------------------------------------------------

def convert_output(output):

    if isinstance(output, dict):
        return {
            str(key): np.asarray(value).flatten().tolist()
            for key, value in output.items()
        }

    if isinstance(output, (list, tuple)):
        return [
            np.asarray(value).flatten().tolist()
            for value in output
        ]

    return np.asarray(output).flatten().tolist()


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    details = None
    error = None

    if request.method == "POST":

        uploaded_file = request.files.get("image")

        if not uploaded_file or not uploaded_file.filename:

            error = "Please select a thyroid ultrasound image."

        else:

            try:

                image_array = preprocess_image(uploaded_file)

                # STAGE 1: IMAGE VERIFICATION

                verifier_output = verifier(
                    image_array,
                    training=False
                )

                # STAGE 2: DUAL-OUTPUT CLASSIFICATION

                classifier_output = classifier(
                    image_array,
                    training=False
                )

                # Preserve outputs without assuming
                # their clinical meanings.

                details = {
                    "verifier_raw_output": convert_output(
                        verifier_output
                    ),

                    "classifier_raw_output": convert_output(
                        classifier_output
                    )
                }

                prediction = (
                    "Image analysis completed. "
                    "Experimental model outputs are available below."
                )

            except (
                UnidentifiedImageError,
                OSError,
                ValueError
            ):

                error = (
                    "The uploaded file could not be processed. "
                    "Please upload a valid image."
                )

            except Exception:

                app.logger.exception("Prediction error")

                error = (
                    "Something went wrong during image analysis. "
                    "Please try again."
                )

    return render_template(
        "index.html",
        prediction=prediction,
        details=details,
        error=error
    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000)),
        debug=False,
        use_reloader=False
    )
