
import os
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = APP_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

VERIFIER_MODEL_PATH = Path(
    os.environ.get(
        "VERIFIER_MODEL_PATH",
        str(MODEL_DIR / "improved_image_verifier.keras")
    )
)

THYROID_MODEL_PATH = Path(
    os.environ.get(
        "THYROID_MODEL_PATH",
        str(MODEL_DIR / "fine_tuned_dual_output_model.keras")
    )
)

THYROID_MODEL_URL = (
    "https://github.com/kranjusree003-afk/"
    "Thyroid_detection/releases/download/v1.0-models/"
    "fine_tuned_dual_output_model.keras"
)

IMAGE_SIZE = (224, 224)
VERIFIER_THRESHOLD = float(
    os.environ.get("VERIFIER_THRESHOLD", "0.5")
)


# --------------------------------------------------
# DOWNLOAD THYROID MODEL IF NOT AVAILABLE LOCALLY
# --------------------------------------------------

def ensure_thyroid_model():
    if THYROID_MODEL_PATH.exists():
        return

    THYROID_MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary_path = THYROID_MODEL_PATH.with_suffix(
        ".download"
    )

    try:
        urllib.request.urlretrieve(
            THYROID_MODEL_URL,
            temporary_path
        )

        if not temporary_path.exists() or temporary_path.stat().st_size == 0:
            raise RuntimeError("Downloaded model file is empty.")

        temporary_path.replace(THYROID_MODEL_PATH)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

_verifier_model = None
_thyroid_model = None


def load_models():

    global _verifier_model, _thyroid_model

    if _verifier_model is None:

        if not VERIFIER_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Verifier model not found: {VERIFIER_MODEL_PATH}"
            )

        _verifier_model = tf.keras.models.load_model(
            str(VERIFIER_MODEL_PATH),
            compile=False
        )

    if _thyroid_model is None:

        ensure_thyroid_model()

        _thyroid_model = tf.keras.models.load_model(
            str(THYROID_MODEL_PATH),
            compile=False
        )

    return _verifier_model, _thyroid_model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image_path):

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            "Unable to read the uploaded image."
        ) from error

    # Models contain their own preprocessing layers.
    # Do not divide by 255 again.

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# --------------------------------------------------
# MODEL OUTPUT EXTRACTION
# --------------------------------------------------

def extract_outputs(predictions):

    if isinstance(predictions, dict):
        binary_output = predictions.get("binary_output")
        tirads_output = predictions.get("tirads_output")

        if binary_output is None or tirads_output is None:
            raise RuntimeError(
                "Unexpected model output names."
            )

    elif isinstance(predictions, (list, tuple)):
        if len(predictions) != 2:
            raise RuntimeError(
                "Expected two outputs from thyroid model."
            )

        binary_output, tirads_output = predictions

    else:
        raise RuntimeError(
            "Unexpected thyroid model output format."
        )

    return binary_output, tirads_output


# --------------------------------------------------
# MAIN INFERENCE FUNCTION
# --------------------------------------------------

def run_inference(image_path):

    verifier_model, thyroid_model = load_models()

    image_array = preprocess_image(image_path)

    # Verify whether the uploaded image is suitable
    # for the research model.

    verifier_prediction = verifier_model.predict(
        image_array,
        verbose=0
    )

    verifier_probability = float(
        np.asarray(verifier_prediction).reshape(-1)[0]
    )

    if not np.isfinite(verifier_probability):
        raise RuntimeError(
            "Invalid verifier model output."
        )

    if verifier_probability < VERIFIER_THRESHOLD:

        return {
            "verified": False,
            "error": (
                "The uploaded image could not be verified "
                "for this research application."
            )
        }

    # Run thyroid classification model

    predictions = thyroid_model.predict(
        image_array,
        verbose=0
    )

    binary_output, tirads_output = extract_outputs(
        predictions
    )

    binary_score = float(
        np.asarray(binary_output).reshape(-1)[0]
    )

    tirads_distribution = np.asarray(
        tirads_output
    ).reshape(-1)

    if (
        not np.isfinite(binary_score)
        or not np.all(np.isfinite(tirads_distribution))
    ):
        raise RuntimeError(
            "Invalid thyroid model output."
        )

    if len(tirads_distribution) != 5:
        raise RuntimeError(
            "Expected five TI-RADS output values."
        )

    predicted_index = int(
        np.argmax(tirads_distribution)
    )

    # These are experimental model outputs.
    # They are not a medical diagnosis.

    return {
        "verified": True,
        "verifier_probability": verifier_probability,
        "binary_model_score": binary_score,
        "tirads_distribution": (
            tirads_distribution.tolist()
        ),
        "predicted_tirads_index": predicted_index,
        "predicted_tirads_class": (
            f"TI-RADS {predicted_index + 1}"
        )
    }
