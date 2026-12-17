
THYROID AI RESEARCH WEB APPLICATION
===================================

PROJECT TYPE
------------
Academic research prototype using Flask and TensorFlow.

TECHNOLOGY
----------
- Python
- Flask
- TensorFlow / Keras
- EfficientNetB0
- HTML
- CSS
- JavaScript

APPLICATION FEATURES
--------------------
- Responsive healthcare-themed interface.
- Thyroid ultrasound image upload.
- Image verification using a trained AI model.
- Experimental image processing.
- Patient-friendly result information.
- Upload validation and error handling.

PROJECT STRUCTURE
-----------------
app.py
requirements.txt
DEPLOYMENT_README.txt
utils/inference.py
templates/
static/css/style.css
static/js/script.js

MODEL FILES
-----------
The application requires two trained Keras model files:

1. improved_image_verifier.keras
2. fine_tuned_dual_output_model.keras

Configure their locations using:

VERIFIER_MODEL_PATH
THYROID_MODEL_PATH

DEPLOYMENT
----------
Platform: Render
Framework: Flask
Start command: gunicorn app:app

Set these environment variables on Render:

SECRET_KEY = A long random secret value
COOKIE_SECURE = true
VERIFIER_MODEL_PATH = path to verifier model
THYROID_MODEL_PATH = path to thyroid model

IMPORTANT MEDICAL DISCLAIMER
----------------------------
This project is intended exclusively for educational
and academic research purposes.

It is not a medical device and does not provide a
medical diagnosis. Its experimental predictions must
not be used for healthcare decisions.

Users should consult qualified healthcare
professionals regarding medical findings.
