# ThyroCare – Thyroid Imaging Research

An academic research project exploring deep-learning-based analysis of thyroid ultrasound images using TensorFlow, Keras and Flask.

## About the Project

ThyroCare is an experimental web application developed to explore AI-assisted thyroid ultrasound image analysis.

The application uses two trained deep-learning models:
- **Image Verifier:** Evaluates whether an uploaded image is suitable for the experimental workflow.
- **Thyroid Classifier:** Performs experimental classification using a dual-output neural network.

The application provides a web interface where users can upload an ultrasound image and view a simple processing result.

## Technologies Used

- Python
- TensorFlow and Keras
- Flask
- NumPy
- Pillow
- HTML, CSS and JavaScript
- Gunicorn
- Render (deployment)

## Project Structure

```text
Thyroid_detection/
│
├── app.py
├── requirements.txt
├── Procfile
├── README.md
├── DEPLOYMENT_README.txt
│
├── models/
│   ├── improved_image_verifier.keras
│   └── .gitkeep
│
├── utils/
│   └── inference.py
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── personal_info.html
│   ├── upload.html
│   ├── results.html
│   └── error.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── script.js
```

**Note:** The thyroid classifier model is distributed separately through the GitHub Release to avoid storing the large model file in the regular source directory.

## Application Workflow

1. User opens the ThyroCare web application.
2. User uploads a thyroid ultrasound image.
3. The image is validated by the Flask application.
4. The image verifier evaluates the uploaded image.
5. The thyroid classification model performs experimental inference when applicable.
6. The application displays a simplified processing result.

## Installation

Clone the repository:

```bash
git clone https://github.com/kranjusree003-afk/Thyroid_detection.git
cd Thyroid_detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Model Files

The image verifier is maintained in the repository's `models/` directory.

The thyroid classifier is distributed through the following GitHub Release:

[ThyroCare Model Release – v1.0-models](https://github.com/kranjusree003-afk/Thyroid_detection/releases/tag/v1.0-models)

The inference module downloads the classifier model when it is not already available locally.

## Deployment

The application is configured for deployment using Gunicorn.

See `DEPLOYMENT_README.txt` for deployment instructions and required environment variables.

## Limitations

- The application is an experimental academic prototype.
- Model predictions have not been clinically validated.
- Classification outputs should not be interpreted as confirmed medical findings.
- Performance may vary depending on image quality and training data.

## Medical Disclaimer

This project is intended strictly for educational and academic research purposes.

It is not a medical device and must not be used for diagnosis, treatment decisions or medical advice. Users should consult qualified healthcare professionals regarding thyroid ultrasound findings.

## Author

Developed as an academic mini-project in AI-assisted medical image analysis.
