from functools import lru_cache

from flask import Flask, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import clinical

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=8 * 1024 * 1024, MAX_FORM_PARTS=16)
app.jinja_env.globals["limits"] = clinical.LIMITS


@lru_cache(maxsize=1)
def clinical_model():
    import joblib

    return joblib.load(clinical.MODEL_PATH)


@lru_cache(maxsize=1)
def cnn_model():
    import ecg
    from tensorflow.keras.models import load_model

    return load_model(ecg.MODEL_PATH, compile=False)


@app.after_request
def protect_response(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; form-action 'self'"
    return response


@app.errorhandler(RequestEntityTooLarge)
def too_large(error):
    return render_template("index.html", error="Submit one image with a total request size under 8 MB."), 413


def predict_ecg(upload):
    import ecg
    import numpy as np

    try:
        pixels = ecg.read_image(upload.stream)
    except ValueError:
        return render_template("index.html", error="Upload a readable single PNG or JPEG up to 16 megapixels."), 400
    if not ecg.is_ecg(pixels):
        message = "We couldn't verify this image as an ECG. Upload a clear, complete ECG report."
        return render_template("index.html", error=message), 422

    output = cnn_model()(pixels[None, ...], training=False).numpy()
    if output.shape != (1, len(ecg.CLASSES)):
        raise ValueError("Unexpected ECG prediction shape")
    scores = output[0]
    if not np.isfinite(scores).all() or (scores < 0).any() or not np.isclose(scores.sum(), 1):
        raise ValueError("Invalid ECG scores")
    label = ecg.LABELS[ecg.CLASSES[scores.argmax()]]
    confidences = dict(zip(ecg.LABELS.values(), scores * 100))
    return render_template("index.html", cnn_prediction=label, confidences=confidences)


def predict_clinical(form):
    try:
        frame = clinical.clinical_input(form)
    except clinical.ClinicalInputError as error:
        return render_template("index.html", error=str(error)), 400
    prediction = clinical_model().predict(frame)[0]
    if prediction not in (0, 1):
        raise ValueError("Unexpected clinical prediction")
    result = "Cardiovascular disease risk" if prediction == 1 else "No cardiovascular disease risk flagged"
    return render_template("index.html", lr_prediction=result)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")
    if request.content_length and request.content_length > app.config["MAX_CONTENT_LENGTH"]:
        raise RequestEntityTooLarge()

    if request.files and (
        request.form or set(request.files) != {"image"} or len(request.files.getlist("image")) != 1
    ):
        return render_template("index.html", error="Submit exactly one ECG image or one clinical form."), 400

    method = "ECG" if request.files else "Clinical"
    try:
        if request.files:
            return predict_ecg(request.files["image"])
        return predict_clinical(request.form)
    except HTTPException:
        raise
    except Exception:
        app.logger.exception("%s prediction failed", method)
        return render_template("index.html", error=f"{method} prediction is temporarily unavailable."), 503


if __name__ == "__main__":
    app.run(debug=False)
