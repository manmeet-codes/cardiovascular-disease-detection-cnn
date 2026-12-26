from functools import lru_cache

import joblib
import numpy as np
from flask import Flask, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

import clinical
import ecg

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=8 * 1024 * 1024, MAX_FORM_PARTS=16)
app.jinja_env.globals["limits"] = clinical.LIMITS


@lru_cache(maxsize=1)
def clinical_model():
    return joblib.load(clinical.MODEL_PATH)


@lru_cache(maxsize=1)
def cnn_model():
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


def predict_ecg(pixels):
    scores = cnn_model()(pixels[None, ...], training=False).numpy()[0]
    if scores.shape != (len(ecg.CLASSES),) or not np.isfinite(scores).all():
        raise ValueError("Invalid ECG scores")
    label = ecg.LABELS[ecg.CLASSES[scores.argmax()]]
    confidences = dict(zip(ecg.LABELS.values(), scores * 100))
    return render_template("index.html", cnn_prediction=label, confidences=confidences)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")
    if request.content_length and request.content_length > app.config["MAX_CONTENT_LENGTH"]:
        raise RequestEntityTooLarge()

    try:
        if request.files:
            if request.form or set(request.files) != {"image"} or len(request.files.getlist("image")) != 1:
                raise ValueError("Submit exactly one ECG image or one clinical form.")
            pixels = ecg.read_image(request.files["image"].stream)
        else:
            frame = clinical.clinical_input(request.form)
    except ValueError as error:
        return render_template("index.html", error=str(error)), 400

    try:
        if request.files:
            return predict_ecg(pixels)
        prediction = clinical_model().predict(frame)[0]
        result = "Cardiovascular disease risk" if prediction == 1 else "No cardiovascular disease risk flagged"
        return render_template("index.html", lr_prediction=result)
    except Exception:
        app.logger.exception("Model inference failed")
        return render_template("index.html", error="This prediction is temporarily unavailable."), 503


if __name__ == "__main__":
    app.run(debug=False)
