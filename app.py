from __future__ import annotations

from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from predictor import PredictionError, classify_image


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


app = Flask(__name__)
app.config["SECRET_KEY"] = "bio-snap-2-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(uploaded_file):
    if uploaded_file is None or uploaded_file.filename == "":
        raise PredictionError("Please choose an image before clicking analyze.")

    if not is_allowed_file(uploaded_file.filename):
        raise PredictionError("Upload a JPG, JPEG, PNG, BMP, or WEBP image.")

    filename = secure_filename(uploaded_file.filename)
    save_path = UPLOAD_DIR / filename
    uploaded_file.save(save_path)
    return filename, save_path


@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")


@app.route("/upload", methods=["GET"])
def upload_page():
    return render_template("upload.html")


@app.route("/predict", methods=["POST"])
def predict_page():
    try:
        filename, save_path = save_uploaded_file(request.files.get("image"))
        result = classify_image(save_path)
    except PredictionError as exc:
        flash(str(exc))
        return redirect(url_for("upload_page"))

    return render_template(
        "result.html",
        prediction=result,
        uploaded_image=f"uploads/{filename}",
    )


@app.route("/api/predict", methods=["POST"])
def predict_api():
    try:
        filename, save_path = save_uploaded_file(request.files.get("image"))
        result = classify_image(save_path)
    except PredictionError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "prediction": result["label"],
            "confidence": result["confidence"],
            "scores": result["scores"],
            "image_url": url_for("static", filename=f"uploads/{filename}"),
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
