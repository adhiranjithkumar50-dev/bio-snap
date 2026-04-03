from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model


BASE_DIR = Path(__file__).resolve().parent
FALLBACK_DIR = BASE_DIR.parent / "bio snape"
MODEL_CANDIDATES = [
    BASE_DIR / "model.h5",
    FALLBACK_DIR / "model.h5",
]
IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]


class PredictionError(RuntimeError):
    """Raised when the model or image cannot be processed."""


def resolve_model_path() -> Path:
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    raise PredictionError(
        "Model file not found. Place model.h5 in Bio Snap or keep it in the neighboring 'bio snape' folder."
    )


@lru_cache(maxsize=1)
def get_model():
    model_path = resolve_model_path()

    try:
        return load_model(model_path)
    except Exception as exc:  # pragma: no cover
        raise PredictionError(f"Unable to load the trained model: {exc}") from exc


def preprocess_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise PredictionError("The selected file is not a valid image.")

    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype("float32") / 255.0
    return np.expand_dims(image, axis=0)


def classify_image(image_path: Path) -> dict[str, object]:
    model = get_model()
    image_batch = preprocess_image(image_path)

    predictions = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index] * 100)

    scores = [
        {
            "label": label.title(),
            "score": round(float(score) * 100, 2),
        }
        for label, score in zip(CLASS_NAMES, predictions)
    ]
    scores.sort(key=lambda item: item["score"], reverse=True)

    return {
        "label": CLASS_NAMES[predicted_index].title(),
        "confidence": round(confidence, 2),
        "scores": scores,
    }

