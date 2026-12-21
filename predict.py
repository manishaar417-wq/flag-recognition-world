"""
Prediction Module for the 195-Country World Flag Recognition System.

Handles:
- Safe loading of the trained Keras model (`model/world_flag_model.keras`)
  and label mapping (`model/class_names.json`).
- Image validation, RGB conversion, 128x128 resizing, and normalization.
- Softmax confidence interpretation & Top-K predictions.
- Low-confidence detection for uncertain/ambiguous images.

Can also be used from the command line:
    python src/predict.py path/to/flag.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import CLASS_NAMES_PATH, load_and_preprocess_image, load_class_names

MODEL_PATH = PROJECT_ROOT / "model" / "world_flag_model.keras"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60  # Warn user if top prediction confidence < 60%


def load_model_and_labels(
    model_path: Path = MODEL_PATH,
    labels_path: Path = CLASS_NAMES_PATH,
) -> tuple[tf.keras.Model, list[str]]:
    """Load trained CNN model and its ordered 195-class name mapping."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run `python src/train.py` first to train and save the model."
        )
    class_names = load_class_names(labels_path)
    model = tf.keras.models.load_model(str(model_path))
    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            f"Model output size ({model.output_shape[-1]}) does not match "
            f"number of class labels ({len(class_names)})."
        )
    return model, class_names


def predict_flag(
    image_source: str | Path | bytes | BinaryIO | Image.Image,
    model: tf.keras.Model | None = None,
    class_names: list[str] | None = None,
    top_k: int = 3,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    """
    Predict the country of an uploaded flag image.

    Returns a dictionary containing:
        - `country`: Top predicted country name
        - `confidence`: Float in [0.0, 1.0]
        - `top_predictions`: List of dicts `[{"country": ..., "confidence": ...}, ...]`
        - `is_low_confidence`: True if top confidence < threshold
        - `preprocessed_image`: 128x128 RGB PIL image used as model input
    """
    if model is None or class_names is None:
        model, class_names = load_model_and_labels()

    batch_array, resized_pil = load_and_preprocess_image(image_source)
    probs = model.predict(batch_array, verbose=0)[0]

    k = max(1, min(top_k, len(class_names)))
    top_indices = np.argsort(probs)[::-1][:k]

    top_predictions = [
        {"country": class_names[int(idx)], "confidence": float(probs[int(idx)])}
        for idx in top_indices
    ]
    best = top_predictions[0]

    return {
        "country": best["country"],
        "confidence": best["confidence"],
        "top_predictions": top_predictions,
        "is_low_confidence": best["confidence"] < confidence_threshold,
        "preprocessed_image": resized_pil,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict country from a flag image.")
    parser.add_argument("image_path", type=Path, help="Path to a PNG/JPG/JPEG flag image.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to display.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD, help="Low-confidence warning threshold (0-1).")
    args = parser.parse_args()

    result = predict_flag(args.image_path, top_k=args.top_k, confidence_threshold=args.threshold)
    print(f"\nPredicted Country : {result['country']}")
    print(f"Confidence        : {result['confidence'] * 100:.2f}%")
    if result["is_low_confidence"]:
        print("[WARNING] Low prediction confidence! Image may be unclear, heavily distorted, or unsupported.")
    print(f"\nTop {len(result['top_predictions'])} Predictions:")
    for rank, item in enumerate(result["top_predictions"], start=1):
        print(f"  {rank}. {item['country']:30s} {item['confidence'] * 100:6.2f}%")


if __name__ == "__main__":
    main()
