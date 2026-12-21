"""
Image Preprocessing & Dataset Loading Module.

Beginner Concepts Explained in Code:
- Pixels & RGB values: A color image is a 3D grid of numbers (Height x Width x 3).
  Every pixel has 3 numbers: Red, Green, and Blue, each ranging from 0 to 255.
- Resizing (128 x 128): CNNs require every input image to have the exact same shape.
- Normalization (0.0 to 1.0): Dividing pixel values by 255.0 keeps numbers small,
  which helps the neural network learn faster and more stably.
- Safe Data Augmentation: Slightly rotates, shifts, zooms, or brightens flags during
  training ONLY. We never flip flags or change their colors because that would change
  which country the flag represents!
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)

TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
VAL_DIR = PROJECT_ROOT / "dataset" / "validation"
TEST_DIR = PROJECT_ROOT / "dataset" / "test"
CLASS_NAMES_PATH = PROJECT_ROOT / "model" / "class_names.json"


def load_class_names(path: Path = CLASS_NAMES_PATH) -> list[str]:
    """Load the saved 195-class label list from `model/class_names.json`."""
    if not path.exists():
        raise FileNotFoundError(
            f"Class label file not found at {path}. "
            "Run `python src/data_loader.py` first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "class_names" in data:
        return list(data["class_names"])
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"Unexpected format in {path}")


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """Safely convert any PIL image mode (RGBA, P, L, etc.) to 3-channel RGB."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return image.convert("RGB")


def load_and_preprocess_image(
    source: str | Path | bytes | BinaryIO | Image.Image,
    img_size: tuple[int, int] = IMG_SIZE,
) -> tuple[np.ndarray, Image.Image]:
    """
    Load an image from a path, raw bytes, file-like object, or PIL Image,
    validate it, convert to RGB, resize to `128x128`, and normalize to `[0.0, 1.0]`.

    Uses Pillow for safe decoding and OpenCV for clean RGB resizing/preprocessing.

    Returns:
        (normalized_batch_array, resized_rgb_pil_image)
        - normalized_batch_array has shape `(1, 128, 128, 3)` and dtype `float32`.
        - resized_rgb_pil_image is a `128x128` RGB PIL image for UI display.
    """
    try:
        if isinstance(source, Image.Image):
            pil_img = source.copy()
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            pil_img = Image.open(path)
            pil_img.load()
        elif isinstance(source, (bytes, bytearray)):
            pil_img = Image.open(BytesIO(source))
            pil_img.load()
        else:
            pil_img = Image.open(source)
            pil_img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    rgb_img = convert_to_rgb(pil_img)
    rgb_np = np.asarray(rgb_img, dtype=np.uint8)
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3 or rgb_np.shape[0] == 0 or rgb_np.shape[1] == 0:
        raise ValueError(f"Unexpected image shape after RGB conversion: {rgb_np.shape}")

    # OpenCV expects (width, height) for cv2.resize
    target_h, target_w = img_size
    resized_np = cv2.resize(rgb_np, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Normalize pixel values from 0..255 down to 0.0..1.0
    normalized = resized_np.astype(np.float32) / 255.0
    batch_array = np.expand_dims(normalized, axis=0)

    resized_pil = Image.fromarray(resized_np, mode="RGB")
    return batch_array, resized_pil


def build_augmentation_layer(name: str = "flag_data_augmentation") -> tf.keras.Sequential:
    """
    Create identity-preserving Keras augmentation layers (active ONLY during training).

    NOTE:
    - Input is assumed to be normalized to `[0.0, 1.0]`, so `value_range=(0.0, 1.0)`
      is explicitly set for RandomBrightness.
    - NO RandomFlip (flipping mirrors/inverts national flags and breaks identity!).
    - NO hue shifts (changing colors turns one country's flag into another!).
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(factor=0.035, fill_mode="nearest"),
            tf.keras.layers.RandomTranslation(height_factor=0.05, width_factor=0.05, fill_mode="nearest"),
            tf.keras.layers.RandomZoom(height_factor=(-0.08, 0.08), width_factor=(-0.08, 0.08), fill_mode="nearest"),
            tf.keras.layers.RandomContrast(factor=0.18),
            tf.keras.layers.RandomBrightness(factor=0.16, value_range=(0.0, 1.0)),
        ],
        name=name,
    )


def _normalize_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Scale uint8 [0, 255] image tensors to float32 [0.0, 1.0]."""
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels


def load_image_datasets(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR,
    img_size: tuple[int, int] = IMG_SIZE,
    batch_size: int = 32,
    repeat_train: int = 1,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """
    Load train, validation, and test datasets from directory structure:
        dataset/<split>/<country_name>/*.png|.jpg

    Returns `(train_ds, val_ds, test_ds, class_names)`.
    All images are RGB, resized to `128x128`, and normalized to `[0.0, 1.0]`.
    """
    for folder in (train_dir, val_dir, test_dir):
        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder missing: {folder}. "
                "Run `python src/data_loader.py` first."
            )

    train_raw = tf.keras.utils.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        image_size=img_size,
        batch_size=None,  # batch after optional repeat + shuffle for richer epoch coverage
        shuffle=True,
        seed=seed,
    )
    class_names = list(train_raw.class_names)

    val_raw = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        class_names=class_names,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    test_raw = tf.keras.utils.image_dataset_from_directory(
        str(test_dir),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        class_names=class_names,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE

    # Repeat training examples inside each epoch when each class only has 1-2 canonical images,
    # so the CNN receives many distinct randomly-augmented views per epoch.
    train_ds = train_raw.cache()
    if repeat_train > 1:
        train_ds = train_ds.repeat(repeat_train)
    train_ds = (
        train_ds.shuffle(buffer_size=max(512, len(class_names) * 4), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size)
        .map(_normalize_batch, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    val_ds = val_raw.map(_normalize_batch, num_parallel_calls=autotune).cache().prefetch(autotune)
    test_ds = test_raw.map(_normalize_batch, num_parallel_calls=autotune).cache().prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names


if __name__ == "__main__":
    print(f"Preprocessing config: IMG_SIZE={IMG_SIZE}, INPUT_SHAPE={INPUT_SHAPE}")
    if CLASS_NAMES_PATH.exists():
        names = load_class_names()
        print(f"Loaded {len(names)} classes from {CLASS_NAMES_PATH}")
    else:
        print("Dataset not downloaded yet. Run `python src/data_loader.py` first.")
