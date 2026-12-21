"""
CNN Model Training Script for the 195-Country World Flag Recognition System.

Outputs saved upon completion:
- `model/world_flag_model.keras`   (best checkpoint based on validation loss)
- `model/class_names.json`         (ordered 195-class label mapping)
- `results/training_history.json`  (epoch-by-epoch metrics)
- `results/accuracy.png`           (training vs. validation accuracy curve)
- `results/loss.png`               (training vs. validation loss curve)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.countries import get_countries
from src.preprocess import (
    CLASS_NAMES_PATH,
    INPUT_SHAPE,
    build_augmentation_layer,
    load_image_datasets,
)

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "world_flag_model.keras"
RESULTS_DIR = PROJECT_ROOT / "results"
HISTORY_PATH = RESULTS_DIR / "training_history.json"
ACCURACY_PNG_PATH = RESULTS_DIR / "accuracy.png"
LOSS_PNG_PATH = RESULTS_DIR / "loss.png"


def build_flag_cnn(num_classes: int, input_shape: tuple[int, int, int] = INPUT_SHAPE) -> tf.keras.Model:
    """
    Build a compact, spatial-layout-preserving CNN from scratch (no pretrained weights).
    Keeps a 4x4 spatial feature grid before Flatten so left/right and top/bottom
    stripe order (e.g., Ireland vs. Cote d'Ivoire, Poland vs. Indonesia) is preserved.
    """
    inputs = tf.keras.Input(shape=input_shape, name="flag_input")
    x = build_augmentation_layer()(inputs)

    # Block 1 (128x128 -> 64x64)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.Activation("relu", name="relu1")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Block 2 (64x64 -> 32x32)
    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.Activation("relu", name="relu2")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool2")(x)

    # Block 3 (32x32 -> 16x16)
    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.Activation("relu", name="relu3")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool3")(x)

    # Block 4 (16x16 -> 8x8 -> 4x4)
    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv4")(x)
    x = tf.keras.layers.BatchNormalization(name="bn4")(x)
    x = tf.keras.layers.Activation("relu", name="relu4")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool4")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool5_spatial_grid")(x)

    # Classifier Head
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dropout(0.35, name="dropout1")(x)
    x = tf.keras.layers.Dense(384, use_bias=False, name="dense1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_dense")(x)
    x = tf.keras.layers.Activation("relu", name="relu_dense")(x)
    x = tf.keras.layers.Dropout(0.25, name="dropout2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="country_softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="WorldFlagCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_curves(
    history_dict: dict[str, list[float]],
    accuracy_path: Path = ACCURACY_PNG_PATH,
    loss_path: Path = LOSS_PNG_PATH,
) -> None:
    """Save separate training/validation accuracy and loss graphs in `results/`."""
    accuracy_path.parent.mkdir(parents=True, exist_ok=True)
    loss_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict.get("accuracy", [])) + 1)

    # 1. Accuracy graph -> results/accuracy.png
    fig_acc, ax_acc = plt.subplots(figsize=(7.5, 4.8))
    ax_acc.plot(epochs, history_dict.get("accuracy", []), label="Training Accuracy", linewidth=2.2)
    ax_acc.plot(epochs, history_dict.get("val_accuracy", []), label="Validation Accuracy", linewidth=2.2)
    ax_acc.set_title("Training & Validation Accuracy", fontsize=13, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0, 1.05)
    ax_acc.grid(True, linestyle="--", alpha=0.5)
    ax_acc.legend(loc="lower right")
    fig_acc.tight_layout()
    fig_acc.savefig(accuracy_path, dpi=150)
    plt.close(fig_acc)

    # 2. Loss graph -> results/loss.png
    fig_loss, ax_loss = plt.subplots(figsize=(7.5, 4.8))
    ax_loss.plot(epochs, history_dict.get("loss", []), label="Training Loss", linewidth=2.2)
    ax_loss.plot(epochs, history_dict.get("val_loss", []), label="Validation Loss", linewidth=2.2)
    ax_loss.set_title("Training & Validation Loss", fontsize=13, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Sparse Categorical Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    ax_loss.legend(loc="upper right")
    fig_loss.tight_layout()
    fig_loss.savefig(loss_path, dpi=150)
    plt.close(fig_loss)

    print(f"Saved accuracy graph to {accuracy_path}")
    print(f"Saved loss graph to     {loss_path}")


def save_class_names_file(class_names: list[str], out_path: Path = CLASS_NAMES_PATH) -> None:
    """Persist ordered class labels aligned with the Keras model output layer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_source = "directory_training"
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(old, dict) and old.get("source"):
                existing_source = old["source"]
        except Exception:
            pass

    name_to_code = {name: code for code, name in get_countries().items()}
    payload = {
        "num_classes": len(class_names),
        "source": existing_source,
        "class_names": class_names,
        "iso_codes": {name: name_to_code.get(name, "") for name in class_names},
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(class_names)} class labels to {out_path}")


def train(epochs: int = 40, batch_size: int = 32, repeat_train: int = 4, seed: int = 42) -> None:
    tf.keras.utils.set_random_seed(seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_ds, val_ds, _test_ds, class_names = load_image_datasets(
        batch_size=batch_size,
        repeat_train=repeat_train,
        seed=seed,
    )
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes.")
    save_class_names_file(class_names)

    model = build_flag_cnn(num_classes=num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print(f"\nStarting training for up to {epochs} epochs (batch_size={batch_size}, repeat_train={repeat_train})...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    HISTORY_PATH.write_text(json.dumps(history_dict, indent=2), encoding="utf-8")
    print(f"Saved training history to {HISTORY_PATH}")

    plot_training_curves(history_dict, ACCURACY_PNG_PATH, LOSS_PNG_PATH)

    if not MODEL_PATH.exists():
        model.save(str(MODEL_PATH))

    best_val_acc = max(history_dict.get("val_accuracy", [0.0]))
    best_val_loss = min(history_dict.get("val_loss", [0.0]))
    print("\nTraining finished!")
    print(f"  Best model saved at:      {MODEL_PATH}")
    print(f"  Best validation accuracy: {best_val_acc * 100:.2f}%")
    print(f"  Best validation loss:     {best_val_loss:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the World Flag CNN model.")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument(
        "--repeat-train",
        type=int,
        default=4,
        help="Repeat training images per epoch for fresh random augmentation passes.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, repeat_train=args.repeat_train, seed=args.seed)


if __name__ == "__main__":
    main()
