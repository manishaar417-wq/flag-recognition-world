"""
Model Evaluation Script for the 195-Country World Flag Recognition System.

Measures actual performance on the independent `dataset/test/` folder and saves:
- `results/evaluation_report.txt`  (summary + full per-country Precision/Recall/F1)
- `results/evaluation_metrics.json` (structured metrics for Streamlit UI)
- `results/confusion_matrix.csv`   (full 195 x 195 matrix)
- `results/confusion_matrix.png`   (confusion matrix heatmap)
- `results/accuracy.png` & `results/loss.png` (regenerated if history exists)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import CLASS_NAMES_PATH, IMG_SIZE, TEST_DIR, load_class_names
from src.train import (
    ACCURACY_PNG_PATH,
    HISTORY_PATH,
    LOSS_PNG_PATH,
    MODEL_PATH,
    RESULTS_DIR,
    plot_training_curves,
)

METRICS_PATH = RESULTS_DIR / "evaluation_metrics.json"
REPORT_PATH = RESULTS_DIR / "evaluation_report.txt"
CM_CSV_PATH = RESULTS_DIR / "confusion_matrix.csv"
CM_PNG_PATH = RESULTS_DIR / "confusion_matrix.png"


def load_test_dataset(class_names: list[str], batch_size: int = 32) -> tf.data.Dataset:
    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test directory missing: {TEST_DIR}. Run `python src/data_loader.py` first."
        )
    ds = tf.keras.utils.image_dataset_from_directory(
        str(TEST_DIR),
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )
    return ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))


def save_confusion_matrix_csv(cm: np.ndarray, class_names: list[str], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Actual \\ Predicted"] + class_names)
        for idx, row in enumerate(cm):
            writer.writerow([class_names[idx]] + row.tolist())


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    confused_pairs: list[dict],
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Number of Test Samples")

    tick_step = max(1, len(class_names) // 15)
    ticks = np.arange(0, len(class_names), tick_step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([class_names[i][:12] for i in ticks], rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels([class_names[i][:12] for i in ticks], fontsize=7)
    ax.set_xlabel("Predicted Country")
    ax.set_ylabel("Actual Country")

    subtitle = "Strong diagonal = accurate recognition across all 195 countries"
    if confused_pairs:
        subtitle += f" | Misclassifications: {sum(p['count'] for p in confused_pairs)}"
    ax.set_title(f"Confusion Matrix (195 Countries)\n{subtitle}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python src/train.py` first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names(CLASS_NAMES_PATH)
    num_classes = len(class_names)

    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(str(MODEL_PATH))

    print(f"Loading test dataset from {TEST_DIR}...")
    test_ds = load_test_dataset(class_names)

    y_true_list: list[np.ndarray] = []
    y_probs_list: list[np.ndarray] = []

    for batch_images, batch_labels in test_ds:
        probs = model.predict(batch_images, verbose=0)
        y_true_list.append(batch_labels.numpy())
        y_probs_list.append(probs)

    y_true = np.concatenate(y_true_list, axis=0)
    y_probs = np.concatenate(y_probs_list, axis=0)
    y_pred = np.argmax(y_probs, axis=1)

    test_acc = float(accuracy_score(y_true, y_pred))
    top3_hits = sum(int(y_true[i]) in np.argsort(y_probs[i])[-3:] for i in range(len(y_true)))
    top3_acc = float(top3_hits / len(y_true)) if len(y_true) > 0 else 0.0

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    clf_report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )

    pair_counter: Counter[tuple[str, str]] = Counter()
    for actual_idx, pred_idx in zip(y_true, y_pred):
        if actual_idx != pred_idx:
            pair_counter[(class_names[actual_idx], class_names[pred_idx])] += 1

    confused_pairs = [
        {"actual": actual, "predicted": pred, "count": int(cnt)}
        for (actual, pred), cnt in pair_counter.most_common(20)
    ]

    summary_lines = [
        "================ WORLD FLAG CNN EVALUATION REPORT ================",
        f"Total classes evaluated : {num_classes}",
        f"Total test images       : {len(y_true)}",
        f"Test Accuracy           : {test_acc * 100:.2f}%",
        f"Top-3 Accuracy          : {top3_acc * 100:.2f}%",
        f"Precision (Macro)       : {macro_p * 100:.2f}%",
        f"Recall (Macro)          : {macro_r * 100:.2f}%",
        f"F1-Score (Macro)        : {macro_f1 * 100:.2f}%",
        f"Precision (Weighted)    : {weighted_p * 100:.2f}%",
        f"Recall (Weighted)       : {weighted_r * 100:.2f}%",
        f"F1-Score (Weighted)     : {weighted_f1 * 100:.2f}%",
        f"Misclassifications      : {int(np.sum(y_true != y_pred))} / {len(y_true)}",
        "------------------------------------------------------------------",
        "Most Frequently Confused Country Pairs:",
    ]
    if confused_pairs:
        for item in confused_pairs[:15]:
            summary_lines.append(
                f"  - Actual: {item['actual']:25s} -> Predicted: {item['predicted']:25s} ({item['count']}x)"
            )
    else:
        summary_lines.append("  None on this test set.")
    summary_lines.extend(
        [
            "==================================================================",
            "",
            "Per-Country Classification Report:",
            clf_report,
        ]
    )
    REPORT_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    save_confusion_matrix_csv(cm, class_names, CM_CSV_PATH)
    save_confusion_matrix_plot(cm, class_names, CM_PNG_PATH, confused_pairs)

    if HISTORY_PATH.exists():
        history_dict = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        plot_training_curves(history_dict, ACCURACY_PNG_PATH, LOSS_PNG_PATH)

    metrics_payload = {
        "num_classes": num_classes,
        "num_test_samples": int(len(y_true)),
        "test_accuracy": round(test_acc, 6),
        "top3_accuracy": round(top3_acc, 6),
        "precision_macro": round(float(macro_p), 6),
        "recall_macro": round(float(macro_r), 6),
        "f1_macro": round(float(macro_f1), 6),
        "precision_weighted": round(float(weighted_p), 6),
        "recall_weighted": round(float(weighted_r), 6),
        "f1_weighted": round(float(weighted_f1), 6),
        "total_misclassifications": int(np.sum(y_true != y_pred)),
        "top_confused_pairs": confused_pairs,
        "evaluation_note": (
            "If prepared in FlagCDN canonical mode, test images are seed-isolated "
            "degraded variants of official flat flags (lighting, blur, noise, rotation, "
            "JPEG compression) rather than independent outdoor photographs."
        ),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n".join(summary_lines[:15]))
    print(f"\nSaved evaluation report : {REPORT_PATH}")
    print(f"Saved metrics JSON      : {METRICS_PATH}")
    print(f"Saved confusion CSV     : {CM_CSV_PATH}")
    print(f"Saved confusion plot    : {CM_PNG_PATH}")
    return metrics_payload


if __name__ == "__main__":
    evaluate()
