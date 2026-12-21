"""
WORLD FLAG RECOGNITION SYSTEM
Complete Streamlit Web Application backed by a custom-trained 195-country CNN model.

Navigation Sections:
1. Home                   - Project overview, architecture highlights, and live system status.
2. Flag Recognition       - Upload PNG/JPG/JPEG, preprocess, predict, view top-3 + warning + history.
3. Model Performance      - Actual measured test metrics, accuracy/loss curves, confusion matrix.
4. Supported Countries    - Searchable directory of all 195 supported countries.
5. About Project          - Technical stack, CNN design, and scientific honesty notes.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.countries import UN_OBSERVER_STATES, get_countries
from src.predict import DEFAULT_CONFIDENCE_THRESHOLD, MODEL_PATH, load_model_and_labels, predict_flag
from src.preprocess import CLASS_NAMES_PATH

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIR / "evaluation_metrics.json"
ACCURACY_PNG_PATH = RESULTS_DIR / "accuracy.png"
LOSS_PNG_PATH = RESULTS_DIR / "loss.png"
CM_PNG_PATH = RESULTS_DIR / "confusion_matrix.png"
REPORT_PATH = RESULTS_DIR / "evaluation_report.txt"

st.set_page_config(
    page_title="World Flag Recognition System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-box {
            padding: 1.7rem 2.0rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0b1e2d 0%, #1c3d5a 55%, #2b6777 100%);
            color: #ffffff;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            margin: 0;
            color: #ffffff;
        }
        .hero-sub {
            font-size: 1.02rem;
            margin-top: 0.45rem;
            margin-bottom: 0;
            color: #dbeafe;
        }
        .info-card {
            padding: 1.15rem 1.25rem;
            border-radius: 12px;
            border: 1px solid rgba(43, 103, 119, 0.30);
            background: rgba(43, 103, 119, 0.06);
            height: 100%;
        }
        .pred-card {
            padding: 1.3rem 1.5rem;
            border-radius: 12px;
            border: 1px solid rgba(43, 103, 119, 0.40);
            background: rgba(43, 103, 119, 0.10);
            margin-bottom: 0.9rem;
        }
        .pred-country {
            font-size: 2.0rem;
            font-weight: 800;
            margin: 0.1rem 0 0.25rem 0;
        }
        .pred-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            opacity: 0.78;
            margin: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained CNN model...")
def get_cached_model_and_labels():
    """Cache loaded TensorFlow/Keras model for fast repeated predictions."""
    return load_model_and_labels(MODEL_PATH, CLASS_NAMES_PATH)


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def reset_uploader() -> None:
    """Increment uploader widget key to clear the currently uploaded file."""
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    st.session_state["last_recorded_sig"] = None


def clear_history() -> None:
    st.session_state["prediction_history"] = []
    st.session_state["last_recorded_sig"] = None


def render_banner() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1 class="hero-title">WORLD FLAG RECOGNITION SYSTEM</h1>
            <p class="hero-sub">
                AI-Based Country Flag Identification using a Custom-Trained Deep Learning CNN
                covering all 195 countries (193 UN Member States + Vatican City + Palestine).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home(model_ready: bool, metrics: dict | None) -> None:
    render_banner()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Supported Countries", "195")
    c2.metric("Input Resolution", "128 × 128 RGB")
    c3.metric("Model Status", "Ready" if model_ready else "Not Trained")
    c4.metric(
        "Test Accuracy",
        f"{metrics['test_accuracy'] * 100:.2f}%" if metrics else "Pending",
    )

    st.markdown("### How It Works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Upload a Flag</h4>
                <p>Accepts PNG, JPG, and JPEG images with automatic format and corruption validation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Computer Vision Preprocessing</h4>
                <p>Converts RGBA/grayscale safely to 3-channel RGB, resizes to 128×128, and normalizes pixels to [0, 1].</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Custom CNN Prediction</h4>
                <p>Runs inference on a 195-class Convolutional Neural Network trained from scratch, returning top-3 matches and confidence warnings.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not model_ready:
        st.warning(
            "**Setup Required:** The trained model (`model/world_flag_model.keras`) or class labels "
            "(`model/class_names.json`) are not yet available. Run the following Windows commands in PowerShell:"
        )
        st.code(
            "python src/data_loader.py\n"
            "python src/train.py --epochs 40 --batch-size 32 --repeat-train 4\n"
            "python src/evaluate.py",
            language="powershell",
        )
    else:
        st.success(
            "System is ready! Select **Flag Recognition** from the left sidebar to upload and classify a flag."
        )


def render_recognition(model_ready: bool, confidence_pct: int, show_preprocessed: bool) -> None:
    render_banner()
    st.subheader("Identify a National Flag")

    if not model_ready:
        st.error(
            "Trained model or label file is missing. Run `python src/data_loader.py` and "
            "`python src/train.py` before using live recognition."
        )
        return

    try:
        model, class_names = get_cached_model_and_labels()
    except Exception as exc:
        st.error(f"Error loading CNN model: {exc}")
        return

    uploaded_file = st.file_uploader(
        "Upload a national flag image (PNG, JPG, or JPEG)",
        type=["png", "jpg", "jpeg"],
        key=f"flag_uploader_{st.session_state['uploader_key']}",
    )

    if uploaded_file is None:
        st.info("Upload a clear flag image above to predict its country name and confidence score.")
    else:
        raw_bytes = uploaded_file.getvalue()
        file_sig = f"{uploaded_file.name}:{len(raw_bytes)}"

        with st.spinner("Preprocessing image and running CNN prediction..."):
            try:
                original_preview = Image.open(uploaded_file)
                original_preview.load()
                result = predict_flag(
                    image_source=raw_bytes,
                    model=model,
                    class_names=class_names,
                    top_k=3,
                    confidence_threshold=confidence_pct / 100.0,
                )
            except Exception as exc:
                st.error(f"Invalid or unreadable image: {exc}")
                st.button("Upload Another Flag", on_click=reset_uploader)
                return

        # Record prediction once per uploaded image into session history
        if st.session_state.get("last_recorded_sig") != file_sig:
            st.session_state["prediction_history"].insert(
                0,
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "File": uploaded_file.name,
                    "Predicted Country": result["country"],
                    "Confidence": f"{result['confidence'] * 100:.2f}%",
                    "Status": "Low Confidence" if result["is_low_confidence"] else "Confident",
                },
            )
            st.session_state["last_recorded_sig"] = file_sig

        col_img, col_res = st.columns([1.0, 1.15], gap="large")
        with col_img:
            st.markdown("#### Uploaded Image")
            st.image(
                original_preview,
                caption=f"{uploaded_file.name} ({original_preview.size[0]}×{original_preview.size[1]} px)",
                width="stretch",
            )
            if show_preprocessed:
                st.caption("Preprocessed CNN Input (128×128 RGB)")
                st.image(result["preprocessed_image"], width=220)

        with col_res:
            st.markdown("#### Prediction Result")
            top_country = result["country"]
            top_conf = result["confidence"]

            st.markdown(
                f"""
                <div class="pred-card">
                    <p class="pred-label">Predicted Country</p>
                    <p class="pred-country">{top_country}</p>
                    <p style="margin:0; font-size:1.05rem;">
                        Confidence: <strong>{top_conf * 100:.2f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(top_conf, 0.0), 1.0))

            if result["is_low_confidence"]:
                st.warning(
                    f"**Uncertain Prediction ({top_conf * 100:.2f}% < {confidence_pct}%):** "
                    "The model is not confident this image matches a supported national flag. "
                    "It may be blurry, heavily cropped, an outdoor photo, or not a national flag."
                )
            else:
                st.success("Confident prediction generated by the trained CNN model.")

            st.markdown("#### Top 3 Possible Predictions")
            for rank, item in enumerate(result["top_predictions"], start=1):
                r_col1, r_col2 = st.columns([3, 1])
                r_col1.write(f"**{rank}. {item['country']}**")
                r_col2.write(f"`{item['confidence'] * 100:.2f}%`")
                st.progress(min(max(item["confidence"], 0.0), 1.0))

            st.button("Upload Another Flag", type="primary", on_click=reset_uploader)

    # Session prediction history
    st.divider()
    h_col1, h_col2 = st.columns([4, 1])
    h_col1.markdown("#### Session Prediction History")
    if st.session_state["prediction_history"]:
        h_col2.button("Clear History", on_click=clear_history)
        st.dataframe(
            pd.DataFrame(st.session_state["prediction_history"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No predictions made in this session yet.")


def render_performance(metrics: dict | None) -> None:
    render_banner()
    st.subheader("Model Performance (Actual Measured Results)")

    if metrics is None:
        st.info(
            "No evaluation results found yet in `results/`. "
            "After training completes, run `python src/evaluate.py` to generate actual measured metrics and charts."
        )
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
    m2.metric("Top-3 Accuracy", f"{metrics['top3_accuracy'] * 100:.2f}%")
    m3.metric("Macro F1-Score", f"{metrics['f1_macro'] * 100:.2f}%")
    m4.metric("Test Samples", metrics["num_test_samples"])

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Macro Precision", f"{metrics['precision_macro'] * 100:.2f}%")
    m6.metric("Macro Recall", f"{metrics['recall_macro'] * 100:.2f}%")
    m7.metric("Weighted F1-Score", f"{metrics['f1_weighted'] * 100:.2f}%")
    m8.metric("Misclassifications", metrics["total_misclassifications"])

    st.caption(f"**Evaluation Note:** {metrics.get('evaluation_note', '')}")

    g1, g2 = st.columns(2)
    with g1:
        if ACCURACY_PNG_PATH.exists():
            st.image(str(ACCURACY_PNG_PATH), caption="Training & Validation Accuracy", width="stretch")
    with g2:
        if LOSS_PNG_PATH.exists():
            st.image(str(LOSS_PNG_PATH), caption="Training & Validation Loss", width="stretch")

    if CM_PNG_PATH.exists():
        st.image(str(CM_PNG_PATH), caption="195-Country Confusion Matrix", width="stretch")

    if metrics.get("top_confused_pairs"):
        st.markdown("#### Most Frequently Confused Country Pairs")
        st.dataframe(pd.DataFrame(metrics["top_confused_pairs"]), width="stretch", hide_index=True)

    if REPORT_PATH.exists():
        with st.expander("View Full Text Evaluation Report"):
            st.code(REPORT_PATH.read_text(encoding="utf-8"), language="text")


def render_countries() -> None:
    render_banner()
    st.subheader("Supported Countries (195 Classes)")
    st.write(
        "Includes **193 United Nations member states** plus **Vatican City (Holy See)** and **Palestine**. "
        "Class labels are loaded dynamically from `model/class_names.json`, allowing straightforward future expansion."
    )

    query = st.text_input("Search by country name or ISO code", placeholder="e.g. India, Japan, Brazil, va...")
    countries = get_countries()
    rows = []
    for idx, (code, name) in enumerate(countries.items(), start=1):
        status = "UN Observer State" if code in UN_OBSERVER_STATES else "UN Member State"
        if not query or query.lower() in name.lower() or query.lower() in code.lower():
            rows.append({"#": idx, "Country": name, "ISO Code": code.upper(), "Status": status})

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=500)
    st.caption(f"Showing {len(rows)} of {len(countries)} supported countries.")


def render_about() -> None:
    render_banner()
    st.subheader("About This Project")
    st.markdown(
        """
        **AI-Based World Country Flag Recognition System Using Deep Learning** is a modular,
        end-to-end computer vision academic project built without external image-recognition APIs
        or pretrained flag classifiers.

        #### Technology Stack
        - **Deep Learning:** TensorFlow / Keras (custom 4-block CNN trained from scratch)
        - **Image Processing:** OpenCV, Pillow, NumPy
        - **Evaluation & Visualization:** Scikit-learn, Matplotlib, Pandas
        - **Web Application:** Streamlit

        #### CNN Architecture Highlights
        - Input shape: `128 × 128 × 3` RGB normalized to `[0.0, 1.0]`
        - Training-time **identity-preserving augmentation** (small rotation, shift, zoom, brightness, contrast — **no flips or hue swaps**)
        - 4 Convolutional blocks (`32 → 64 → 128 → 128` filters) with `BatchNormalization`, `ReLU`, and `MaxPooling2D`
        - Preserves a `4 × 4 × 128` spatial feature grid before `Flatten()` so left/right and top/bottom stripe positions remain distinct
        - `Dropout` regularization + `Dense(384)` + `Dense(195, activation="softmax")` (~1.1M parameters)

        #### Dataset Limitation & Transparency
        - The built-in downloader fetches verified, public-domain official flag PNGs from **FlagCDN** (Wikimedia Commons-sourced) for all 195 countries.
        - Because FlagCDN provides **1 canonical flat design per country**, `dataset/validation` and `dataset/test` created from FlagCDN contain **seed-isolated degraded variants** (lighting, blur, noise, rotation, JPEG artifacts) rather than independent outdoor photographs.
        - For true real-world photo splits (70% train / 15% validation / 15% test), supply a multi-image local folder using:
          `python src/data_loader.py --local-dir "C:\\path\\to\\flag_photos"`
        """
    )


def main() -> None:
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "last_recorded_sig" not in st.session_state:
        st.session_state["last_recorded_sig"] = None

    model_ready = MODEL_PATH.exists() and CLASS_NAMES_PATH.exists()
    metrics = load_json_if_exists(METRICS_PATH)

    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to",
            ["Home", "Flag Recognition", "Model Performance", "Supported Countries", "About Project"],
            label_visibility="collapsed",
        )
        st.divider()
        st.subheader("Recognition Settings")
        confidence_pct = st.slider(
            "Low-confidence threshold (%)",
            min_value=20,
            max_value=95,
            value=int(DEFAULT_CONFIDENCE_THRESHOLD * 100),
            step=5,
        )
        show_preprocessed = st.checkbox("Show 128×128 input preview", value=True)

        st.divider()
        if model_ready:
            st.success("Trained CNN Ready")
        else:
            st.warning("Model Not Trained Yet")

    if page == "Home":
        render_home(model_ready, metrics)
    elif page == "Flag Recognition":
        render_recognition(model_ready, confidence_pct, show_preprocessed)
    elif page == "Model Performance":
        render_performance(metrics)
    elif page == "Supported Countries":
        render_countries()
    else:
        render_about()


if __name__ == "__main__":
    main()
