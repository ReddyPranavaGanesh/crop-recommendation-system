# ==========================================
# PROJECT: AI-Based Smart Crop Recommendation System
# ==========================================

# TEAM MEMBERS:
# 1.Nitya M -2026EC0 
# 2.Radhika Rajput -2026EC0060 
# 3.Reddy Pranava Ganesh -2026EC0178
# 4.Prabhjot singh -2026EC0059 

# ==========================================

"""Step 4: Modern, agriculture-themed Streamlit app for AI Crop Recommendation.

Loads the pre-trained model from `models/` without retraining and provides:
- Validated inputs for N, P, K, temperature, humidity, soil pH, and rainfall
- Predicted crop, model confidence, and top 3 crop matches (when supported)
- Beginner-friendly parameter explanations and model/EDA visual insights

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.config import (
    FEATURE_COLUMNS,
    FEATURE_INFO,
    METADATA_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    find_dataset_file,
)
from src.predict import PHYSICAL_LIMITS, load_trained_artifacts, recommend_crop

st.set_page_config(
    page_title="AI Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Detailed agronomy explanations shown in the Parameter Guide tab
PARAMETER_GUIDES: Dict[str, Dict[str, str]] = {
    "N": {
        "title": "Nitrogen (N)",
        "unit": "kg/ha ratio",
        "role": "Essential for leafy vegetative growth, chlorophyll production, and plant vigor.",
        "impact": "Leafy cereals like rice, maize, and cotton typically need higher nitrogen than legumes.",
    },
    "P": {
        "title": "Phosphorus (P)",
        "unit": "kg/ha ratio",
        "role": "Supports strong root development, energy transfer, flowering, and seed formation.",
        "impact": "Fruit crops like apples and grapes or pulses like chickpeas often prefer higher phosphorus.",
    },
    "K": {
        "title": "Potassium (K)",
        "unit": "kg/ha ratio",
        "role": "Regulates water uptake, disease resistance, and fruit or grain quality.",
        "impact": "Fruit crops such as grapes and apples show noticeably higher potassium requirements.",
    },
    "ph": {
        "title": "Soil pH",
        "unit": "0–14 scale",
        "role": "Controls how easily plant roots absorb soil nutrients (7.0 is neutral).",
        "impact": "Most crops thrive near neutral pH (5.5–7.5), while extreme acidity or alkalinity limits growth.",
    },
    "temperature": {
        "title": "Temperature",
        "unit": "°C",
        "role": "Drives germination, photosynthesis speed, and flowering cycles.",
        "impact": "Cool-season vs. tropical crops (e.g., apple vs. coconut or papaya) separate sharply by temperature.",
    },
    "humidity": {
        "title": "Relative Humidity",
        "unit": "%",
        "role": "Indicates moisture in the air, affecting transpiration and water stress.",
        "impact": "Arid-tolerant pulses (chickpea, kidneybeans) thrive at low humidity; tropical crops prefer high humidity.",
    },
    "rainfall": {
        "title": "Rainfall",
        "unit": "mm",
        "role": "Measures water availability across the growing season.",
        "impact": "Water-intensive crops like rice and jute require heavy rainfall, unlike drought-hardy beans or melons.",
    },
}


def inject_custom_css() -> None:
    """Apply a clean, responsive agriculture-inspired theme compatible with light/dark mode."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1180px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 58%, #43a047 100%);
            color: #ffffff;
            padding: 1.4rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 18px rgba(27, 94, 32, 0.18);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.98rem;
            color: rgba(255, 255, 255, 0.92);
        }
        .crop-result-card {
            background: rgba(46, 125, 50, 0.12);
            border: 1px solid rgba(46, 125, 50, 0.35);
            border-left: 6px solid #2e7d32;
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .crop-result-kicker {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #2e7d32;
            margin-bottom: 0.25rem;
        }
        .crop-result-name {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
        }
        .param-card {
            background: rgba(46, 125, 50, 0.06);
            border: 1px solid rgba(46, 125, 50, 0.24);
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.85rem;
            height: 100%;
        }
        .param-card h4 {
            margin: 0 0 0.35rem 0;
            color: #2e7d32;
        }
        .stFormSubmitButton > button[kind="primary"] {
            background-color: #2e7d32;
            border-color: #2e7d32;
        }
        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #1b5e20;
            border-color: #1b5e20;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_cached_model_artifacts(model_mtime: float, metadata_mtime: float) -> Tuple[Any, Dict[str, Any]]:
    """Load and cache the pre-trained model and metadata without retraining."""
    _ = (model_mtime, metadata_mtime)
    return load_trained_artifacts()


def get_default_feature_values(metadata: Dict[str, Any]) -> Dict[str, float]:
    """Return sensible initial values using dataset medians from model metadata."""
    feature_ranges: Dict[str, Dict[str, float]] = metadata.get("feature_ranges", {})
    defaults: Dict[str, float] = {}
    for col in metadata.get("feature_columns", FEATURE_COLUMNS):
        fallback = FEATURE_INFO.get(col, (col, 0.0, 100.0, 50.0, ""))[3]
        defaults[col] = float(round(feature_ranges.get(col, {}).get("median", fallback), 2))
    return defaults


def initialize_input_state(metadata: Dict[str, Any]) -> None:
    """Initialize Streamlit session state defaults once so presets/resets stay clean."""
    defaults = get_default_feature_values(metadata)
    for col, val in defaults.items():
        st.session_state.setdefault(f"input_{col}", val)


def apply_input_values(values: Dict[str, float]) -> None:
    """Populate widget session state keys with a chosen preset or default values."""
    for col, val in values.items():
        st.session_state[f"input_{col}"] = float(val)


def render_hero_banner(metadata: Optional[Dict[str, Any]]) -> None:
    """Render the agriculture-themed header banner."""
    if metadata is not None:
        model_name = html.escape(str(metadata.get("best_model_name", "Pre-trained Model")))
        acc_pct = float(metadata.get("test_accuracy", 0.0)) * 100
        num_crops = len(metadata.get("classes", []))
        subtitle = (
            f"Using pre-trained <strong>{model_name}</strong> "
            f"({acc_pct:.2f}% test accuracy across {num_crops} crops) — loaded directly without retraining."
        )
    else:
        subtitle = "Enter soil nutrients and climate conditions to discover the most suitable crop to cultivate."

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>🌾 AI Crop Recommendation System</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    dataset_path: Optional[Path],
    metadata: Optional[Dict[str, Any]],
    load_error: Optional[str],
) -> None:
    """Render model status, dataset status, and quick-reference agronomy notes."""
    st.sidebar.header("🌿 System Status")

    if dataset_path is not None:
        st.sidebar.success(f"Dataset available: `{dataset_path.name}`")
    else:
        st.sidebar.warning("No CSV dataset found in `dataset/`.")

    if metadata is not None:
        model_name = metadata.get("best_model_name", "Unknown")
        accuracy_pct = float(metadata.get("test_accuracy", 0.0)) * 100
        f1_pct = float(metadata.get("f1_macro", 0.0)) * 100
        st.sidebar.success(
            f"Pre-trained model loaded: **{model_name}**\n\n"
            f"- Test Accuracy: `{accuracy_pct:.2f}%`\n"
            f"- Macro F1-Score: `{f1_pct:.2f}%`\n"
            f"- Crop Classes: `{len(metadata.get('classes', []))}`"
        )
    elif load_error:
        st.sidebar.error("Could not load pre-trained model.")
    else:
        st.sidebar.warning("No trained model found in `models/`.")

    st.sidebar.markdown("---")
    st.sidebar.subheader("📌 How Predictions Work")
    st.sidebar.write(
        "The web app loads the saved Scikit-learn model from `models/` at startup—it never retrains in the browser."
    )
    st.sidebar.caption("Need to retrain after updating data? Run `python src/train_model.py` in your terminal.")


def render_missing_model_screen(dataset_path: Optional[Path], load_error: Optional[str]) -> None:
    """Display clear recovery instructions when no pre-trained model is available."""
    if load_error:
        st.error(load_error)
    else:
        st.warning(
            "No pre-trained model was found in `models/`. Train the model first, then refresh this page."
        )

    dataset_step = "✅ Found" if dataset_path is not None else "⏳ Missing"
    st.markdown(
        f"""### Setup Checklist
1. **Dataset ({dataset_step}):** Ensure your CSV file (e.g. `Crop_recommendation.csv`) is inside `dataset/`.
2. **Train & Save Model:** Run `python src/train_model.py` to evaluate models and save `models/crop_recommendation_model.joblib`.
3. **Reload App:** Refresh this browser tab to load the saved model automatically."""
    )


def render_preset_controls(metadata: Dict[str, Any]) -> None:
    """Provide one-click sample buttons so beginners can test realistic conditions."""
    st.markdown("**Quick Fill:**")
    btn_col1, btn_col2, btn_col3 = st.columns(3)

    if btn_col1.button("↺ Medians", width="stretch", help="Reset inputs to dataset medians"):
        apply_input_values(get_default_feature_values(metadata))
        st.session_state.pop("last_prediction", None)
        st.session_state.pop("last_inputs", None)

    if btn_col2.button("🌾 Wet", width="stretch", help="Load a high-rainfall sample (Row 1)"):
        apply_input_values(
            {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "temperature": 20.88,
                "humidity": 82.0,
                "ph": 6.5,
                "rainfall": 202.94,
            }
        )
        st.session_state.pop("last_prediction", None)
        st.session_state.pop("last_inputs", None)

    if btn_col3.button("💧 Dry", width="stretch", help="Load a low-humidity, moderate-rainfall sample"):
        apply_input_values(
            {
                "N": 40.0,
                "P": 72.0,
                "K": 77.0,
                "temperature": 17.02,
                "humidity": 16.99,
                "ph": 7.49,
                "rainfall": 88.55,
            }
        )
        st.session_state.pop("last_prediction", None)
        st.session_state.pop("last_inputs", None)


def render_input_field(
    col_name: str,
    feature_ranges: Dict[str, Dict[str, float]],
) -> float:
    """Render one validated numeric input field with unit label and dataset range hint."""
    label, _, _, _, help_text = FEATURE_INFO.get(col_name, (col_name, 0.0, 500.0, 50.0, ""))
    min_limit, max_limit = PHYSICAL_LIMITS.get(col_name, (0.0, 1000.0))
    step = 0.1 if col_name in {"temperature", "humidity", "ph", "rainfall"} else 1.0

    val = st.number_input(
        label=label,
        min_value=float(min_limit),
        max_value=float(max_limit),
        step=step,
        key=f"input_{col_name}",
        help=help_text,
    )

    stats = feature_ranges.get(col_name)
    if stats:
        st.caption(f"Dataset range: {stats['min']:g}–{stats['max']:g} (median: {stats['median']:g})")

    return float(val)


def build_input_form(metadata: Dict[str, Any]) -> Tuple[bool, Dict[str, float]]:
    """Render soil and weather inputs inside a form with a Recommend Crop submit button."""
    feature_ranges: Dict[str, Dict[str, float]] = metadata.get("feature_ranges", {})
    feature_columns: List[str] = metadata.get("feature_columns", FEATURE_COLUMNS)
    user_inputs: Dict[str, float] = {}

    render_preset_controls(metadata)

    with st.form("crop_prediction_form"):
        st.markdown("#### 🧪 Soil Nutrients & pH")
        soil_cols = st.columns(2)
        soil_features = [c for c in ("N", "P", "K", "ph") if c in feature_columns]
        for idx, col_name in enumerate(soil_features):
            with soil_cols[idx % 2]:
                user_inputs[col_name] = render_input_field(col_name, feature_ranges)

        st.markdown("#### 🌦️ Climate & Weather")
        climate_cols = st.columns(2)
        climate_features = [c for c in feature_columns if c not in soil_features]
        for idx, col_name in enumerate(climate_features):
            with climate_cols[idx % 2]:
                user_inputs[col_name] = render_input_field(col_name, feature_ranges)

        submitted = st.form_submit_button("🌱 Recommend Crop", type="primary", width="stretch")

    return submitted, user_inputs


def render_prediction_results(result: Dict[str, Any], submitted_inputs: Dict[str, float]) -> None:
    """Render the recommended crop card, confidence, top-3 predictions, and warnings."""
    for warning_msg in result.get("warnings", []):
        st.warning(warning_msg)

    best_crop = str(result["recommended_crop"]).title()
    supports_probs = bool(result.get("supports_probabilities", False))
    confidence = result.get("confidence")

    confidence_line = (
        f"Model confidence: <strong>{confidence * 100:.2f}%</strong>"
        if supports_probs and confidence is not None
        else "Predicted using the saved classification model"
    )

    st.markdown(
        f"""
        <div class="crop-result-card">
            <div class="crop-result-kicker">Best Recommended Crop</div>
            <div class="crop-result-name">🌱 {html.escape(best_crop)}</div>
            <div>{confidence_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if supports_probs and result.get("top_recommendations"):
        st.markdown("#### Top 3 Crop Predictions")
        top_items = result["top_recommendations"]
        top_df = pd.DataFrame(
            [
                {
                    "#": idx + 1,
                    "Crop": str(item["crop"]).title(),
                    "Confidence": f"{float(item['confidence']) * 100:.2f}%",
                }
                for idx, item in enumerate(top_items)
            ]
        )
        st.dataframe(
            top_df,
            hide_index=True,
            width="stretch",
            column_config={
                "#": st.column_config.NumberColumn("#", width="small"),
                "Crop": st.column_config.TextColumn("Crop", width="medium"),
                "Confidence": st.column_config.TextColumn("Score", width="small"),
            },
        )

        for item in top_items:
            pct = float(item["confidence"]) * 100
            st.write(f"**{str(item['crop']).title()}** — {pct:.2f}%")
            st.progress(min(max(float(item["confidence"]), 0.0), 1.0))

        st.caption(
            "Confidence scores come from the model's predicted class probabilities (`predict_proba`)."
        )
    elif result.get("probability_note"):
        st.info(result["probability_note"])

    with st.expander("View Submitted Soil & Weather Summary"):
        summary_rows = [
            {
                "Parameter": FEATURE_INFO.get(col, (col,))[0],
                "Value": val,
            }
            for col, val in submitted_inputs.items()
        ]
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")


def render_predictor_tab(model: Any, metadata: Dict[str, Any]) -> None:
    """Render the responsive two-column Crop Predictor interface."""
    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        st.subheader("Soil & Weather Inputs")
        submitted, user_inputs = build_input_form(metadata)

    if submitted:
        try:
            prediction = recommend_crop(user_inputs, model=model, metadata=metadata, top_k=3)
            st.session_state["last_prediction"] = prediction
            st.session_state["last_inputs"] = user_inputs
            st.session_state.pop("last_error", None)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            st.session_state["last_error"] = str(exc)
            st.session_state.pop("last_prediction", None)
        except Exception as exc:
            st.session_state["last_error"] = f"Unexpected prediction error: {exc}"
            st.session_state.pop("last_prediction", None)

    with right_col:
        st.subheader("Recommendation Result")
        if st.session_state.get("last_error"):
            st.error(st.session_state["last_error"])
        elif st.session_state.get("last_prediction"):
            render_prediction_results(
                st.session_state["last_prediction"],
                st.session_state.get("last_inputs", user_inputs),
            )
        else:
            st.info(
                "Enter your soil nutrients and weather measurements on the left, "
                "then click **🌱 Recommend Crop** to view the top recommendation."
            )


def render_parameter_guide_tab(metadata: Dict[str, Any]) -> None:
    """Render clear, beginner-friendly explanations of all 7 input parameters."""
    st.subheader("Understanding Soil & Climate Parameters")
    st.write(
        "Each crop thrives within specific nutrient, pH, and climate conditions. "
        "Below is what each input means and the range seen in the training dataset."
    )

    feature_ranges: Dict[str, Dict[str, float]] = metadata.get("feature_ranges", {})
    ordered_cols = metadata.get("feature_columns", FEATURE_COLUMNS)

    cols = st.columns(2, gap="medium")
    for idx, col_name in enumerate(ordered_cols):
        guide = PARAMETER_GUIDES.get(col_name)
        if not guide:
            continue
        stats = feature_ranges.get(col_name)
        range_text = (
            f"<strong>Dataset range:</strong> {stats['min']:g}–{stats['max']:g} "
            f"(median {stats['median']:g})"
            if stats
            else ""
        )
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="param-card">
                    <h4>{html.escape(guide['title'])} <small>({html.escape(guide['unit'])})</small></h4>
                    <p><strong>What it does:</strong> {html.escape(guide['role'])}</p>
                    <p><strong>Crop impact:</strong> {html.escape(guide['impact'])}</p>
                    <p style="margin-bottom:0;">{range_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_insights_tab(metadata: Dict[str, Any]) -> None:
    """Display pre-trained model comparison table and saved EDA/evaluation charts."""
    st.subheader("Model Performance Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Model", str(metadata.get("best_model_name", "N/A")))
    col2.metric("Test Accuracy", f"{float(metadata.get('test_accuracy', 0.0)) * 100:.2f}%")
    col3.metric("Macro F1-Score", f"{float(metadata.get('f1_macro', 0.0)) * 100:.2f}%")
    col4.metric("Total Samples", str(metadata.get("num_samples", "N/A")))

    comparison = metadata.get("model_comparison", [])
    if comparison:
        comp_df = pd.DataFrame(comparison)
        for pct_col in ("test_accuracy", "precision_macro", "recall_macro", "f1_macro"):
            if pct_col in comp_df.columns:
                comp_df[pct_col] = (comp_df[pct_col] * 100).round(2)
        if "cv_mean_accuracy" in comp_df.columns:
            comp_df["cv_mean_accuracy"] = comp_df["cv_mean_accuracy"].apply(
                lambda val: round(val * 100, 2) if pd.notnull(val) else None
            )
        comp_df = comp_df.drop(columns=["slug"], errors="ignore").rename(
            columns={
                "name": "Model",
                "scaling": "Scaling",
                "test_accuracy": "Accuracy (%)",
                "precision_macro": "Precision (%)",
                "recall_macro": "Recall (%)",
                "f1_macro": "F1-Score (%)",
                "cv_mean_accuracy": "5-Fold CV Accuracy (%)",
            }
        )
        st.dataframe(comp_df, hide_index=True, width="stretch")

    st.markdown("---")
    st.subheader("Evaluation & Dataset Charts")
    plot_files = [
        ("Model Evaluation Comparison", PLOTS_DIR / "model_comparison.png"),
        ("Feature Importance", PLOTS_DIR / "feature_importance.png"),
        ("Crop Category Distribution", PLOTS_DIR / "crop_distribution.png"),
        ("Feature Distributions", PLOTS_DIR / "feature_distributions.png"),
        ("Feature Correlation Heatmap", PLOTS_DIR / "correlation_heatmap.png"),
    ]
    for model_name, filename in metadata.get("confusion_matrix_files", {}).items():
        plot_files.append((f"Confusion Matrix — {model_name}", PLOTS_DIR / filename))

    available_plots = [(title, path) for title, path in plot_files if path.is_file()]
    if not available_plots:
        st.info("No saved charts found in `plots/`. Run `python src/eda.py` and `python src/train_model.py`.")
        return

    for title, path in available_plots:
        st.markdown(f"**{title}**")
        st.image(str(path), width="stretch")


def main() -> None:
    """Main Streamlit application entry point (loads saved model without retraining)."""
    inject_custom_css()

    dataset_path = find_dataset_file()
    model: Any = None
    metadata: Optional[Dict[str, Any]] = None
    load_error: Optional[str] = None

    if MODEL_PATH.is_file() and METADATA_PATH.is_file():
        try:
            model, metadata = get_cached_model_artifacts(
                MODEL_PATH.stat().st_mtime,
                METADATA_PATH.stat().st_mtime,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            load_error = str(exc)
        except Exception as exc:
            load_error = f"Unexpected error loading saved model: {exc}"

    render_hero_banner(metadata)
    render_sidebar(dataset_path, metadata, load_error)

    if model is None or metadata is None:
        render_missing_model_screen(dataset_path, load_error)
        return

    initialize_input_state(metadata)

    tab_predict, tab_guide, tab_insights = st.tabs(
        ["🌱 Crop Predictor", "📖 Input Parameter Guide", "📊 Model & Data Insights"]
    )
    with tab_predict:
        render_predictor_tab(model, metadata)
    with tab_guide:
        render_parameter_guide_tab(metadata)
    with tab_insights:
        render_insights_tab(metadata)


if __name__ == "__main__":
    main()
