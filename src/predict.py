"""Step 3 helper: Load the pre-trained model, validate inputs, and predict crops."""

from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow running directly as `python src/predict.py` from any working directory
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURE_COLUMNS, FEATURE_INFO, METADATA_PATH, MODEL_PATH

# Physical and agronomic validity limits used for hard input validation
PHYSICAL_LIMITS: Dict[str, Tuple[float, float]] = {
    "N": (0.0, 500.0),
    "P": (0.0, 500.0),
    "K": (0.0, 500.0),
    "temperature": (-20.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 1000.0),
}


def load_trained_artifacts() -> Tuple[Any, Dict[str, Any]]:
    """Load the saved Scikit-learn model and metadata JSON without retraining.

    Raises:
        FileNotFoundError: If model or metadata files do not exist yet.
        RuntimeError: If saved artifacts are corrupted or unreadable.
    """
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Pre-trained model files were not found in 'models/'. "
            "Run `python src/train_model.py` first to train and save the model."
        )

    try:
        model = joblib.load(MODEL_PATH)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load trained model from '{MODEL_PATH.name}': {exc}. "
            "Re-run `python src/train_model.py` to regenerate it."
        ) from exc

    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not read model metadata from '{METADATA_PATH.name}': {exc}. "
            "Re-run `python src/train_model.py` to regenerate it."
        ) from exc

    if not hasattr(model, "predict"):
        raise RuntimeError("Loaded artifact does not appear to be a valid Scikit-learn model.")

    return model, metadata


def validate_features(
    features: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, float], List[str]]:
    """Validate input feature values and return cleaned floats plus range warnings.

    Raises:
        ValueError: If any required value is missing, non-numeric, NaN/Inf, or
            violates physical limits.
    """
    feature_columns: List[str] = (
        metadata.get("feature_columns", FEATURE_COLUMNS) if metadata else FEATURE_COLUMNS
    )
    feature_ranges: Dict[str, Dict[str, float]] = (
        metadata.get("feature_ranges", {}) if metadata else {}
    )

    errors: List[str] = []
    warnings: List[str] = []
    cleaned: Dict[str, float] = {}

    for col in feature_columns:
        label = FEATURE_INFO.get(col, (col,))[0]
        if col not in features or features[col] is None:
            errors.append(f"{label} (`{col}`) is missing.")
            continue

        try:
            numeric_val = float(features[col])
        except (TypeError, ValueError):
            errors.append(f"{label} (`{col}`) must be a valid number.")
            continue

        if not math.isfinite(numeric_val):
            errors.append(f"{label} (`{col}`) must be a finite number.")
            continue

        min_limit, max_limit = PHYSICAL_LIMITS.get(col, (-1e9, 1e9))
        if numeric_val < min_limit or numeric_val > max_limit:
            errors.append(
                f"{label} must be between {min_limit:g} and {max_limit:g} (got {numeric_val:g})."
            )
            continue

        cleaned[col] = numeric_val

        # Advisory warning if input falls outside observed dataset training bounds
        stats = feature_ranges.get(col)
        if stats:
            train_min = float(stats["min"])
            train_max = float(stats["max"])
            if numeric_val < train_min or numeric_val > train_max:
                warnings.append(
                    f"{label} ({numeric_val:g}) is outside the dataset's training range "
                    f"({train_min:g}–{train_max:g}); confidence may be less reliable."
                )

    if errors:
        raise ValueError("Invalid input values:\n- " + "\n- ".join(errors))

    return cleaned, warnings


def supports_meaningful_probabilities(model: Any) -> Tuple[bool, Optional[str]]:
    """Check whether the model produces meaningful multi-class probabilities."""
    if not (hasattr(model, "predict_proba") and hasattr(model, "classes_")):
        return False, "This model does not support probability estimates."

    final_estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if isinstance(final_estimator, DecisionTreeClassifier):
        return (
            False,
            "A single unpruned Decision Tree outputs hard leaf splits (0% or 100%) "
            "rather than calibrated probabilities, so ranked probabilities are hidden.",
        )

    return True, None


def recommend_crop(
    features: Dict[str, Any],
    model: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Validate inputs and predict the best crop (plus top-k crops when supported)."""
    if model is None or metadata is None:
        model, metadata = load_trained_artifacts()

    cleaned_features, warnings = validate_features(features, metadata=metadata)
    feature_columns: List[str] = metadata.get("feature_columns", FEATURE_COLUMNS)

    # Preserve exact training column order as a DataFrame
    row = [[cleaned_features[col] for col in feature_columns]]
    input_df = pd.DataFrame(row, columns=feature_columns)

    predicted_crop = str(model.predict(input_df)[0])
    supports_probs, prob_note = supports_meaningful_probabilities(model)

    confidence: Optional[float] = None
    top_recommendations: List[Dict[str, Any]] = []

    if supports_probs:
        probabilities = model.predict_proba(input_df)[0]
        class_list = [str(c) for c in model.classes_]
        if predicted_crop in class_list:
            confidence = float(probabilities[class_list.index(predicted_crop)])

        top_indices = np.argsort(probabilities)[::-1][:top_k]
        for idx in top_indices:
            top_recommendations.append(
                {
                    "crop": class_list[idx],
                    "confidence": float(probabilities[idx]),
                }
            )

    return {
        "recommended_crop": predicted_crop,
        "supports_probabilities": supports_probs,
        "probability_note": prob_note,
        "confidence": confidence,
        "top_recommendations": top_recommendations,
        "warnings": warnings,
    }


if __name__ == "__main__":
    sample_input = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }

    try:
        prediction = recommend_crop(sample_input)
        print("Sample Input:", sample_input)
        print(f"Recommended Crop: {prediction['recommended_crop']}")
        if prediction["supports_probabilities"]:
            print("Top Recommendations:")
            for item in prediction["top_recommendations"]:
                print(f" - {item['crop']}: {item['confidence'] * 100:.2f}%")
        elif prediction["probability_note"]:
            print("Note:", prediction["probability_note"])
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[Prediction Unavailable] {exc}")
