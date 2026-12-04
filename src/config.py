"""Shared configuration, paths, and dataset helper functions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Project directory paths (resolved relative to this file so scripts work from any folder)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
DEFAULT_DATASET_PATH: Path = DATASET_DIR / "Crop_recommendation.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_PATH: Path = MODELS_DIR / "crop_recommendation_model.joblib"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
PLOTS_DIR: Path = PROJECT_ROOT / "plots"

# Expected columns for the standard Crop Recommendation dataset
FEATURE_COLUMNS: List[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]
TARGET_COLUMN: str = "label"

# Human-friendly labels, default ranges, and descriptions for the Streamlit UI
# Format: (display_label, min_val, max_val, default_val, help_text)
FEATURE_INFO: Dict[str, Tuple[str, float, float, float, str]] = {
    "N": (
        "Nitrogen (N)",
        0.0,
        140.0,
        50.0,
        "Ratio of Nitrogen content in soil (kg/ha)",
    ),
    "P": (
        "Phosphorus (P)",
        5.0,
        145.0,
        50.0,
        "Ratio of Phosphorus content in soil (kg/ha)",
    ),
    "K": (
        "Potassium (K)",
        5.0,
        205.0,
        50.0,
        "Ratio of Potassium content in soil (kg/ha)",
    ),
    "temperature": (
        "Temperature (°C)",
        8.0,
        45.0,
        25.0,
        "Average ambient temperature in degrees Celsius",
    ),
    "humidity": (
        "Humidity (%)",
        14.0,
        100.0,
        70.0,
        "Relative humidity in percentage",
    ),
    "ph": (
        "Soil pH",
        3.5,
        9.5,
        6.5,
        "Soil pH value (acidity or alkalinity)",
    ),
    "rainfall": (
        "Rainfall (mm)",
        20.0,
        300.0,
        100.0,
        "Average rainfall in millimeters",
    ),
}


def ensure_project_dirs() -> None:
    """Create dataset, models, and plots directories if they do not exist."""
    for directory in (DATASET_DIR, MODELS_DIR, PLOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def find_dataset_file() -> Optional[Path]:
    """Return the dataset CSV path if available in dataset/, otherwise None."""
    if DEFAULT_DATASET_PATH.is_file():
        return DEFAULT_DATASET_PATH

    if DATASET_DIR.is_dir():
        csv_files = sorted(DATASET_DIR.glob("*.csv"))
        if csv_files:
            return csv_files[0]

    return None


def load_dataset(dataset_path: Optional[Path] = None) -> Tuple[pd.DataFrame, Path]:
    """Load and validate the crop dataset CSV from the dataset folder.

    Raises:
        FileNotFoundError: If no CSV file is present in the dataset folder.
        ValueError: If expected feature or target columns are missing.
    """
    resolved_path = dataset_path or find_dataset_file()
    if resolved_path is None or not resolved_path.is_file():
        raise FileNotFoundError(
            f"No CSV dataset found in '{DATASET_DIR}'.\n"
            f"Please place your dataset (e.g., '{DEFAULT_DATASET_PATH.name}') "
            "inside the 'dataset/' folder first."
        )

    df = pd.read_csv(resolved_path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset '{resolved_path.name}' is missing expected columns: {missing_columns}.\n"
            f"Found columns: {list(df.columns)}\n"
            f"Expected columns: {required_columns}"
        )

    return df, resolved_path
