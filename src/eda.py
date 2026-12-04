"""Step 1: Exploratory Data Analysis (EDA) for the Crop Recommendation dataset.

Run this script after placing your CSV dataset inside the `dataset/` folder:
    python src/eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python src/eda.py` from any working directory
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

# Use a non-interactive backend so plots save cleanly without opening GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    FEATURE_COLUMNS,
    PLOTS_DIR,
    TARGET_COLUMN,
    ensure_project_dirs,
    load_dataset,
)


def print_dataset_summary(df: pd.DataFrame, dataset_path: Path) -> None:
    """Print key statistics and data-quality checks using Pandas and NumPy."""
    print("=" * 60)
    print(f"Dataset loaded: {dataset_path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("=" * 60)

    print("\n--- First 5 Rows ---")
    print(df.head())

    print("\n--- Column Data Types & Missing Values ---")
    summary_df = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_values": df.isnull().sum(),
        }
    )
    print(summary_df)

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\n--- Statistical Summary (Pandas) ---")
    print(df[FEATURE_COLUMNS].describe().round(2))

    print("\n--- Feature Ranges (NumPy) ---")
    for col in FEATURE_COLUMNS:
        values = df[col].dropna().to_numpy()
        print(
            f"{col:<12} | min: {np.min(values):7.2f} | "
            f"mean: {np.mean(values):7.2f} | max: {np.max(values):7.2f}"
        )

    print("\n--- Crop Label Counts ---")
    print(df[TARGET_COLUMN].value_counts())


def save_crop_distribution_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart showing how many samples exist for each crop."""
    crop_counts = df[TARGET_COLUMN].value_counts()
    fig_height = max(5, len(crop_counts) * 0.35)

    plt.figure(figsize=(10, fig_height))
    sns.countplot(
        data=df,
        y=TARGET_COLUMN,
        order=crop_counts.index,
        color="#2e7d32",
    )
    plt.title("Sample Count per Crop", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Samples")
    plt.ylabel("Crop")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_feature_distributions_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Save histograms with density curves for all soil and weather features."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    flat_axes = axes.flatten()

    for idx, col in enumerate(FEATURE_COLUMNS):
        sns.histplot(df[col].dropna(), kde=True, ax=flat_axes[idx], color="#2e7d32")
        flat_axes[idx].set_title(f"{col} Distribution", fontsize=11, fontweight="bold")
        flat_axes[idx].set_xlabel(col)
        flat_axes[idx].set_ylabel("Count")

    # Hide unused subplot slot (7 features in a 2x4 grid)
    for idx in range(len(FEATURE_COLUMNS), len(flat_axes)):
        flat_axes[idx].set_visible(False)

    plt.suptitle("Soil and Weather Feature Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Save a correlation heatmap for numerical input features."""
    corr_matrix = df[FEATURE_COLUMNS].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        square=True,
        linewidths=0.5,
    )
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_eda() -> int:
    """Run Exploratory Data Analysis and generate plots."""
    ensure_project_dirs()
    sns.set_theme(style="whitegrid")

    try:
        df, dataset_path = load_dataset()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[EDA Stopped] {exc}")
        return 1

    print_dataset_summary(df, dataset_path)

    crop_plot = PLOTS_DIR / "crop_distribution.png"
    dist_plot = PLOTS_DIR / "feature_distributions.png"
    corr_plot = PLOTS_DIR / "correlation_heatmap.png"

    save_crop_distribution_plot(df, crop_plot)
    save_feature_distributions_plot(df, dist_plot)
    save_correlation_heatmap(df, corr_plot)

    print("\nSaved EDA plots:")
    print(f" - {crop_plot}")
    print(f" - {dist_plot}")
    print(f" - {corr_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_eda())
