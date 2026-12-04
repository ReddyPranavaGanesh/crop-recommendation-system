"""Step 2: Train, compare, evaluate, and save Scikit-learn models.

Models compared:
- Decision Tree (no scaling needed)
- Random Forest (no scaling needed)
- K-Nearest Neighbors / KNN (with StandardScaler preprocessing)
- Support Vector Machine / SVM (with StandardScaler preprocessing)

Run after placing your dataset CSV in `dataset/`:
    python src/train_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow running directly as `python src/train_model.py` from any working directory
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib

# Use a non-interactive backend so evaluation plots save cleanly
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PLOTS_DIR,
    TARGET_COLUMN,
    ensure_project_dirs,
    load_dataset,
)

COMPARISON_CSV_PATH = MODELS_DIR / "model_comparison.csv"


def prepare_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Clean missing values and split dataset into features (X) and target (y)."""
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    cleaned_df = df.dropna(subset=required_cols).copy()

    dropped_rows = len(df) - len(cleaned_df)
    if dropped_rows > 0:
        print(f"Dropped {dropped_rows} row(s) with missing values.")

    if cleaned_df.empty:
        raise ValueError("No valid rows remain after removing missing values.")

    X = cleaned_df[FEATURE_COLUMNS].astype(float)
    y = cleaned_df[TARGET_COLUMN].astype(str)
    return X, y


def build_candidate_models() -> Dict[str, Dict[str, Any]]:
    """Define the 4 models and apply StandardScaler where distance/margin scaling matters.

    - Tree models (Decision Tree, Random Forest) split on thresholds, so raw feature
      scales work directly.
    - Distance/margin models (KNN, SVM) are sensitive to feature magnitudes, so
      StandardScaler is placed inside a Pipeline to prevent train/test data leakage.
    """
    return {
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=42),
            "scaling": "None (Tree-based)",
            "slug": "decision_tree",
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(n_estimators=100, random_state=42),
            "scaling": "None (Tree-based)",
            "slug": "random_forest",
        },
        "KNN": {
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
            "scaling": "StandardScaler",
            "slug": "knn",
        },
        "SVM": {
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(kernel="rbf", probability=True, random_state=42)),
                ]
            ),
            "scaling": "StandardScaler",
            "slug": "svm",
        },
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[str, Any, Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Train each model, compute metrics, and select the best-performing model."""
    candidates = build_candidate_models()
    min_class_count = int(y_train.value_counts().min())
    n_splits = min(5, min_class_count)

    results: List[Dict[str, Any]] = []
    predictions_by_model: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, Any] = {}

    best_name = ""
    best_score_key = (-1.0, -1.0, -1.0)

    for name, spec in candidates.items():
        model = spec["estimator"]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        cv_mean: Optional[float] = None
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
            cv_mean = float(np.mean(cv_scores))

        trained_models[name] = model
        predictions_by_model[name] = y_pred

        results.append(
            {
                "name": name,
                "slug": spec["slug"],
                "scaling": spec["scaling"],
                "test_accuracy": round(accuracy, 6),
                "precision_macro": round(precision, 6),
                "recall_macro": round(recall, 6),
                "f1_macro": round(f1, 6),
                "cv_mean_accuracy": round(cv_mean, 6) if cv_mean is not None else None,
            }
        )

        # Select best model by Macro F1-score, then Test Accuracy, then CV Accuracy
        score_key = (
            round(f1, 6),
            round(accuracy, 6),
            round(cv_mean if cv_mean is not None else -1.0, 6),
        )
        if score_key > best_score_key:
            best_score_key = score_key
            best_name = name

    if not best_name:
        raise RuntimeError("No candidate models were evaluated.")

    return best_name, trained_models[best_name], predictions_by_model, results


def format_comparison_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert raw model results into a readable comparison DataFrame (percentages)."""
    rows = []
    for item in results:
        cv_val = item["cv_mean_accuracy"]
        rows.append(
            {
                "Model": item["name"],
                "Scaling": item["scaling"],
                "Accuracy (%)": round(item["test_accuracy"] * 100, 2),
                "Precision (%)": round(item["precision_macro"] * 100, 2),
                "Recall (%)": round(item["recall_macro"] * 100, 2),
                "F1-Score (%)": round(item["f1_macro"] * 100, 2),
                "5-Fold CV Accuracy (%)": round(cv_val * 100, 2) if cv_val is not None else None,
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["F1-Score (%)", "Accuracy (%)"], ascending=False
    ).reset_index(drop=True)


def save_model_comparison_plot(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart comparing Accuracy, Precision, Recall, and F1-Score."""
    metric_cols = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]
    melted_df = comparison_df.melt(
        id_vars="Model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score (%)",
    )

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(
        data=melted_df,
        x="Model",
        y="Score (%)",
        hue="Metric",
        palette="viridis",
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)

    plt.title(
        "Model Evaluation Comparison (80/20 Stratified Split)",
        fontsize=14,
        fontweight="bold",
        pad=32,
    )
    plt.xlabel("Model")
    plt.ylabel("Score (%)")
    plt.ylim(0, 110)
    plt.legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_confusion_matrix_plot(
    y_test: pd.Series,
    y_pred: np.ndarray,
    labels: List[str],
    model_name: str,
    accuracy: float,
    output_path: Path,
) -> None:
    """Save a confusion matrix heatmap for a single model's test predictions."""
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig_size = max(8, len(labels) * 0.52)

    plt.figure(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
    )
    plt.title(
        f"Confusion Matrix — {model_name} (Test Accuracy: {accuracy * 100:.2f}%)",
        fontsize=13,
        fontweight="bold",
    )
    plt.xlabel("Predicted Crop")
    plt.ylabel("Actual Crop")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_feature_importance_plot(
    model: Any,
    feature_names: List[str],
    model_name: str,
    output_path: Path,
) -> bool:
    """Save feature importance bar chart if the selected model exposes feature_importances_."""
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if not hasattr(estimator, "feature_importances_"):
        return False

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": estimator.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=importance_df, x="importance", y="feature", color="#2e7d32")
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=3, fontsize=9)
    plt.title(f"Feature Importance ({model_name})", fontsize=14, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.xlim(0, max(importance_df["importance"]) * 1.15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return True


def compute_feature_ranges(X: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Calculate min, max, mean, and median for each feature using NumPy."""
    ranges: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        values = X[col].to_numpy()
        ranges[col] = {
            "min": round(float(np.min(values)), 2),
            "max": round(float(np.max(values)), 2),
            "mean": round(float(np.mean(values)), 2),
            "median": round(float(np.median(values)), 2),
        }
    return ranges


def train_and_save() -> int:
    """Run the complete training, evaluation, visualization, and model-saving pipeline."""
    ensure_project_dirs()
    sns.set_theme(style="whitegrid")

    try:
        df, dataset_path = load_dataset()
        X, y = prepare_data(df)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[Training Stopped] {exc}")
        return 1

    # 80% training / 20% testing with stratified splitting to preserve crop balance
    stratify_target = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target,
    )

    print("=" * 72)
    print(f"Dataset: '{dataset_path.name}' ({len(X)} samples, {y.nunique()} crops)")
    print(f"Stratified 80/20 Split -> Training: {len(X_train)} | Testing: {len(X_test)}")
    print("=" * 72)

    best_name, best_model, predictions_by_model, results = evaluate_models(
        X_train, X_test, y_train, y_test
    )

    comparison_df = format_comparison_table(results)
    print("\n--- Model Comparison Table (Test Set + 5-Fold Stratified CV) ---")
    print(comparison_df.to_string(index=False))

    # Save comparison table as CSV and comparison bar chart
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
    comparison_plot_path = PLOTS_DIR / "model_comparison.png"
    save_model_comparison_plot(comparison_df, comparison_plot_path)

    # Generate confusion matrix for every evaluated model
    labels = sorted(y.unique().tolist())
    cm_paths: Dict[str, str] = {}
    for item in results:
        model_name = item["name"]
        slug = item["slug"]
        cm_file = PLOTS_DIR / f"confusion_matrix_{slug}.png"
        save_confusion_matrix_plot(
            y_test=y_test,
            y_pred=predictions_by_model[model_name],
            labels=labels,
            model_name=model_name,
            accuracy=item["test_accuracy"],
            output_path=cm_file,
        )
        cm_paths[model_name] = cm_file.name

    best_row = next(r for r in results if r["name"] == best_name)
    best_predictions = predictions_by_model[best_name]

    print("\n" + "=" * 72)
    print(
        f"Selected Best Model: {best_name} | "
        f"Accuracy: {best_row['test_accuracy'] * 100:.2f}% | "
        f"Macro F1: {best_row['f1_macro'] * 100:.2f}%"
    )
    print("=" * 72)
    print(f"\n--- Detailed Classification Report ({best_name}) ---")
    print(classification_report(y_test, best_predictions, zero_division=0))

    fi_path = PLOTS_DIR / "feature_importance.png"
    saved_fi = save_feature_importance_plot(best_model, FEATURE_COLUMNS, best_name, fi_path)

    # Save winning model (including any StandardScaler Pipeline) with Joblib
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "best_model_name": best_name,
        "selection_metric": "Macro F1-Score, then Test Accuracy, then 5-Fold CV Accuracy",
        "test_accuracy": best_row["test_accuracy"],
        "precision_macro": best_row["precision_macro"],
        "recall_macro": best_row["recall_macro"],
        "f1_macro": best_row["f1_macro"],
        "cv_mean_accuracy": best_row["cv_mean_accuracy"],
        "split_ratio": {"train": len(X_train), "test": len(X_test), "stratified": stratify_target is not None},
        "model_comparison": results,
        "confusion_matrix_files": cm_paths,
        "feature_columns": FEATURE_COLUMNS,
        "classes": labels,
        "feature_ranges": compute_feature_ranges(X),
        "dataset_file": dataset_path.name,
        "num_samples": int(len(X)),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Saved artifacts:")
    print(f" - Best model (Joblib): {MODEL_PATH}")
    print(f" - Metadata (JSON):     {METADATA_PATH}")
    print(f" - Comparison table:    {COMPARISON_CSV_PATH}")
    print(f" - Comparison chart:    {comparison_plot_path}")
    for model_name, filename in cm_paths.items():
        print(f" - Confusion matrix ({model_name}): {PLOTS_DIR / filename}")
    if saved_fi:
        print(f" - Feature importance:  {fi_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(train_and_save())
