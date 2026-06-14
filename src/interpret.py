"""Model interpretation — feature importance, SHAP, threshold sensitivity."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, TARGET, TEST_SIZE, rel_path
from src.evaluate import metrics_at_threshold
from src.load_data import load_processed
from src.train import FEATURE_COLS


def _feature_names(model) -> list[str]:
    return list(model.named_steps["preprocess"].get_feature_names_out())


def feature_importance_table(model) -> pd.DataFrame:
    clf = model.named_steps["clf"]
    names = _feature_names(model)
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
        kind = "importance"
    else:
        values = np.abs(clf.coef_[0])
        kind = "abs_coefficient"
    return pd.DataFrame({kind: values, "feature": names}).sort_values(kind, ascending=False)


def plot_feature_importance(model, out_dir: Path, top_n: int = 12) -> Path:
    table = feature_importance_table(model).head(top_n)
    col = [c for c in table.columns if c != "feature"][0]
    plot_data = table.sort_values(col, ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_data["feature"], plot_data[col], color="#4C78A8")
    ax.set_title("Top features — churn model")
    fig.tight_layout()
    path = out_dir / "feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_shap_summary(model, X_sample: pd.DataFrame, out_dir: Path) -> Path:
    preprocess = model.named_steps["preprocess"]
    clf = model.named_steps["clf"]
    X_transformed = preprocess.transform(X_sample)
    feature_names = _feature_names(model)

    if hasattr(clf, "feature_importances_"):
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        explainer = shap.LinearExplainer(clf, X_transformed)
        shap_values = explainer.shap_values(X_transformed)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        show=False,
        max_display=12,
    )
    path = out_dir / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def threshold_sensitivity(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in np.arange(0.1, 0.9, 0.05):
        rows.append(metrics_at_threshold(y_true, y_prob, round(t, 2)))
    return pd.DataFrame(rows)


def plot_threshold_sensitivity(sensitivity_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sensitivity_df["threshold"], sensitivity_df["sensitivity"], marker="o", label="Recall")
    ax.plot(sensitivity_df["threshold"], sensitivity_df["specificity"], marker="s", label="Specificity")
    ax.plot(sensitivity_df["threshold"], sensitivity_df["precision"], marker="^", label="Precision", linestyle="--")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Rate")
    ax.set_title("Threshold sensitivity — retention campaign targeting")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "threshold_sensitivity.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_interpretation(model_path: Path | None = None, out_dir: Path | None = None) -> dict:
    model_path = model_path or (MODELS_DIR / "best_model.joblib")
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}. Run: python -m src.train")

    df = load_processed()
    X = df[FEATURE_COLS]
    y = df[TARGET].values

    X_train, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = joblib.load(model_path)
    y_prob = model.predict_proba(X_test)[:, 1]

    importance_df = feature_importance_table(model)
    sensitivity_df = threshold_sensitivity(y_test, y_prob)

    figures = {
        "feature_importance": rel_path(plot_feature_importance(model, out_dir)),
        "threshold_sensitivity": rel_path(plot_threshold_sensitivity(sensitivity_df, out_dir)),
    }

    shap_sample = X_train.sample(min(500, len(X_train)), random_state=RANDOM_STATE)
    figures["shap_summary"] = rel_path(plot_shap_summary(model, shap_sample, out_dir))

    report = {
        "top_features": importance_df.head(12).to_dict(orient="records"),
        "threshold_sensitivity": sensitivity_df.round(3).to_dict(orient="records"),
        "figures": figures,
    }
    out_path = MODELS_DIR / "interpretation_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Interpretation saved: {out_path}")
    return report


def main() -> None:
    run_interpretation()


if __name__ == "__main__":
    main()
