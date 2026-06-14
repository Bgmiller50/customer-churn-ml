"""Train churn classifiers with leakage-safe preprocessing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from src.load_data import load_processed

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def make_models() -> dict[str, Pipeline]:
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_select(df: pd.DataFrame) -> tuple[Pipeline, str, dict]:
    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    results: dict[str, dict] = {}
    best_name = ""
    best_auc = -1.0
    best_model: Pipeline | None = None

    for name, pipeline in make_models().items():
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1
        )
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, proba))
        results[name] = {
            "roc_auc": auc,
            "cv_roc_auc_mean": float(cv_scores.mean()),
            "cv_roc_auc_std": float(cv_scores.std()),
        }
        print(
            f"{name}: test ROC-AUC = {auc:.3f} | "
            f"CV = {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})"
        )
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = pipeline

    assert best_model is not None
    meta = {
        "best_model": best_name,
        "best_roc_auc": best_auc,
        "cv_roc_auc_mean": results[best_name]["cv_roc_auc_mean"],
        "cv_roc_auc_std": results[best_name]["cv_roc_auc_std"],
        "model_comparison": results,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
        "feature_columns": FEATURE_COLS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }
    return best_model, best_name, meta


def save_artifacts(
    model: Pipeline, model_name: str, meta: dict, out_dir: Path | None = None
) -> None:
    out_dir = out_dir or MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "best_model.joblib")
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model ({model_name}) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    model_path = MODELS_DIR / "best_model.joblib"
    if model_path.exists() and not args.retrain:
        print(f"Model exists at {model_path}. Use --retrain to overwrite.")
        return

    df = load_processed()
    model, name, meta = train_and_select(df)
    save_artifacts(model, name, meta)


if __name__ == "__main__":
    main()
