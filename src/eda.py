"""Exploratory data analysis — churn patterns and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CATEGORICAL_FEATURES, FIGURES_DIR, NUMERIC_FEATURES, TARGET, rel_path
from src.load_data import load_processed


def data_quality_summary(df: pd.DataFrame) -> dict:
    missing = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].isna().sum()
    target_pct = (df[TARGET].value_counts(normalize=True) * 100).round(1).to_dict()
    return {
        "n_customers": int(len(df)),
        "n_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "churn_rate_pct": round(float(df[TARGET].mean() * 100), 2),
        "missing_counts": {k: int(v) for k, v in missing.items() if v > 0},
        "target_pct": {str(k): float(v) for k, v in target_pct.items()},
        "median_tenure_months": float(df["tenure"].median()),
        "median_monthly_charges": float(df["MonthlyCharges"].median()),
        "avg_monthly_charges_churned": float(df.loc[df[TARGET] == 1, "MonthlyCharges"].mean()),
        "avg_monthly_charges_retained": float(df.loc[df[TARGET] == 0, "MonthlyCharges"].mean()),
    }


def plot_churn_balance(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    df["churn_label"].value_counts().plot(kind="bar", ax=ax, color=["#4C78A8", "#E45756"])
    ax.set_title("Customer churn class balance")
    ax.set_ylabel("Customers")
    ax.set_xlabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    path = out_dir / "churn_balance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_churn_by_contract(df: pd.DataFrame, out_dir: Path) -> Path:
    rates = df.groupby("Contract")[TARGET].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    rates.plot(kind="barh", ax=ax, color="#E45756")
    ax.set_title("Churn rate by contract type")
    ax.set_xlabel("Churn rate")
    fig.tight_layout()
    path = out_dir / "churn_by_contract.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_tenure_by_churn(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(
        data=df, x="churn_label", y="tenure",
        hue="churn_label", palette=["#4C78A8", "#E45756"], legend=False, ax=ax,
    )
    ax.set_title("Customer tenure by churn status")
    ax.set_xlabel("")
    ax.set_ylabel("Months")
    fig.tight_layout()
    path = out_dir / "tenure_by_churn.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_charges_by_churn(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(
        data=df, x="churn_label", y="MonthlyCharges",
        hue="churn_label", palette=["#4C78A8", "#E45756"], legend=False, ax=ax,
    )
    ax.set_title("Monthly charges by churn status")
    ax.set_xlabel("")
    ax.set_ylabel("Monthly charges ($)")
    fig.tight_layout()
    path = out_dir / "charges_by_churn.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_churn_by_internet(df: pd.DataFrame, out_dir: Path) -> Path:
    rates = df.groupby("InternetService")[TARGET].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    rates.plot(kind="bar", ax=ax, color="#E45756")
    ax.set_title("Churn rate by internet service")
    ax.set_ylabel("Churn rate")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    path = out_dir / "churn_by_internet.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_eda(df: pd.DataFrame | None = None, out_dir: Path | None = None) -> dict:
    if df is None:
        df = load_processed()
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = data_quality_summary(df)
    figures = {
        "churn_balance": rel_path(plot_churn_balance(df, out_dir)),
        "churn_by_contract": rel_path(plot_churn_by_contract(df, out_dir)),
        "tenure_by_churn": rel_path(plot_tenure_by_churn(df, out_dir)),
        "charges_by_churn": rel_path(plot_charges_by_churn(df, out_dir)),
        "churn_by_internet": rel_path(plot_churn_by_internet(df, out_dir)),
    }

    report = {"summary": summary, "figures": figures}
    report_path = out_dir.parent / "eda_summary.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"EDA complete — {summary['n_customers']:,} customers, churn {summary['churn_rate_pct']}%")
    return report


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
