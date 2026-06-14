"""Download and clean the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PROCESSED,
    DATA_RAW,
    DATA_URL,
    DROP_COLUMNS,
    ID_COLUMNS,
    NUMERIC_FEATURES,
    PROCESSED_FILENAME,
    RAW_FILENAME,
    TARGET,
)


def download_raw(dest_dir: Path | None = None) -> Path:
    dest_dir = dest_dir or DATA_RAW
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / RAW_FILENAME

    if out_path.exists():
        print(f"Raw file already exists: {out_path}")
        return out_path

    print(f"Downloading from {DATA_URL} ...")
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    out_path.write_bytes(response.content)
    print(f"Saved to {out_path}")
    return out_path


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["churn_label"] = df["churn"].map({0: "Retained", 1: "Churned"})

    drop_cols = ID_COLUMNS + DROP_COLUMNS
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    keep = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET, "churn_label"]
    return df[keep]


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_RAW / RAW_FILENAME)
    if not path.exists():
        download_raw(path.parent)
    df = pd.read_csv(path)
    return clean_raw(df)


def save_processed(df: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or (DATA_PROCESSED / PROCESSED_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Processed data saved: {path} ({len(df):,} rows)")
    return path


def load_processed(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_PROCESSED / PROCESSED_FILENAME)
    if path.exists():
        return pd.read_csv(path)
    df = load_raw()
    save_processed(df, path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Telco churn data")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    raw_path = download_raw()
    if args.download_only:
        return

    df = load_raw(raw_path)
    save_processed(df)
    print(f"Churn rate: {df[TARGET].mean():.1%}")
    print(df["churn_label"].value_counts())


if __name__ == "__main__":
    main()
