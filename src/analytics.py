"""SQL analytics — segment-level churn and revenue metrics."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from src.config import REPORTS_DIR, SQL_DIR, rel_path
from src.load_data import load_processed

SQL_FILES = [
    "01_churn_by_contract.sql",
    "02_churn_by_tenure.sql",
    "03_churn_by_payment.sql",
]


def run_query(con: duckdb.DuckDBPyConnection, sql_path: Path) -> pd.DataFrame:
    return con.execute(sql_path.read_text()).fetchdf()


def run_analytics(df: pd.DataFrame | None = None, sql_dir: Path | None = None) -> dict:
    if df is None:
        df = load_processed()
    sql_dir = sql_dir or SQL_DIR

    con = duckdb.connect()
    con.register("customers", df)

    results: dict[str, list] = {}
    for filename in SQL_FILES:
        result_df = run_query(con, sql_dir / filename)
        results[filename] = result_df.to_dict(orient="records")
        print(f"{filename}: {len(result_df)} rows")

    con.close()
    report = {"queries": results}
    out_path = REPORTS_DIR / "sql_analytics.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"SQL analytics saved: {rel_path(out_path)}")
    return report


def main() -> None:
    run_analytics()


if __name__ == "__main__":
    main()
