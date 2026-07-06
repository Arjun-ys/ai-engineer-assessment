from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "ticket_id",
    "created_at",
    "category",
    "priority",
    "status",
    "response_time_hrs",
    "resolution_time_hrs",
    "agent_id",
    "customer_rating",
    "issue_summary",
]

COLUMN_ALIASES = {
    "resp_time_hrs": "response_time_hrs",
    "resol_time_hrs": "resolution_time_hrs",
    "cust_rating": "customer_rating",
}


def load_tickets(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Ticket CSV not found: {path}")

    df = pd.read_csv(path)
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)

    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    df = df[REQUIRED_COLUMNS].copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    for column in ["response_time_hrs", "resolution_time_hrs", "customer_rating"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["ticket_id", "category", "priority", "status", "agent_id", "issue_summary"]:
        df[column] = df[column].astype("string").str.strip()

    if df["created_at"].isna().any():
        bad_count = int(df["created_at"].isna().sum())
        raise ValueError(f"CSV contains {bad_count} rows with invalid created_at values")

    return df.sort_values("created_at").reset_index(drop=True)


def snapshot_time(df: pd.DataFrame) -> pd.Timestamp:
    return df["created_at"].max()

