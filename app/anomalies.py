from __future__ import annotations

from typing import Any

import pandas as pd


ANOMALY_METRICS = {
    "resolution_time_hrs": (
        "long_resolution_time",
        "Resolved tickets with unusually long resolution times.",
    ),
    "response_time_hrs": (
        "slow_first_response",
        "Tickets with unusually slow first response times.",
    ),
}


DISPLAY_COLUMNS = [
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


def detect_anomalies(df: pd.DataFrame, snapshot: pd.Timestamp) -> list[dict[str, Any]]:
    return [
        _unresolved_priority(df, snapshot),
        iqr_anomaly_group(df, "resolution_time_hrs"),
        iqr_anomaly_group(df, "response_time_hrs"),
    ]


def iqr_anomaly_group(df: pd.DataFrame, field: str) -> dict[str, Any]:
    if field not in ANOMALY_METRICS:
        raise ValueError(f"Unsupported anomaly metric: {field}")
    anomaly_type, description = ANOMALY_METRICS[field]
    return _iqr_group(df, field=field, anomaly_type=anomaly_type, description=description)


def _unresolved_priority(df: pd.DataFrame, snapshot: pd.Timestamp) -> dict[str, Any]:
    age_hours = (snapshot - df["created_at"]).dt.total_seconds() / 3600
    mask = (
        df["priority"].str.lower().isin(["high", "critical"])
        & ~df["status"].str.lower().eq("resolved")
        & (age_hours > 24)
    )
    records = df.loc[mask].assign(age_hours=age_hours[mask]).sort_values("age_hours", ascending=False)
    return {
        "type": "unresolved_high_priority_over_24h",
        "description": "High or Critical unresolved tickets older than 24 hours, measured from the latest timestamp in the CSV.",
        "threshold": {"age_hours": 24, "snapshot_time": snapshot.isoformat()},
        "count": int(len(records)),
        "tickets": _records(records, extra_columns=["age_hours"]),
    }


def _iqr_group(df: pd.DataFrame, field: str, anomaly_type: str, description: str) -> dict[str, Any]:
    series = df[field].dropna()
    if series.empty:
        threshold = None
        records = df.iloc[0:0]
    else:
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        threshold = q3 + 1.5 * iqr
        records = df[df[field] > threshold].sort_values(field, ascending=False)
    return {
        "type": anomaly_type,
        "description": description,
        "threshold": {"method": "q3 + 1.5 * IQR", "value": threshold},
        "count": int(len(records)),
        "tickets": _records(records),
    }


def _records(df: pd.DataFrame, extra_columns: list[str] | None = None) -> list[dict[str, Any]]:
    columns = DISPLAY_COLUMNS + (extra_columns or [])
    output = []
    for record in df[columns].head(100).to_dict(orient="records"):
        clean = {}
        for key, value in record.items():
            if pd.isna(value):
                clean[key] = None
            elif isinstance(value, pd.Timestamp):
                clean[key] = value.isoformat()
            elif isinstance(value, float):
                clean[key] = round(value, 2)
            else:
                clean[key] = value
        output.append(clean)
    return output
