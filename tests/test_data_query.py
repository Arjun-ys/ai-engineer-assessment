from pathlib import Path

import pandas as pd

from app.anomalies import detect_anomalies, iqr_anomaly_group
from app.data import load_tickets, snapshot_time
from app.fallback import fallback_intent
from app.query_engine import QueryExecutor
from app.schemas import FilterSpec, QueryIntent


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "support_tickets.csv"


def test_load_tickets_coerces_schema():
    df = load_tickets(CSV_PATH)

    assert len(df) == 500
    assert pd.api.types.is_datetime64_any_dtype(df["created_at"])
    assert pd.api.types.is_numeric_dtype(df["response_time_hrs"])
    assert pd.api.types.is_numeric_dtype(df["resolution_time_hrs"])
    assert pd.api.types.is_numeric_dtype(df["customer_rating"])


def test_count_open_tickets():
    df = load_tickets(CSV_PATH)
    result = QueryExecutor(df).execute(
        QueryIntent(
            operation="count",
            aggregation="count",
            metric="ticket_id",
            filters=[FilterSpec(field="status", op="eq", value="Open")],
        )
    )

    assert result.summary["count"] == int((df["status"].str.lower() == "open").sum())
    assert result.summary["count"] == 111


def test_average_technical_customer_rating():
    df = load_tickets(CSV_PATH)
    result = QueryExecutor(df).execute(
        QueryIntent(
            operation="aggregate",
            aggregation="average",
            metric="customer_rating",
            filters=[FilterSpec(field="category", op="eq", value="Technical")],
        )
    )

    expected = df.loc[df["category"].str.lower() == "technical", "customer_rating"].mean()
    assert result.summary["value"] == expected
    assert round(result.summary["value"], 2) == 3.74


def test_agent_with_most_resolved_tickets():
    df = load_tickets(CSV_PATH)
    result = QueryExecutor(df).execute(
        QueryIntent(
            operation="top",
            aggregation="count",
            metric="ticket_id",
            filters=[FilterSpec(field="status", op="eq", value="Resolved")],
            group_by="agent_id",
            limit=3,
        )
    )

    assert result.records[0]["value"] == 37
    assert {result.records[0]["agent_id"], result.records[1]["agent_id"]} == {"AGT-09", "AGT-12"}


def test_agent_with_most_resolved_tickets_this_month_fallback():
    df = load_tickets(CSV_PATH)
    intent = fallback_intent("Which agent resolved the most tickets this month?", snapshot_time(df))
    result = QueryExecutor(df).execute(intent)

    assert intent.operation == "top"
    assert intent.group_by == "agent_id"
    assert any(item.field == "status" and item.value == "Resolved" for item in intent.filters)
    assert any(item.field == "created_at" and item.op == "gte" for item in intent.filters)
    assert result.records[0] == {"agent_id": "AGT-01", "value": 16}


def test_fallback_best_agent_uses_customer_rating():
    df = load_tickets(CSV_PATH)
    intent = fallback_intent("Who is the best agent?", snapshot_time(df))
    result = QueryExecutor(df).execute(intent)
    expected = df.groupby("agent_id")["customer_rating"].mean().sort_values(ascending=False)

    assert intent.operation == "top"
    assert intent.aggregation == "average"
    assert intent.metric == "customer_rating"
    assert intent.group_by == "agent_id"
    assert result.records[0]["agent_id"] == expected.index[0]
    assert result.records[0]["value"] == expected.iloc[0]


def test_critical_unresolved_older_than_12_hours():
    df = load_tickets(CSV_PATH)
    cutoff = snapshot_time(df) - pd.Timedelta(hours=12)
    result = QueryExecutor(df).execute(
        QueryIntent(
            operation="list",
            aggregation="count",
            metric="ticket_id",
            filters=[
                FilterSpec(field="priority", op="eq", value="Critical"),
                FilterSpec(field="status", op="neq", value="Resolved"),
                FilterSpec(field="created_at", op="lte", value=cutoff.isoformat()),
            ],
            sort_by="created_at",
            sort_dir="asc",
            limit=100,
        )
    )

    assert result.summary["count"] == 31
    assert all(record["priority"] == "Critical" for record in result.records)
    assert all(record["status"] != "Resolved" for record in result.records)


def test_resolution_time_anomalies_this_week():
    df = load_tickets(CSV_PATH)
    snapshot = snapshot_time(df)
    intent = fallback_intent("Are there any anomalies in resolution times this week?", snapshot)
    filtered = QueryExecutor(df).filter_dataframe(intent.filters)
    group = iqr_anomaly_group(filtered, "resolution_time_hrs")

    assert intent.operation == "anomaly"
    assert intent.metric == "resolution_time_hrs"
    assert len(filtered) == 55
    assert group["count"] == 3
    assert round(group["threshold"]["value"], 2) == 80.45
    assert group["tickets"][0]["ticket_id"] == "TKT-108"


def test_anomaly_detection_returns_expected_groups():
    df = load_tickets(CSV_PATH)
    groups = detect_anomalies(df, snapshot_time(df))
    group_types = {group["type"] for group in groups}

    assert "unresolved_high_priority_over_24h" in group_types
    assert "long_resolution_time" in group_types
    assert "slow_first_response" in group_types
    assert all(group["count"] >= 0 for group in groups)
    assert next(group for group in groups if group["type"] == "unresolved_high_priority_over_24h")["count"] > 0