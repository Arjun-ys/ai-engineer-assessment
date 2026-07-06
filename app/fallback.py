from __future__ import annotations

import re

import pandas as pd

from app.schemas import FilterSpec, QueryIntent


def fallback_intent(question: str, snapshot_time: pd.Timestamp) -> QueryIntent:
    """Small deterministic backup for demo continuity when the local LLM cannot load."""
    text = question.strip().lower()

    if "anomal" in text:
        metric = "response_time_hrs" if "response" in text or "first response" in text else "resolution_time_hrs"
        return QueryIntent(
            operation="anomaly",
            aggregation="count",
            metric=metric,
            filters=_date_window_filters(text, snapshot_time),
            limit=50,
        )

    if "average" in text and "rating" in text:
        filters = _common_filters(text, snapshot_time)
        category = _category(text)
        if category and not any(item.field == "category" for item in filters):
            filters.append(FilterSpec(field="category", op="eq", value=category))
        return QueryIntent(
            operation="aggregate",
            aggregation="average",
            metric="customer_rating",
            filters=filters,
        )

    if "agent" in text and (
        "best" in text
        or "top rated" in text
        or "highest rated" in text
        or ("highest" in text and "rating" in text)
    ):
        return QueryIntent(
            operation="top",
            aggregation="average",
            metric="customer_rating",
            filters=_date_window_filters(text, snapshot_time),
            group_by="agent_id",
            limit=10,
        )

    if "agent" in text and ("fastest" in text or "quickest" in text):
        return QueryIntent(
            operation="bottom",
            aggregation="average",
            metric="response_time_hrs",
            filters=_date_window_filters(text, snapshot_time),
            group_by="agent_id",
            limit=10,
        )

    if ("most" in text or "highest" in text) and "agent" in text:
        return QueryIntent(
            operation="top",
            aggregation="count",
            metric="ticket_id",
            filters=_common_filters(text, snapshot_time),
            group_by="agent_id",
            limit=10,
        )

    if ("lowest" in text or "worst" in text) and "agent" in text and "rating" in text:
        return QueryIntent(
            operation="bottom",
            aggregation="average",
            metric="customer_rating",
            filters=_date_window_filters(text, snapshot_time),
            group_by="agent_id",
            limit=10,
        )

    if "show" in text or "list" in text or ("tickets" in text and "within" in text):
        filters = _common_filters(text, snapshot_time)
        hours = _hours(text)
        if "not resolved" in text or "unresolved" in text:
            filters.append(FilterSpec(field="status", op="neq", value="Resolved"))
        if hours is not None and ("within" in text or "older" in text):
            cutoff = snapshot_time - pd.Timedelta(hours=hours)
            filters.append(FilterSpec(field="created_at", op="lte", value=cutoff.isoformat()))
        return QueryIntent(
            operation="list",
            aggregation="count",
            metric="ticket_id",
            filters=filters,
            sort_by="created_at",
            sort_dir="asc",
            limit=50,
        )

    filters = _common_filters(text, snapshot_time)
    return QueryIntent(
        operation="count",
        aggregation="count",
        metric="ticket_id",
        filters=filters,
    )


def _common_filters(text: str, snapshot_time: pd.Timestamp) -> list[FilterSpec]:
    filters: list[FilterSpec] = []
    status = _status(text)
    priority = _priority(text)
    category = _category(text)
    agent = _agent(text)

    if status:
        filters.append(FilterSpec(field="status", op="eq", value=status))
    if priority:
        filters.append(FilterSpec(field="priority", op="eq", value=priority))
    if category:
        filters.append(FilterSpec(field="category", op="eq", value=category))
    if agent:
        filters.append(FilterSpec(field="agent_id", op="eq", value=agent))
    filters.extend(_date_window_filters(text, snapshot_time))
    return filters


def _date_window_filters(text: str, snapshot_time: pd.Timestamp) -> list[FilterSpec]:
    if "this week" in text:
        start = snapshot_time - pd.Timedelta(days=7)
    elif "this month" in text:
        start = snapshot_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        return []
    return [
        FilterSpec(field="created_at", op="gte", value=start.isoformat()),
        FilterSpec(field="created_at", op="lte", value=snapshot_time.isoformat()),
    ]


def _status(text: str) -> str | None:
    if "open" in text:
        return "Open"
    if "resolved" in text and "not resolved" not in text and "unresolved" not in text:
        return "Resolved"
    if "escalated" in text:
        return "Escalated"
    return None


def _priority(text: str) -> str | None:
    for priority in ["critical", "high", "medium", "low"]:
        if priority in text:
            return priority.title()
    return None


def _category(text: str) -> str | None:
    for category in ["technical", "billing", "general"]:
        if category in text:
            return category.title()
    return None


def _agent(text: str) -> str | None:
    match = re.search(r"agt[-\s]?(\d{2})", text)
    if not match:
        return None
    return f"AGT-{match.group(1)}"


def _hours(text: str) -> int | None:
    match = re.search(r"(\d+)\s*(?:hour|hours|hr|hrs)", text)
    if not match:
        return None
    return int(match.group(1))