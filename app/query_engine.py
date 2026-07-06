from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from app.data import REQUIRED_COLUMNS
from app.schemas import FilterSpec, QueryIntent

NUMERIC_FIELDS = {"response_time_hrs", "resolution_time_hrs", "customer_rating"}
DATETIME_FIELDS = {"created_at"}
TEXT_FIELDS = {
    "ticket_id",
    "category",
    "priority",
    "status",
    "agent_id",
    "issue_summary",
}
ALLOWED_FIELDS = set(REQUIRED_COLUMNS)

FIELD_ALIASES = {
    "resp_time_hrs": "response_time_hrs",
    "resol_time_hrs": "resolution_time_hrs",
    "cust_rating": "customer_rating",
    "rating": "customer_rating",
    "response_time": "response_time_hrs",
    "resolution_time": "resolution_time_hrs",
    "created": "created_at",
    "agent": "agent_id",
    "priority_level": "priority",
}


@dataclass
class QueryResult:
    answer: str
    summary: dict[str, Any]
    records: list[dict[str, Any]]
    warnings: list[str]


class QueryExecutionError(ValueError):
    pass

class QueryExecutor:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def filter_dataframe(self, filters: list[FilterSpec]) -> pd.DataFrame:
        return self._apply_filters(self.df, filters)

    def execute(self, intent: QueryIntent) -> QueryResult:
        warnings: list[str] = []
        working = self.filter_dataframe(intent.filters)

        if intent.operation == "count":
            value = int(len(working))
            return QueryResult(
                answer=f"{value} tickets match the question.",
                summary={"count": value},
                records=[],
                warnings=warnings,
            )

        if intent.operation == "list":
            records = self._sort_and_limit(working, intent).to_dict(orient="records")
            return QueryResult(
                answer=f"Found {len(working)} matching tickets. Showing {len(records)}.",
                summary={"count": int(len(working)), "shown": len(records)},
                records=_json_records(records),
                warnings=warnings,
            )

        if intent.operation == "aggregate" and not intent.group_by:
            value = self._aggregate_value(working, intent.aggregation, intent.metric)
            label = self._metric_label(intent)
            return QueryResult(
                answer=f"The {intent.aggregation} {label} is {self._format_value(value)}.",
                summary={"aggregation": intent.aggregation, "metric": intent.metric, "value": value},
                records=[],
                warnings=warnings,
            )

        if intent.operation in {"aggregate", "top", "bottom"}:
            group_field = self._field(intent.group_by, required=True)
            grouped = self._grouped_metric(working, group_field, intent.aggregation, intent.metric)
            ascending = intent.operation == "bottom" or intent.sort_dir == "asc"
            if intent.operation == "top":
                ascending = False
            grouped = grouped.sort_values("value", ascending=ascending).head(intent.limit)
            records = grouped.to_dict(orient="records")
            if records:
                best = records[0]
                direction = "lowest" if ascending else "highest"
                answer = f"{best[group_field]} has the {direction} {self._metric_label(intent)}: {self._format_value(best['value'])}."
            else:
                answer = "No matching tickets were found."
            return QueryResult(
                answer=answer,
                summary={
                    "aggregation": intent.aggregation,
                    "metric": intent.metric,
                    "group_by": group_field,
                    "count": len(records),
                },
                records=_json_records(records),
                warnings=warnings,
            )

        raise QueryExecutionError(f"Unsupported query intent: {intent.operation}")

    def _apply_filters(self, df: pd.DataFrame, filters: list[FilterSpec]) -> pd.DataFrame:
        working = df.copy()
        for spec in filters:
            field = self._field(spec.field, required=True)
            series = working[field]
            value = self._coerce_value(field, spec.value)

            if spec.op == "eq":
                mask = self._eq(series, value)
            elif spec.op == "neq":
                mask = ~self._eq(series, value)
            elif spec.op == "in":
                values = value if isinstance(value, list) else [value]
                mask = pd.Series(False, index=working.index)
                for item in values:
                    mask = mask | self._eq(series, self._coerce_value(field, item))
            elif spec.op == "gt":
                mask = series > value
            elif spec.op == "gte":
                mask = series >= value
            elif spec.op == "lt":
                mask = series < value
            elif spec.op == "lte":
                mask = series <= value
            elif spec.op == "contains":
                mask = series.astype("string").str.contains(str(value), case=False, na=False)
            elif spec.op == "is_null":
                mask = series.isna()
            elif spec.op == "not_null":
                mask = series.notna()
            else:
                raise QueryExecutionError(f"Unsupported filter operator: {spec.op}")

            working = working[mask]
        return working

    def _sort_and_limit(self, df: pd.DataFrame, intent: QueryIntent) -> pd.DataFrame:
        sort_by = self._field(intent.sort_by, required=False)
        result = df
        if sort_by:
            result = result.sort_values(sort_by, ascending=intent.sort_dir == "asc")
        return result.head(intent.limit)

    def _aggregate_value(self, df: pd.DataFrame, aggregation: str, metric: str | None) -> Any:
        if aggregation == "count":
            return int(len(df))
        metric_field = self._field(metric, required=True)
        if metric_field not in NUMERIC_FIELDS:
            raise QueryExecutionError(f"Aggregation '{aggregation}' requires a numeric metric, got {metric_field}")
        series = df[metric_field].dropna()
        if series.empty:
            return None
        if aggregation == "average":
            return float(series.mean())
        if aggregation == "sum":
            return float(series.sum())
        if aggregation == "min":
            return float(series.min())
        if aggregation == "max":
            return float(series.max())
        raise QueryExecutionError(f"Unsupported aggregation: {aggregation}")

    def _grouped_metric(self, df: pd.DataFrame, group_field: str, aggregation: str, metric: str | None) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=[group_field, "value"])
        if aggregation == "count":
            result = df.groupby(group_field, dropna=False).size().reset_index(name="value")
        else:
            metric_field = self._field(metric, required=True)
            if metric_field not in NUMERIC_FIELDS:
                raise QueryExecutionError(f"Aggregation '{aggregation}' requires a numeric metric, got {metric_field}")
            grouped = df.groupby(group_field, dropna=False)[metric_field]
            if aggregation == "average":
                result = grouped.mean().reset_index(name="value")
            elif aggregation == "sum":
                result = grouped.sum().reset_index(name="value")
            elif aggregation == "min":
                result = grouped.min().reset_index(name="value")
            elif aggregation == "max":
                result = grouped.max().reset_index(name="value")
            else:
                raise QueryExecutionError(f"Unsupported aggregation: {aggregation}")
        return result.dropna(subset=["value"])

    def _field(self, field: str | None, required: bool) -> str | None:
        if not field:
            if required:
                raise QueryExecutionError("A required field was not provided")
            return None
        normalized = FIELD_ALIASES.get(field, field)
        if normalized not in ALLOWED_FIELDS:
            raise QueryExecutionError(f"Field '{field}' is not allowed")
        return normalized

    def _coerce_value(self, field: str, value: Any) -> Any:
        if field in DATETIME_FIELDS:
            return pd.to_datetime(value)
        if field in NUMERIC_FIELDS and value is not None:
            return float(value)
        return value

    def _eq(self, series: pd.Series, value: Any) -> pd.Series:
        if series.name in TEXT_FIELDS:
            return series.astype("string").str.lower() == str(value).lower()
        return series == value

    def _metric_label(self, intent: QueryIntent) -> str:
        if intent.aggregation == "count":
            return "ticket count"
        return intent.metric or "value"

    def _format_value(self, value: Any) -> str:
        if value is None or pd.isna(value):
            return "not available"
        if isinstance(value, float):
            return f"{value:.2f}".rstrip("0").rstrip(".")
        return str(value)


def _json_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    for record in records:
        clean_record: dict[str, Any] = {}
        for key, value in record.items():
            if pd.isna(value):
                clean_record[key] = None
            elif isinstance(value, pd.Timestamp):
                clean_record[key] = value.isoformat()
            else:
                clean_record[key] = value
        clean.append(clean_record)
    return clean

