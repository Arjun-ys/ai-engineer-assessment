from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


AllowedOperation = Literal["count", "list", "aggregate", "top", "bottom", "anomaly"]
AllowedAggregation = Literal["count", "average", "sum", "min", "max"]
AllowedOperator = Literal[
    "eq",
    "neq",
    "in",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
    "is_null",
    "not_null",
]
SortDirection = Literal["asc", "desc"]


class FilterSpec(BaseModel):
    field: str
    op: AllowedOperator = "eq"
    value: Any = None


class QueryIntent(BaseModel):
    operation: AllowedOperation
    aggregation: AllowedAggregation = "count"
    metric: Optional[str] = None
    filters: list[FilterSpec] = Field(default_factory=list)
    group_by: Optional[str] = None
    sort_by: Optional[str] = None
    sort_dir: SortDirection = "desc"
    limit: int = Field(default=10, ge=1, le=100)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class QueryResponse(BaseModel):
    question: str
    answer: str
    intent: QueryIntent
    summary: dict[str, Any]
    records: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    data_loaded: bool
    row_count: int
    snapshot_time: Optional[str]
    llm_ready: bool
    llm_model: str
    message: str

