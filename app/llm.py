from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta
from typing import Any

import requests

from app.schemas import FilterSpec, QueryIntent


class LLMUnavailableError(RuntimeError):
    pass


class OllamaInterpreter:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: int = 30):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def health(self) -> tuple[bool, str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            response.raise_for_status()
            models = [item.get("name") for item in response.json().get("models", [])]
            if self.model in models:
                return True, f"Ollama is reachable and {self.model} is installed."
            return False, f"Ollama is reachable, but {self.model} was not found. Installed models: {models}"
        except requests.RequestException as exc:
            return False, f"Ollama is not reachable at {self.base_url}: {exc}"

    def interpret(self, question: str, snapshot_time: str) -> QueryIntent:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 256},
            "messages": [
                {"role": "system", "content": self._system_prompt(snapshot_time)},
                {"role": "user", "content": question},
            ],
        }
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMUnavailableError(f"Ollama query failed: {exc}") from exc

        content = response.json().get("message", {}).get("content", "")
        data = _loads_json(content)
        intent = _validate_intent(data)
        return _repair_relative_time_intent(intent, question, snapshot_time)

    def _system_prompt(self, snapshot_time: str) -> str:
        snapshot = datetime.fromisoformat(snapshot_time)
        week_start = snapshot - timedelta(days=7)
        month_start = snapshot.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        twelve_hour_cutoff = snapshot - timedelta(hours=12)

        return f"""
You convert natural-language questions about support_tickets.csv into one JSON object.
Return JSON only. Do not include prose, markdown, SQL, Python, or comments.

Dataset columns:
- ticket_id string
- created_at datetime
- category one of Billing, Technical, General
- priority one of Low, Medium, High, Critical
- status one of Open, Resolved, Escalated
- response_time_hrs number
- resolution_time_hrs number or null
- agent_id string
- customer_rating number 1-5 or null
- issue_summary string

Allowed JSON shape:
{{
  "operation": "count" | "list" | "aggregate" | "top" | "bottom" | "anomaly",
  "aggregation": "count" | "average" | "sum" | "min" | "max",
  "metric": "ticket_id" | "response_time_hrs" | "resolution_time_hrs" | "customer_rating" | null,
  "filters": [{{"field": "column_name", "op": "eq|neq|in|gt|gte|lt|lte|contains|is_null|not_null", "value": "... or number or list"}}],
  "group_by": "column_name or null",
  "sort_by": "column_name or null",
  "sort_dir": "asc" | "desc",
  "limit": 1-100
}}

Rules:
- Use only the listed columns and operators.
- For unresolved tickets, filter status with op "neq" value "Resolved".
- The CSV is historical. Treat the latest dataset timestamp as now: {snapshot.isoformat()}.
- For "this week", filter created_at gte {week_start.isoformat()} and lte {snapshot.isoformat()}.
- For "this month", filter created_at gte {month_start.isoformat()} and lte {snapshot.isoformat()}.
- For "not resolved within N hours", filter status neq Resolved and created_at lte snapshot minus N hours when the question asks about age, or resolution_time_hrs gt N when asking resolved duration.
- For anomaly questions, use operation "anomaly", aggregation "count", metric "resolution_time_hrs" or "response_time_hrs", and any requested date filters.
- For "most tickets", use operation "top", aggregation "count", metric "ticket_id", and group_by.
- For "best agent" or "highest rated agent", use operation "top", aggregation "average", metric "customer_rating", and group_by "agent_id".
- For "lowest average rating", use operation "bottom", aggregation "average", metric "customer_rating", and group_by.

Examples:
Question: How many tickets are currently open?
{{"operation":"count","aggregation":"count","metric":"ticket_id","filters":[{{"field":"status","op":"eq","value":"Open"}}],"group_by":null,"sort_by":null,"sort_dir":"desc","limit":10}}

Question: Which agent resolved the most tickets?
{{"operation":"top","aggregation":"count","metric":"ticket_id","filters":[{{"field":"status","op":"eq","value":"Resolved"}}],"group_by":"agent_id","sort_by":null,"sort_dir":"desc","limit":10}}

Question: Which agent resolved the most tickets this month?
{{"operation":"top","aggregation":"count","metric":"ticket_id","filters":[{{"field":"status","op":"eq","value":"Resolved"}},{{"field":"created_at","op":"gte","value":"{month_start.isoformat()}"}},{{"field":"created_at","op":"lte","value":"{snapshot.isoformat()}"}}],"group_by":"agent_id","sort_by":null,"sort_dir":"desc","limit":10}}

Question: Who is the best agent?
{{"operation":"top","aggregation":"average","metric":"customer_rating","filters":[],"group_by":"agent_id","sort_by":null,"sort_dir":"desc","limit":10}}

Question: What is the average customer rating for Technical category tickets?
{{"operation":"aggregate","aggregation":"average","metric":"customer_rating","filters":[{{"field":"category","op":"eq","value":"Technical"}}],"group_by":null,"sort_by":null,"sort_dir":"desc","limit":10}}

Question: Are there any anomalies in resolution times this week?
{{"operation":"anomaly","aggregation":"count","metric":"resolution_time_hrs","filters":[{{"field":"created_at","op":"gte","value":"{week_start.isoformat()}"}},{{"field":"created_at","op":"lte","value":"{snapshot.isoformat()}"}}],"group_by":null,"sort_by":null,"sort_dir":"desc","limit":50}}

Question: Show me all Critical tickets not resolved within 12 hours.
{{"operation":"list","aggregation":"count","metric":"ticket_id","filters":[{{"field":"priority","op":"eq","value":"Critical"}},{{"field":"status","op":"neq","value":"Resolved"}},{{"field":"created_at","op":"lte","value":"{twelve_hour_cutoff.isoformat()}"}}],"group_by":null,"sort_by":"created_at","sort_dir":"asc","limit":50}}
""".strip()

def _repair_relative_time_intent(intent: QueryIntent, question: str, snapshot_time: str) -> QueryIntent:
    text = question.lower()
    match = re.search(r"(\d+)\s*(?:hour|hours|hr|hrs)", text)
    if not match or "within" not in text or ("not resolved" not in text and "unresolved" not in text):
        return intent

    cutoff = datetime.fromisoformat(snapshot_time) - timedelta(hours=int(match.group(1)))
    filters = [
        item
        for item in intent.filters
        if not (item.field == "created_at" and item.op == "lte")
    ]
    if not any(item.field == "status" and item.op == "neq" and str(item.value).lower() == "resolved" for item in filters):
        filters.append(FilterSpec(field="status", op="neq", value="Resolved"))
    filters.append(FilterSpec(field="created_at", op="lte", value=cutoff.isoformat()))

    update = {"filters": filters}
    if hasattr(intent, "model_copy"):
        return intent.model_copy(update=update)
    return intent.copy(update=update)

def _loads_json(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"LLM did not return JSON: {content[:200]}")
        return json.loads(content[start : end + 1])


def _validate_intent(data: dict[str, Any]) -> QueryIntent:
    data = _normalize_intent_data(data)
    if hasattr(QueryIntent, "model_validate"):
        return QueryIntent.model_validate(data)
    return QueryIntent.parse_obj(data)


def _normalize_intent_data(data: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(data)
    normalized["operation"] = normalized.get("operation") or "count"
    normalized["aggregation"] = normalized.get("aggregation") or "count"
    normalized["metric"] = normalized.get("metric") or "ticket_id"
    normalized["filters"] = normalized.get("filters") or []
    normalized["sort_dir"] = normalized.get("sort_dir") or "desc"
    normalized["limit"] = normalized.get("limit") or 10
    for optional_field in ["group_by", "sort_by"]:
        if optional_field not in normalized:
            normalized[optional_field] = None
    return normalized