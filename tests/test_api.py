from fastapi.testclient import TestClient

from app import main
from app.llm import LLMUnavailableError
from app.schemas import FilterSpec, QueryIntent


client = TestClient(main.app)


def test_ui_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "AI Support Ticket Assistant" in response.text
    assert "Are there any anomalies in resolution times this week?" in response.text


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(main.LLM, "health", lambda: (True, "mock ready"))

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["data_loaded"] is True
    assert payload["row_count"] == 500
    assert payload["llm_model"] == "qwen2.5:1.5b"


def test_anomalies_endpoint():
    response = client.get("/anomalies")

    assert response.status_code == 200
    payload = response.json()
    assert payload["group_count"] >= 1
    assert payload["anomalies"][0]["count"] >= 1


def test_query_endpoint_with_mocked_llm(monkeypatch):
    monkeypatch.setattr(
        main.LLM,
        "interpret",
        lambda question, snapshot: QueryIntent(
            operation="count",
            aggregation="count",
            metric="ticket_id",
            filters=[FilterSpec(field="status", op="eq", value="Open")],
        ),
    )

    response = client.post("/query", json={"question": "How many tickets are currently open?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["count"] == 111
    assert payload["intent"]["filters"][0]["field"] == "status"


def test_query_endpoint_supports_anomaly_intent(monkeypatch):
    monkeypatch.setattr(
        main.LLM,
        "interpret",
        lambda question, snapshot: QueryIntent(
            operation="anomaly",
            aggregation="count",
            metric="resolution_time_hrs",
            filters=[
                FilterSpec(field="created_at", op="gte", value="2024-03-23T18:06:00"),
                FilterSpec(field="created_at", op="lte", value="2024-03-30T18:06:00"),
            ],
            limit=50,
        ),
    )

    response = client.post("/query", json={"question": "Are there any anomalies in resolution times this week?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"]["operation"] == "anomaly"
    assert payload["summary"]["count"] == 3
    assert payload["records"][0]["ticket_id"] == "TKT-108"


def test_query_endpoint_falls_back_when_llm_unavailable(monkeypatch):
    def raise_unavailable(question, snapshot):
        raise LLMUnavailableError("mock unavailable")

    monkeypatch.setattr(main.LLM, "interpret", raise_unavailable)

    response = client.post("/query", json={"question": "How many tickets are currently open?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["count"] == 111
    assert payload["warnings"]
    assert "fallback" in payload["warnings"][0].lower()


def test_query_endpoint_fallback_supports_anomaly_question(monkeypatch):
    def raise_unavailable(question, snapshot):
        raise LLMUnavailableError("mock unavailable")

    monkeypatch.setattr(main.LLM, "interpret", raise_unavailable)

    response = client.post("/query", json={"question": "Are there any anomalies in resolution times this week?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"]["operation"] == "anomaly"
    assert payload["summary"]["count"] == 3
    assert payload["warnings"]