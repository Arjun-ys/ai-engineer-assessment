from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.anomalies import detect_anomalies, iqr_anomaly_group
from app.data import load_tickets, snapshot_time
from app.fallback import fallback_intent
from app.llm import LLMUnavailableError, OllamaInterpreter
from app.query_engine import QueryExecutionError, QueryExecutor, QueryResult
from app.schemas import HealthResponse, QueryRequest, QueryResponse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = PROJECT_ROOT / "support_tickets.csv"

CSV_PATH = Path(os.getenv("TICKETS_CSV", DEFAULT_CSV_PATH))
TICKETS_DF = load_tickets(CSV_PATH)
SNAPSHOT_TIME = snapshot_time(TICKETS_DF)
EXECUTOR = QueryExecutor(TICKETS_DF)
LLM = OllamaInterpreter()

app = FastAPI(
    title="AI Support Ticket Assistant",
    version="1.0.0",
    description="LLM-assisted analytics over a customer support ticket CSV.",
)


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return UI_HTML


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    llm_ready, message = LLM.health()
    return HealthResponse(
        status="ok" if llm_ready else "degraded",
        data_loaded=True,
        row_count=len(TICKETS_DF),
        snapshot_time=SNAPSHOT_TIME.isoformat(),
        llm_ready=llm_ready,
        llm_model=LLM.model,
        message=message,
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    warnings: list[str] = []

    try:
        intent = LLM.interpret(request.question, SNAPSHOT_TIME.isoformat())
        result = _execute_intent(intent)
    except (LLMUnavailableError, ValueError, QueryExecutionError) as exc:
        intent = fallback_intent(request.question, SNAPSHOT_TIME)
        warnings.append(f"LLM intent failed or unavailable: {exc}. Used deterministic fallback interpreter.")
        try:
            result = _execute_intent(intent)
        except QueryExecutionError as fallback_exc:
            raise HTTPException(status_code=400, detail=str(fallback_exc)) from fallback_exc

    return QueryResponse(
        question=request.question,
        answer=result.answer,
        intent=intent,
        summary=result.summary,
        records=result.records,
        warnings=warnings + result.warnings,
    )

def _execute_intent(intent) -> QueryResult:
    if intent.operation == "anomaly":
        return _execute_anomaly_intent(intent)
    return EXECUTOR.execute(intent)


def _execute_anomaly_intent(intent) -> QueryResult:
    metric = intent.metric or "resolution_time_hrs"
    if metric not in {"resolution_time_hrs", "response_time_hrs"}:
        raise QueryExecutionError(f"Unsupported anomaly metric: {metric}")

    filtered = EXECUTOR.filter_dataframe(intent.filters)
    group = iqr_anomaly_group(filtered, metric)
    label = "resolution-time" if metric == "resolution_time_hrs" else "first-response"
    count = group["count"]
    records = group["tickets"][: intent.limit]
    answer = f"Found {count} {label} anomalies in the selected window."
    summary = {
        "anomaly_type": group["type"],
        "metric": metric,
        "count": count,
        "shown": len(records),
        "threshold": group["threshold"],
    }
    return QueryResult(answer=answer, summary=summary, records=records, warnings=[])

@app.get("/anomalies")
def anomalies() -> dict[str, object]:
    groups = detect_anomalies(TICKETS_DF, SNAPSHOT_TIME)
    return {
        "snapshot_time": SNAPSHOT_TIME.isoformat(),
        "group_count": len(groups),
        "anomalies": groups,
    }


UI_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI Support Ticket Assistant</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f4ef;
      --panel: #ffffff;
      --ink: #202124;
      --muted: #5f6368;
      --line: #d8d6ce;
      --accent: #0b6e69;
      --accent-2: #b7410e;
      --soft: #e7f2ef;
      --warn: #fff2d5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    header {
      padding: 28px clamp(18px, 4vw, 56px) 18px;
      border-bottom: 1px solid var(--line);
      background: #fbfaf7;
    }
    h1 {
      margin: 0 0 8px;
      font-size: clamp(26px, 4vw, 42px);
      line-height: 1.05;
      letter-spacing: 0;
    }
    .subtle { color: var(--muted); }
    main {
      display: grid;
      grid-template-columns: minmax(0, 1.05fr) minmax(320px, .95fr);
      gap: 18px;
      padding: 22px clamp(18px, 4vw, 56px) 42px;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 1px 2px rgba(32, 33, 36, .05);
    }
    h2 {
      margin: 0 0 14px;
      font-size: 18px;
      letter-spacing: 0;
    }
    label {
      display: block;
      margin-bottom: 8px;
      font-weight: 650;
    }
    textarea {
      width: 100%;
      min-height: 112px;
      resize: vertical;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      font: inherit;
      line-height: 1.45;
    }
    button {
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: white;
      padding: 10px 14px;
      font-weight: 700;
      cursor: pointer;
      margin-top: 10px;
    }
    button.secondary {
      background: #334155;
      margin-left: 8px;
    }
    button:disabled { opacity: .6; cursor: wait; }
    .answer {
      margin-top: 14px;
      padding: 14px;
      border-radius: 8px;
      background: var(--soft);
      min-height: 52px;
      line-height: 1.5;
    }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 10px;
      border-radius: 999px;
      background: var(--soft);
      font-size: 14px;
      font-weight: 650;
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--accent);
    }
    .dot.bad { background: var(--accent-2); }
    .examples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .chip {
      border: 1px solid var(--line);
      background: #fbfaf7;
      color: var(--ink);
      padding: 7px 9px;
      border-radius: 999px;
      font-size: 13px;
      cursor: pointer;
    }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      background: #111827;
      color: #f9fafb;
      border-radius: 8px;
      padding: 12px;
      overflow: auto;
      max-height: 360px;
      font-size: 13px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 9px 7px;
      text-align: left;
      vertical-align: top;
    }
    th { color: var(--muted); font-size: 12px; text-transform: uppercase; }
    .warn {
      background: var(--warn);
      border: 1px solid #edd49a;
      border-radius: 8px;
      padding: 10px;
      margin-top: 12px;
      color: #6b4c00;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>AI Support Ticket Assistant</h1>
    <div class="subtle">Natural-language support analytics with local Ollama interpretation and deterministic pandas execution.</div>
  </header>
  <main>
    <section>
      <h2>Ask The Dataset</h2>
      <div id="health" class="status"><span class="dot"></span><span>Checking health...</span></div>
      <form id="query-form">
        <label for="question">Question</label>
        <textarea id="question">How many tickets are currently open?</textarea>
        <button id="ask" type="submit">Ask</button>
        <button class="secondary" id="load-anomalies" type="button">Load Anomalies</button>
      </form>
      <div class="examples">
        <span class="chip">How many tickets are currently open?</span>
        <span class="chip">Which agent resolved the most tickets this month?</span>
        <span class="chip">Show me all Critical tickets not resolved within 12 hours.</span>
        <span class="chip">What is the average customer rating for Technical category tickets?</span>
        <span class="chip">Are there any anomalies in resolution times this week?</span>
      </div>
      <div id="answer" class="answer">Results will appear here.</div>
      <h2 style="margin-top:18px;">Records</h2>
      <div id="records"></div>
    </section>
    <section>
      <h2>Interpreted Query / Anomalies</h2>
      <pre id="debug">{}</pre>
    </section>
  </main>
  <script>
    const healthEl = document.querySelector("#health");
    const answerEl = document.querySelector("#answer");
    const debugEl = document.querySelector("#debug");
    const recordsEl = document.querySelector("#records");
    const questionEl = document.querySelector("#question");
    const askButton = document.querySelector("#ask");

    function renderRecords(records) {
      if (!records || records.length === 0) {
        recordsEl.innerHTML = "<p class='subtle'>No rows to display.</p>";
        return;
      }
      const columns = Object.keys(records[0]).slice(0, 8);
      recordsEl.innerHTML = `<table><thead><tr>${columns.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
        records.map(row => `<tr>${columns.map(c => `<td>${row[c] ?? ""}</td>`).join("")}</tr>`).join("") +
        "</tbody></table>";
    }

    async function checkHealth() {
      const response = await fetch("/health");
      const data = await response.json();
      const dot = healthEl.querySelector(".dot");
      dot.classList.toggle("bad", !data.llm_ready);
      healthEl.querySelector("span:last-child").textContent = `${data.status.toUpperCase()} · ${data.row_count} rows · ${data.llm_model}`;
      if (!data.llm_ready) {
        answerEl.innerHTML = `<div class="warn">${data.message}</div>`;
      }
    }

    document.querySelector("#query-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      askButton.disabled = true;
      answerEl.textContent = "Thinking...";
      recordsEl.innerHTML = "";
      try {
        const response = await fetch("/query", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({question: questionEl.value})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Query failed");
        answerEl.textContent = data.answer;
        debugEl.textContent = JSON.stringify({intent: data.intent, summary: data.summary, warnings: data.warnings}, null, 2);
        renderRecords(data.records);
      } catch (error) {
        answerEl.innerHTML = `<div class="warn">${error.message}</div>`;
      } finally {
        askButton.disabled = false;
      }
    });

    document.querySelector("#load-anomalies").addEventListener("click", async () => {
      answerEl.textContent = "Loading anomalies...";
      const response = await fetch("/anomalies");
      const data = await response.json();
      debugEl.textContent = JSON.stringify(data, null, 2);
      answerEl.textContent = `${data.group_count} anomaly groups found.`;
      const firstTickets = (data.anomalies[0] && data.anomalies[0].tickets) || [];
      renderRecords(firstTickets);
    });

    document.querySelectorAll(".chip").forEach(chip => {
      chip.addEventListener("click", () => {
        questionEl.value = chip.textContent;
      });
    });

    checkHealth();
  </script>
</body>
</html>
"""
