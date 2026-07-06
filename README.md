# AI Support Ticket Assistant

AI-powered support-ticket analytics for the DOTMappers AI Engineer assessment. The app loads `support_tickets.csv`, uses a local Ollama model to translate natural-language questions into a constrained JSON intent, then executes deterministic pandas analytics over the CSV.

## Features

- CSV ingestion with schema validation and type coercion.
- REST API with health, natural-language query, and anomaly endpoints.
- Minimal browser UI served by the same FastAPI app.
- Local zero-cost LLM path using Ollama and `qwen2.5:1.5b`.
- Deterministic fallback interpreter for demo continuity if Ollama is unavailable or returns invalid JSON.
- Safe query execution: the LLM never generates SQL or Python code.
- Snapshot-relative date handling for phrases like `this week` and `this month`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install or start Ollama, then make sure the model exists:

```bash
ollama pull qwen2.5:1.5b
ollama list
```

Optional alternate model:

```bash
ollama pull llama3.2:1b
```

Run the system with one command:

```bash
python run.py
```

Open `http://127.0.0.1:8000` for the UI. API docs are available at `http://127.0.0.1:8000/docs`.

Alternative API-only server command if Ollama is already running:

```bash
uvicorn main:app --reload
```

Optional environment variables:

- `OLLAMA_MODEL`: defaults to `qwen2.5:1.5b`
- `OLLAMA_BASE_URL`: defaults to `http://localhost:11434`
- `TICKETS_CSV`: defaults to `support_tickets.csv` in this project root

To try the alternate model:

```powershell
$env:OLLAMA_MODEL = "llama3.2:1b"
uvicorn app.main:app --reload
```

### Optional: Run Ollama On The RTX 3050

On this machine, CUDA detects the RTX 3050 but may fail while allocating a CUDA host buffer. The working GPU backend is Vulkan. The helper caps context length at `2048` and parallel requests at `1` to keep memory use predictable on the 4 GB GPU.

In a separate PowerShell window, start Ollama with:

```powershell
.\scripts\start_ollama_gpu.ps1
```

Then verify:

```powershell
ollama ps
```

Expected processor output:

```text
100% GPU
```

If GPU startup is too slow or unstable, close that Ollama window and start the regular Ollama app/service again. The app still works with CPU inference.

## API

### `GET /health`

Returns data-load status and Ollama readiness. Readiness checks whether Ollama is reachable and the configured model is installed; it does not run an LLM generation on every health check.

### `POST /query`

Request:

```json
{
  "question": "How many tickets are currently open?"
}
```

Response includes:

- `answer`: human-readable result
- `intent`: validated JSON query intent produced by the LLM or deterministic fallback
- `summary`: aggregate metadata
- `records`: matching rows when the query asks for a list or anomaly details
- `warnings`: fallback or validation warnings, when applicable

### `GET /anomalies`

Returns anomaly groups for:

- unresolved High/Critical tickets older than 24 hours
- unusually long resolution times using `Q3 + 1.5 * IQR`
- unusually slow first-response times using `Q3 + 1.5 * IQR`

The CSV is historical, so "older than 24 hours", "this week", and "this month" are measured from the latest `created_at` timestamp in the dataset, not from the current wall-clock date.

## Example Questions And Expected Outputs

- `How many tickets are currently open?`
  - Expected answer: `111 tickets match the question.`
- `Which agent resolved the most tickets this month?`
  - Expected answer: `AGT-01 has the highest ticket count: 16.`
- `Show me all Critical tickets not resolved within 12 hours.`
  - Expected result: `31` matching tickets, shown as a filtered ticket table.
- `What is the average customer rating for Technical category tickets?`
  - Expected answer: approximately `3.74`.
- `Are there any anomalies in resolution times this week?`
  - Expected answer: `Found 3 resolution-time anomalies in the selected window.`
- `Who is the best agent?`
  - Expected answer: `AGT-07 has the highest customer_rating: 3.93.`

## Architecture

```text
Browser UI / REST client
        |
     FastAPI
        |
        +-- OllamaInterpreter: question -> constrained JSON intent
        |
        +-- QueryExecutor: validated intent -> pandas result
        |
        +-- Anomaly detector: fixed business rules + IQR thresholds
        |
 support_tickets.csv
```

The LLM is used for natural-language understanding only. Execution is handled by a small allowlisted interpreter over known columns, operators, aggregations, limits, and anomaly actions. This avoids arbitrary code execution while still meeting the LLM integration requirement. If the local Ollama model cannot generate or returns invalid JSON, `/query` uses a deterministic fallback for common assessment questions and includes a warning in the response.

## Evaluation Notes

- Functionality: CSV ingestion, natural-language query answering, anomaly detection, REST API, and UI are all implemented.
- Architecture: FastAPI handles transport/UI, `OllamaInterpreter` handles NLU, `QueryExecutor` handles safe deterministic analytics, and anomaly logic is isolated behind fixed functions.
- Code quality: query execution is allowlisted by field/operator/aggregation, typed with Pydantic schemas, and covered by focused unit/API tests.
- LLM integration: prompts require structured JSON, responses are validated before execution, malformed or unavailable LLM output falls back with an explicit warning.
- Documentation: setup, one-command run path, API contract, architecture, example outputs, tests, GPU notes, and limitations are documented here.

## Tests

```bash
pytest
```

The tests cover CSV loading, deterministic query execution, fallback parsing, anomaly detection, UI/API smoke paths, and the sample assessment queries. They do not require Ollama; API query tests monkeypatch the interpreter.

## Known Limitations

- The primary natural-language layer depends on the local Ollama service being reachable for full LLM interpretation.
- `llama3.2:1b` is a recommended alternate local model if `qwen2.5:1.5b` gives weak intent parsing on a query.
- If Ollama is unavailable, common assessment queries still work through a deterministic fallback, but the response warns that the LLM path was not used.
- The query grammar supports common filters, aggregations, grouping, sorting, listing, and fixed anomaly checks, but it is not a full BI semantic layer.
- Ties are returned in grouped results, but the one-line answer highlights the first sorted row.
- There is no authentication because this is a local assessment prototype.

## Submission

1. Push this project to GitHub.
2. Email the repository link to `RajathKumar@dotmappers.in`.
3. Use subject: `[AI Engineer Assessment] - Arjun YS`.
4. Be ready to explain the architecture, safety trade-offs, fallback path, and what would change for production scale.