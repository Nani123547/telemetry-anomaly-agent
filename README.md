# Telemetry Anomaly Agent

Investigate synthetic pump sensor readings with shared data-query, Isolation Forest, and charting tools. A Groq function-calling agent can choose tools and explain evidence. Offline mode uses a fixed, labeled workflow with no API key. The same tools are exposed through REST and the Model Context Protocol (MCP).

**Live demo:** _replace with your Render URL after deploy_  
Example placeholder: `https://telemetry-anomaly-agent.onrender.com`

## Architecture

```
Browser / REST / MCP client
        |
   FastAPI (uvicorn)  --- Gradio UI at /
        |
   shared tools (list_cycles, query_data, detect_anomalies, create_chart)
        |
   synthetic dataset + Isolation Forest baseline
        |
   optional Groq chat completions (tool calling)
```

One process serves the dashboard, OpenAPI routes, health check, and MCP Streamable HTTP.

## Stack

| Layer | Choice |
| --- | --- |
| API | FastAPI + Uvicorn |
| UI | Gradio 6 |
| ML | scikit-learn Isolation Forest |
| Data | pandas / numpy (deterministic synthetic) |
| Charts | Plotly |
| LLM | Groq OpenAI-compatible API (optional) |
| Protocol | MCP Python SDK (HTTP + stdio) |
| Host | Render free web service (Python 3.12) |

## Run locally (Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
copy .env.example .env
# optional: edit .env and set GROQ_API_KEY
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7860
```

Open http://127.0.0.1:7860. Offline demo works without a key.

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

## Environment variables

| Name | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | No | Enables live tool-calling agent |
| `GROQ_MODEL` | No | Default `llama-3.3-70b-versatile` |
| `MCP_ALLOWED_HOSTS` | For public MCP | Comma-separated hostnames (no scheme) |
| `RENDER_EXTERNAL_HOSTNAME` | Auto on Render | Used for MCP host allowlist when present |
| `PORT` | Auto on host | Uvicorn listen port |

Never commit `.env`. Use `.env.example` as the template.

## HTTP surface

| Route | Purpose |
| --- | --- |
| `/` | Gradio dashboard |
| `/health` | Health check |
| `/docs` | OpenAPI |
| `/api/cycles` | Cycles and units |
| `/api/data` | Query readings |
| `/api/anomalies` | Full detection results |
| `/api/chart` | Plotly JSON |
| `POST /api/investigate` | Demo or Groq investigation |
| `/mcp/` | MCP Streamable HTTP |

## Deploy (Render free)

1. Push this repo to GitHub.
2. On [Render](https://render.com), sign in with GitHub, create a **Web Service** from the repo (or use `render.yaml`).
3. Runtime **Python 3**, build `pip install -r requirements.txt`, start `python -m uvicorn app:app --host 0.0.0.0 --port $PORT`, plan **Free**.
4. Set secrets in the dashboard (see table above). Set `MCP_ALLOWED_HOSTS` to your `*.onrender.com` hostname.
5. Free tier spins down after ~15 minutes idle; first request may take ~1 minute.

## Data and detector (short)

- Three 2-hour cycles, one reading per minute (360 rows): temperature, pressure, vibration.
- Isolation Forest trained on **1,440 separate nominal** synthetic samples (never evaluation labels).
- Scores are not failure probabilities. Data is synthetic, not live equipment.

## Boundaries

Portfolio demo only: no auth, no user uploads, no production rate limits. Keep public Groq usage private or rate-limited before enabling a shared key.
