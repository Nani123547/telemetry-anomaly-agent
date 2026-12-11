"""REST API and mounted MCP; dashboard is mounted last by app.py."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from telemetry.agent import InvestigationRequest, investigate
from telemetry.mcp_server import build_mcp
from telemetry.tools import Sensor, create_chart, detect_anomalies, list_cycles, query_data


def create_api() -> FastAPI:
    mcp = build_mcp()
    mcp.settings.streamable_http_path = "/"
    mcp_app = mcp.streamable_http_app()

    @asynccontextmanager
    async def lifespan(app):
        async with mcp.session_manager.run():
            yield

    app = FastAPI(
        title="Telemetry Anomaly Agent",
        description="Read-only synthetic pump investigations. Not a production monitoring system.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "dataset": "synthetic"}

    @app.get("/api/cycles")
    def cycles():
        return list_cycles()

    def checked(function, **kwargs):
        try:
            return function(**kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/data")
    def data(cycle: str = "latest", limit: int = Query(default=20, ge=1, le=360)):
        return checked(query_data, cycle=cycle, limit=limit)

    @app.get("/api/anomalies")
    def anomalies(cycle: str = "latest"):
        return checked(detect_anomalies, cycle=cycle)

    @app.get("/api/chart")
    def chart(cycle: str = "latest", sensor: Sensor = "temperature"):
        return checked(create_chart, cycle=cycle, sensor=sensor)

    @app.post("/api/investigate")
    def investigation(request: InvestigationRequest):
        return checked(investigate, **request.model_dump())

    app.mount("/mcp", mcp_app)
    app.state.mcp = mcp
    return app
