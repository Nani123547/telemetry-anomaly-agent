import pytest
from fastapi.testclient import TestClient

from telemetry.api import create_api


@pytest.fixture
def client():
    with TestClient(create_api(), base_url="http://localhost") as client:
        yield client


def test_rest_routes(client):
    assert client.get("/health").json() == {"status": "ok", "dataset": "synthetic"}
    assert len(client.get("/api/cycles").json()["cycles"]) == 3
    assert client.get("/api/data?limit=2").json()["returned_readings"] == 2
    assert client.get("/api/anomalies").json()["anomaly_count"] >= 8
    assert client.get("/api/chart?sensor=pressure").json()["format"] == "plotly"
    response = client.post("/api/investigate", json={"question": "Check this cycle."})
    assert response.status_code == 200
    assert response.json()["mode"] == "demo"
    assert len(response.json()["charts"]) == 1


@pytest.mark.parametrize("url", [
    "/api/data?limit=-1", "/api/data?cycle=missing",
    "/api/chart?sensor=humidity", "/api/anomalies?cycle=missing",
])
def test_invalid_requests_return_422(client, url):
    assert client.get(url).status_code == 422


def test_invalid_investigation_returns_422(client):
    for body in (
        {"question": ""}, {"question": "  "}, {"question": "Check", "mode": "bad"},
    ):
        assert client.post("/api/investigate", json=body).status_code == 422


def rpc(client, method, params=None, request_id=1):
    return client.post(
        "/mcp/",
        headers={
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-06-18",
        },
        json={"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}},
    )


def test_mcp_http_handshake_discovery_and_tool_execution(client):
    initialized = rpc(client, "initialize", {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "telemetry-test", "version": "1"},
    })
    assert initialized.status_code == 200
    assert initialized.json()["result"]["serverInfo"]["name"] == "Telemetry Anomaly Agent"
    discovered = rpc(client, "tools/list").json()["result"]["tools"]
    assert {tool["name"] for tool in discovered} == {
        "list_cycles", "query_data", "detect_anomalies", "create_chart",
    }
    result = rpc(client, "tools/call", {
        "name": "detect_anomalies", "arguments": {"cycle": "latest"},
    }).json()["result"]
    assert not result.get("isError")
    assert result["structuredContent"]["anomaly_count"] >= 8
    invalid = rpc(client, "tools/call", {
        "name": "query_data", "arguments": {"cycle": "invalid"},
    }).json()["result"]
    assert invalid["isError"]


def test_mcp_rejects_untrusted_host(client):
    response = client.post(
        "/mcp/", headers={"host": "untrusted.example", "Accept": "application/json"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert response.status_code == 421


def test_mounted_dashboard_and_routes():
    from app import app
    from telemetry.ui import overview, run_investigation

    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/config").status_code == 200
        assert rpc(client, "tools/list").status_code == 200
    metrics, chart, table = overview("latest", "vibration")
    assert "120 readings" in metrics
    assert len(chart.data) == 2
    assert not table.empty
    answer, trace, chart = run_investigation("Check this cycle", "latest", "demo", "pressure")
    assert "Offline demo" in answer
    assert len(trace) == 4
    assert chart.data


def test_download_is_bounded_and_has_no_injection_labels():
    from pathlib import Path

    import pandas as pd

    from telemetry.ui import export_csv

    first = export_csv("latest")
    assert export_csv("latest") == first
    frame = pd.read_csv(first)
    assert len(frame) == 120
    assert "injected_fault" not in frame.columns
    assert Path(first).name == "latest.csv"
    with pytest.raises(ValueError):
        export_csv("../private")
