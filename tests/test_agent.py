import json

import httpx
import pytest

from telemetry.agent import MAX_ROUNDS, groq_investigation, investigate


def tool_call(name="detect_anomalies", arguments=None):
    return {
        "id": "call_1", "type": "function",
        "function": {
            "name": name, "arguments": json.dumps(arguments or {"cycle": "latest"}),
        },
    }


def fake_client(messages, requests):
    iterator = iter(messages)

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": next(iterator)}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_offline_investigation_requires_no_credentials(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = investigate("Investigate pressure in cycle-002.")
    assert result["mode"] == "demo"
    assert "not an LLM response" in result["answer"]
    assert [step["tool"] for step in result["trace"]] == [
        "list_cycles", "query_data", "detect_anomalies", "create_chart",
    ]
    assert result["charts"][0]["sensor"] == "pressure"
    assert result["charts"][0]["cycle"] == "cycle-002"


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_invalid_questions(question):
    with pytest.raises(ValueError):
        investigate(question)


def test_no_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="not configured"):
        investigate("Check readings", mode="groq")


def test_multiturn_llm_tool_protocol():
    requests = []
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [tool_call()]},
        {"role": "assistant", "content": "The detector flagged unusual readings."},
    ]
    with fake_client(messages, requests) as client:
        result = groq_investigation("Check telemetry", "latest", client=client)
    assert result["mode"] == "groq"
    assert result["trace"][0]["result"]["anomaly_count"] > 0
    tool_message = requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    assert len(requests[0]["tools"]) == 4


@pytest.mark.parametrize("call", [
    tool_call("delete_files"),
    tool_call("query_data", {"limit": -1}),
    tool_call("query_data", ["not", "an", "object"]),
    tool_call() | {"function": {"name": "query_data", "arguments": "{"}},
])
def test_bad_tool_requests_return_errors_to_model(call):
    requests = []
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "assistant", "content": "I could not execute the requested tool."},
    ]
    with fake_client(messages, requests) as client:
        result = groq_investigation("Check telemetry", "latest", client=client)
    assert "error" in result["trace"][0]["result"]
    assert "error" in json.loads(requests[1]["messages"][-1]["content"])


def test_loop_is_bounded():
    requests = []
    messages = [{"role": "assistant", "tool_calls": [tool_call()]}] * MAX_ROUNDS
    with fake_client(messages, requests) as client:
        with pytest.raises(ValueError, match="step limit"):
            groq_investigation("Check telemetry", "latest", client=client)
    assert len(requests) == MAX_ROUNDS


def test_no_tools_is_not_reported_as_an_investigation():
    with fake_client([{"role": "assistant", "content": "All fine."}], []) as client:
        with pytest.raises(ValueError, match="no tool calls"):
            groq_investigation("Check telemetry", "latest", client=client)


def test_provider_error_is_sanitized():
    def handler(request):
        return httpx.Response(429, json={"error": "provider detail"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="Groq request failed") as error:
            groq_investigation("Check telemetry", "latest", client=client)
    assert "provider detail" not in str(error.value)


def test_chart_is_attached_but_not_sent_back_to_model():
    requests = []
    messages = [
        {"role": "assistant", "tool_calls": [
            tool_call("create_chart", {"cycle": "cycle-002", "sensor": "pressure"}),
        ]},
        {"role": "assistant", "content": "The pressure chart is attached."},
    ]
    with fake_client(messages, requests) as client:
        result = groq_investigation("Chart pressure", "cycle-002", client=client)
    assert result["charts"][0]["figure"]["data"]
    assert "figure" not in json.loads(requests[1]["messages"][-1]["content"])


def test_tool_call_count_is_bounded():
    with fake_client([{"role": "assistant", "tool_calls": [tool_call()] * 13}], []) as client:
        with pytest.raises(ValueError, match="Tool-call limit"):
            groq_investigation("Check telemetry", "latest", client=client)


def test_demo_scope_selection():
    selected = investigate("Investigate this cycle.", cycle="cycle-001")
    assert selected["charts"][0]["cycle"] == "cycle-001"
    latest = investigate("Investigate the last cycle.", cycle="cycle-001")
    assert latest["charts"][0]["cycle"] == "latest"
    all_cycles = investigate("Compare all cycles.")
    assert all_cycles["trace"][2]["result"]["samples"] == 360
