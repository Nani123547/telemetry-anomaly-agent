import json

import pytest

from telemetry.data import CYCLES, SENSORS, baseline, dataset
from telemetry.tools import (
    compact_result,
    create_chart,
    detect_anomalies,
    detector,
    dispatch,
    query_data,
    scored_frame,
)


def test_reproducible_data_and_separate_baseline():
    first = dataset()
    assert first.equals(dataset())
    first.loc[0, "temperature"] = -999
    assert dataset().loc[0, "temperature"] != -999
    assert len(first) == 360
    assert len(baseline()) == 1440
    assert not baseline()["injected_fault"].any()
    assert set(baseline()["cycle"]).isdisjoint(CYCLES)
    assert list(detector().feature_names_in_) == list(SENSORS)


def test_detector_finds_injected_faults_without_flagging_everything():
    frame = scored_frame("all")
    truth = frame["injected_fault"]
    detected = frame["is_anomaly"]
    recall = (detected & truth).sum() / truth.sum()
    false_positive_rate = (detected & ~truth).sum() / (~truth).sum()
    assert recall >= 0.85
    assert false_positive_rate < 0.05
    assert frame.loc[detected, "anomaly_score"].gt(0).all()


def test_latest_cycle_and_serializable_results():
    result = detect_anomalies()
    assert result["samples"] == 120
    assert result["anomaly_count"] >= 8
    assert all(event["cycle"] == CYCLES[-1] for event in result["anomalies"])
    json.dumps(result, allow_nan=False)
    assert result == detect_anomalies()
    query = query_data(limit=2)
    assert len(query["readings"]) == 2
    assert "injected_fault" not in query["readings"][0]


@pytest.mark.parametrize("name,args", [
    ("query_data", {"cycle": "../private"}),
    ("query_data", {"limit": 0}),
    ("query_data", {"limit": 361}),
    ("query_data", {"limit": "5"}),
    ("create_chart", {"sensor": "unknown"}),
    ("list_cycles", {"extra": True}),
    ("run_shell", {}),
])
def test_tool_inputs_are_allowlisted_and_validated(name, args):
    with pytest.raises(ValueError):
        dispatch(name, args)


def test_chart_marks_same_anomalies_and_compacts_for_model():
    chart = create_chart("cycle-002", "pressure")
    anomalies = detect_anomalies("cycle-002")
    assert chart["format"] == "plotly"
    marker_trace = chart["figure"]["data"][-1]
    assert len(marker_trace["x"]) == anomalies["anomaly_count"]
    assert "figure" not in compact_result(chart)
    json.dumps(chart, allow_nan=False)


def test_compact_results_keep_most_extreme_events():
    result = detect_anomalies("all")
    compact = compact_result(result)
    assert compact["anomaly_count"] == result["anomaly_count"]
    assert len(compact["anomalies"]) <= 20
    assert compact["anomalies"][0]["largest_deviation"]["baseline_std"] == max(
        event["largest_deviation"]["baseline_std"] for event in result["anomalies"]
    )
