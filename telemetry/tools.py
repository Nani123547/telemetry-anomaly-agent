"""One shared tool implementation for the agent, REST, UI, and MCP."""

import json
from functools import lru_cache
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import IsolationForest

from telemetry.data import CYCLES, SENSORS, baseline, dataset

Sensor = Literal["temperature", "pressure", "vibration"]


class CycleArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cycle: str = Field(default="latest", description="latest, all, or a cycle ID from list_cycles")


class QueryArgs(CycleArgs):
    limit: int = Field(default=20, ge=1, le=360, strict=True)


class ChartArgs(CycleArgs):
    sensor: Sensor = "temperature"


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def select_cycle(cycle: str = "latest") -> pd.DataFrame:
    frame = dataset()
    if cycle == "latest":
        cycle = CYCLES[-1]
    if cycle != "all":
        if cycle not in CYCLES:
            raise ValueError(f"Unknown cycle {cycle!r}; choose latest, all, or {', '.join(CYCLES)}.")
        frame = frame.loc[frame["cycle"].eq(cycle)]
    return frame.reset_index(drop=True)


@lru_cache(maxsize=1)
def detector() -> IsolationForest:
    # Train only on separate nominal cycles; never use injected labels as features.
    return IsolationForest(
        n_estimators=160, contamination=0.04, random_state=42, n_jobs=1
    ).fit(baseline()[list(SENSORS)])


def scored_frame(cycle: str = "latest") -> pd.DataFrame:
    frame = select_cycle(cycle)
    features = frame[list(SENSORS)]
    model = detector()
    frame["is_anomaly"] = model.predict(features) == -1
    # Negative decision_function means outside the fitted nominal boundary.
    frame["anomaly_score"] = -model.decision_function(features)
    return frame


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def list_cycles() -> dict[str, Any]:
    """List available synthetic cycles and their UTC time windows."""
    frame = dataset()
    return {
        "source": "synthetic pump telemetry, one reading per minute",
        "latest": CYCLES[-1],
        "cycles": [
            {
                "cycle": cycle,
                "samples": len(group),
                "start": group["timestamp"].min().isoformat(),
                "end": group["timestamp"].max().isoformat(),
            }
            for cycle, group in frame.groupby("cycle", sort=True)
        ],
        "sensors": SENSORS,
    }


def query_data(cycle: str = "latest", limit: int = 20) -> dict[str, Any]:
    """Query readings and descriptive statistics for a cycle, latest, or all."""
    args = QueryArgs(cycle=cycle, limit=limit)
    frame = select_cycle(args.cycle)
    return {
        "cycle": args.cycle,
        "total_readings": len(frame),
        "returned_readings": min(len(frame), args.limit),
        "statistics": {
            name: {
                "min": round(float(frame[name].min()), 3),
                "max": round(float(frame[name].max()), 3),
                "mean": round(float(frame[name].mean()), 3),
                "unit": spec["unit"],
            }
            for name, spec in SENSORS.items()
        },
        "readings": records(frame.drop(columns="injected_fault").tail(args.limit)),
    }


def detect_anomalies(cycle: str = "latest") -> dict[str, Any]:
    """Detect multivariate outliers against separate nominal baseline cycles."""
    args = CycleArgs(cycle=cycle)
    frame = scored_frame(args.cycle)
    reference = baseline()[list(SENSORS)]
    anomalies = frame.loc[frame["is_anomaly"]].copy()
    deviations = (anomalies[list(SENSORS)] - reference.mean()) / reference.std()
    events = []
    for index, row in anomalies.iterrows():
        z = deviations.loc[index]
        strongest = str(z.abs().idxmax())
        events.append({
            "timestamp": row["timestamp"].isoformat(),
            "cycle": row["cycle"],
            "anomaly_score": round(float(row["anomaly_score"]), 5),
            "readings": {name: round(float(row[name]), 3) for name in SENSORS},
            "largest_deviation": {
                "sensor": strongest,
                "direction": "above" if z[strongest] > 0 else "below",
                "baseline_std": round(float(abs(z[strongest])), 2),
            },
        })
    return {
        "cycle": args.cycle,
        "samples": len(frame),
        "anomaly_count": len(events),
        "anomaly_percent": round(100 * len(events) / len(frame), 2),
        "window_start": frame["timestamp"].min().isoformat(),
        "window_end": frame["timestamp"].max().isoformat(),
        "method": "Isolation Forest trained on 1,440 separate nominal synthetic readings",
        "score_note": "Positive scores are outliers, not probabilities or proof of equipment failure.",
        "anomalies": events,
        "caution": (
            "Baseline deviations describe individual signals, not causal feature attribution. "
            "Verify sensor calibration and operating conditions before maintenance decisions."
        ),
    }


def figure(cycle: str = "latest", sensor: Sensor = "temperature") -> go.Figure:
    args = ChartArgs(cycle=cycle, sensor=sensor)
    frame = scored_frame(args.cycle)
    anomalies = frame.loc[frame["is_anomaly"]]
    nominal = baseline()[args.sensor]
    chart = go.Figure()
    # Separate traces avoid drawing lines between independent cycles.
    for cycle_id, group in frame.groupby("cycle", sort=True):
        chart.add_trace(go.Scatter(
            x=group["timestamp"], y=group[args.sensor],
            name=cycle_id, mode="lines", line={"width": 2},
        ))
    chart.add_trace(go.Scatter(
        x=anomalies["timestamp"], y=anomalies[args.sensor],
        mode="markers", name="Multivariate anomaly",
        marker={"color": "#f97373", "size": 10, "symbol": "diamond"},
    ))
    chart.add_hrect(
        y0=float(nominal.mean() - 3 * nominal.std()),
        y1=float(nominal.mean() + 3 * nominal.std()),
        fillcolor="#a5edc0", opacity=0.10, line_width=0,
        annotation_text="Nominal mean ± 3σ (reference, not detector threshold)",
    )
    chart.update_layout(
        title=f"{args.sensor.title()} · {args.cycle}",
        template="plotly_dark", paper_bgcolor="#0c1115", plot_bgcolor="#141c21",
        font={"color": "#dce4e6"},
        xaxis_title="Time (UTC)", yaxis_title=f"{args.sensor.title()} ({SENSORS[args.sensor]['unit']})",
        legend={"orientation": "h"}, margin={"l": 55, "r": 20, "t": 75, "b": 45},
    )
    return chart


def create_chart(cycle: str = "latest", sensor: Sensor = "temperature") -> dict[str, Any]:
    """Create an interactive Plotly chart with multivariate outliers highlighted."""
    args = ChartArgs(cycle=cycle, sensor=sensor)
    return {
        "cycle": args.cycle,
        "sensor": args.sensor,
        "format": "plotly",
        "figure": json.loads(figure(args.cycle, args.sensor).to_json()),
    }


REGISTRY = {
    "list_cycles": (list_cycles, EmptyArgs),
    "query_data": (query_data, QueryArgs),
    "detect_anomalies": (detect_anomalies, CycleArgs),
    "create_chart": (create_chart, ChartArgs),
}


def tool_definitions() -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": name, "description": function.__doc__,
            "parameters": model.model_json_schema(),
        }}
        for name, (function, model) in REGISTRY.items()
    ]


def dispatch(name: str, arguments: dict) -> dict:
    if name not in REGISTRY:
        raise ValueError(f"Unknown tool: {name}")
    function, model = REGISTRY[name]
    validated = model.model_validate(arguments)
    return function(**validated.model_dump())


def compact_result(result: dict) -> dict:
    """Keep chart payloads and long tables out of the model context."""
    if "figure" in result:
        return {key: value for key, value in result.items() if key != "figure"} | {
            "status": "Chart created and attached to the investigation."
        }
    if "anomalies" in result:
        return result | {
            "anomalies": sorted(
                result["anomalies"],
                key=lambda event: event["largest_deviation"]["baseline_std"],
                reverse=True,
            )[:20],
            "shown_events": min(20, result["anomaly_count"]),
        }
    return result
