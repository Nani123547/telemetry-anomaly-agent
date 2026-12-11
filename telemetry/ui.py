"""Gradio dashboard hosted by the same FastAPI process as REST and MCP."""

import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from telemetry.agent import investigate
from telemetry.data import CYCLES, SENSORS
from telemetry.tools import detect_anomalies, figure, records, scored_frame, select_cycle

CSS = """
.gradio-container {max-width: 1440px !important; margin: auto;}
#hero {padding: 24px; border: 1px solid #334155; border-radius: 16px;
background: linear-gradient(120deg, #0f172a, #17314a);}
#hero h1 {color: #f8fafc; margin-bottom: 8px;}
#hero p {color: #cbd5e1;}
"""


@lru_cache(maxsize=1)
def export_directory() -> TemporaryDirectory:
    return TemporaryDirectory(prefix="telemetry-exports-")


@lru_cache(maxsize=5)
def export_csv(selected_cycle: str) -> str:
    # Only five validated scopes exist, so downloads cannot accumulate unbounded files.
    select_cycle(selected_cycle)
    path = Path(export_directory().name) / f"{selected_cycle}.csv"
    pd.DataFrame(records(
        scored_frame(selected_cycle).drop(columns="injected_fault")
    )).to_csv(path, index=False)
    return str(path)


def overview(cycle: str, sensor: str):
    result = detect_anomalies(cycle)
    frame = scored_frame(cycle)
    table = frame.loc[frame["is_anomaly"]].drop(columns="injected_fault")
    table["timestamp"] = table["timestamp"].dt.strftime("%Y-%m-%d %H:%M UTC")
    metrics = (
        f"### {result['samples']} readings · {result['anomaly_count']} flagged "
        f"· {result['anomaly_percent']}% anomaly rate\n"
        f"**Window:** {result['window_start']} → {result['window_end']}  \n"
        "**Source:** synthetic pump · 1-minute sampling · separate nominal baseline"
    )
    return metrics, figure(cycle, sensor), table


def run_investigation(question: str, cycle: str, mode: str, sensor: str):
    try:
        result = investigate(question, cycle, mode)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    chart = (
        go.Figure(result["charts"][-1]["figure"])
        if result["charts"] else figure(cycle, sensor)
    )
    return result["answer"], result["trace"], chart


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Telemetry Anomaly Agent") as ui:
        gr.HTML(
            '<section id="hero"><p>OPERATIONS INTELLIGENCE / SYNTHETIC DEMO</p>'
            '<h1>Telemetry Anomaly Agent</h1>'
            '<p>From sensor readings to evidence-backed investigations.</p></section>'
        )
        gr.Markdown(
            "Explore a simulated pump, spot unusual readings, and inspect every tool call. "
            "This demo is not a live monitoring or safety system."
        )
        with gr.Row():
            cycle = gr.Dropdown(
                ["latest", "all", *CYCLES], value="latest", label="Operating cycle",
            )
            sensor = gr.Dropdown(list(SENSORS), value="temperature", label="Chart signal")
            mode = gr.Radio(
                [("Offline demo (no LLM)", "demo"), ("Groq tool-calling agent", "groq")],
                value="demo", label="Investigation mode",
            )
        gr.Markdown(
            "**Groq:** " + (
                "server credential configured."
                if os.getenv("GROQ_API_KEY") else
                "not configured; offline demo is ready. Set GROQ_API_KEY to enable live agent calls."
            )
        )
        metrics = gr.Markdown()
        with gr.Tabs():
            with gr.Tab("Sensor overview"):
                chart = gr.Plot(label="Readings and multivariate anomalies")
                gr.Markdown(
                    "Diamonds mark **multivariate** outliers: the selected signal may look normal "
                    "when another sensor caused the unusual pattern. The shaded 3σ band is only "
                    "a visual reference, not the Isolation Forest decision boundary."
                )
                table = gr.Dataframe(label="Flagged readings", interactive=False)
                download = gr.DownloadButton("Download selected readings (CSV)")
            with gr.Tab("Ask the agent"):
                question = gr.Textbox(
                    label="Investigation question",
                    value="Were there any unusual readings in the last cycle?",
                    lines=2, max_lines=5,
                )
                gr.Examples(
                    [
                        ["Were there any unusual readings in the last cycle?"],
                        ["Investigate pressure in cycle-002."],
                        ["Compare anomalies across all cycles and chart vibration."],
                    ],
                    inputs=[question],
                )
                submit = gr.Button("Investigate telemetry", variant="primary")
                answer = gr.Markdown()
                investigation_chart = gr.Plot(label="Investigation chart")
                with gr.Accordion("Tool execution trace", open=False):
                    trace = gr.JSON()
                gr.Markdown(
                    "Groq mode sends your question and selected synthetic tool results to Groq. "
                    "Offline mode uses a fixed workflow and recognizes only simple scope/sensor keywords."
                )
        cycle.change(overview, [cycle, sensor], [metrics, chart, table])
        sensor.change(overview, [cycle, sensor], [metrics, chart, table])
        submit.click(
            run_investigation, [question, cycle, mode, sensor],
            [answer, trace, investigation_chart], concurrency_limit=2,
        )
        ui.load(overview, [cycle, sensor], [metrics, chart, table])

        download.click(export_csv, [cycle], [download])
    return ui
