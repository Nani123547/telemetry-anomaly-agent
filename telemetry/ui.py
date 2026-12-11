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

AUTHOR = "Koteswararao Kanaparthi"
AUTHOR_ROLE = "Software Engineer · ML, data and cloud systems"

# Visual language aligned with EV Service Copilot / portfolio demos:
# dark shell, mint accent, clear project brief popup on first open.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --bg: #0c1115;
  --panel: #141c21;
  --line: #263138;
  --mint: #a5edc0;
  --mint-dim: #8fb9a5;
  --text: #e7f2f4;
  --muted: #96a4ac;
}

.gradio-container {
  max-width: 1220px !important;
  margin: auto !important;
  font-family: 'DM Sans', system-ui, sans-serif !important;
  color: var(--text) !important;
}

.gradio-container, .main, .wrap, .contain {
  background: radial-gradient(ellipse at 70% 0%, #17302b55, transparent 45%), var(--bg) !important;
}

footer { display: none !important; }

#shell-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 18px 4px 14px; border-bottom: 1px solid var(--line); margin-bottom: 8px;
}
#shell-header .brand {
  display: flex; align-items: center; gap: 12px;
  letter-spacing: 2px; font-size: 12px; font-weight: 700; color: var(--text);
}
#shell-header .brand-icon {
  background: var(--mint); color: #17382a; border-radius: 9px;
  padding: 9px 8px; font-size: 15px; letter-spacing: -0.5px; font-weight: 800;
}
#shell-header .status {
  font-size: 10px; letter-spacing: 1.6px; color: #93a39f;
  display: flex; align-items: center; gap: 8px;
}
#shell-header .dot {
  width: 6px; height: 6px; background: var(--mint); border-radius: 100%;
}

#hero {
  padding: 28px 4px 10px;
}
#hero .eyebrow {
  font-size: 10px; letter-spacing: 2px; color: var(--mint); margin-bottom: 14px;
  font-weight: 600;
}
#hero h1 {
  font-family: Manrope, sans-serif; font-size: clamp(2rem, 4vw, 2.75rem);
  font-weight: 600; letter-spacing: -1.6px; line-height: 1.15;
  color: var(--text); margin: 0 0 12px;
}
#hero h1 span { color: var(--mint); }
#hero .intro {
  font-size: 15px; color: var(--muted); line-height: 1.75; margin: 0 0 14px; max-width: 52rem;
}
#hero .byline {
  font-size: 13px; color: #9eb0b7; margin: 0 0 16px;
}
#hero .byline strong { color: var(--text); font-weight: 600; }
#hero .tags { display: flex; flex-wrap: wrap; gap: 8px; margin: 0; padding: 0; list-style: none; }
#hero .tags li {
  font-size: 10px; padding: 6px 10px; border: 1px solid #34413e; border-radius: 5px;
  color: #b3c8bf; background: #9ee8b805;
}

#disclaimer {
  display: flex; gap: 12px; align-items: flex-start;
  margin: 8px 0 18px; padding: 14px 16px;
  border: 1px solid #333c35; background: #aaac6b08; border-radius: 8px;
  color: #83948b; font-size: 12px; line-height: 1.7;
}
#disclaimer strong { color: #b0bcae; font-weight: 500; }

#site-footer {
  margin-top: 28px; padding: 18px 4px 8px; border-top: 1px solid var(--line);
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;
  font-size: 11px; color: #63747d; letter-spacing: 0.3px;
}

.about-overlay {
  position: fixed; inset: 0; background: #05080ccc;
  display: grid; place-items: center; padding: 24px; z-index: 10000;
  backdrop-filter: blur(4px);
}
.about-overlay[hidden] { display: none !important; }
.about-modal {
  width: min(640px, 100%); max-height: min(88vh, 820px); overflow: auto;
  background: #121a1f; border: 1px solid #2d3c42; border-radius: 14px;
  padding: 28px 28px 22px; box-shadow: 0 24px 80px #00000088; color: #c5d3d9;
}
.about-kicker {
  font-size: 10px; letter-spacing: 2px; color: var(--mint); margin-bottom: 10px; font-weight: 600;
}
.about-modal h2 {
  font-family: Manrope, sans-serif; font-size: 28px; letter-spacing: -1px;
  margin: 0 0 8px; color: #eef5f6;
}
.about-byline { font-size: 13px; color: #9eb0b7; margin: 0 0 16px; }
.about-byline strong { color: #e7f2f4; font-weight: 600; }
.about-lead { font-size: 14px; line-height: 1.75; margin: 0 0 18px; color: #c5d3d9; }
.about-modal h3 {
  font-size: 12px; letter-spacing: 1px; text-transform: uppercase;
  color: var(--mint-dim); margin: 18px 0 8px;
}
.about-modal ul {
  margin: 0 0 4px; padding-left: 18px; color: #b7c5cb; font-size: 13px; line-height: 1.7;
}
.about-modal li { margin: 0 0 6px; }
.about-foot { font-size: 12px; line-height: 1.7; color: #8fa0a8; margin: 16px 0 18px; }
.about-actions { display: flex; justify-content: flex-end; gap: 10px; }
.about-primary {
  background: var(--mint); border: 0; color: #163729; border-radius: 7px;
  padding: 12px 16px; font-size: 12px; font-weight: 700; cursor: pointer;
}
.about-primary:hover { filter: brightness(1.05); }
.about-link-btn {
  background: transparent; border: 1px solid #34443c; color: #b7c9c2;
  border-radius: 6px; padding: 8px 12px; font-size: 10px; letter-spacing: 1px;
  text-transform: uppercase; cursor: pointer;
}
.about-link-btn:hover { border-color: #89bda4; color: var(--mint); }

button.primary, .primary {
  background: var(--mint) !important; color: #163729 !important; border: none !important;
  font-weight: 700 !important;
}
"""

ABOUT_MODAL_HTML = f"""
<div id="about-overlay" class="about-overlay" role="presentation">
  <div class="about-modal" role="dialog" aria-modal="true" aria-labelledby="about-title">
    <div class="about-kicker">PROJECT BRIEF · PORTFOLIO DEMO</div>
    <h2 id="about-title">Telemetry Anomaly Agent</h2>
    <p class="about-byline">Built by <strong>{AUTHOR}</strong> · {AUTHOR_ROLE}</p>
    <p class="about-lead">
      An evidence-first investigation demo for <strong>synthetic pump sensor data</strong>.
      Shared analysis tools power a dashboard, REST API, and MCP server.
      An optional Groq agent may only call those tools — it cannot invent readings.
      Offline mode runs a fixed workflow with <strong>no API key</strong>.
    </p>

    <h3>What this project is</h3>
    <ul>
      <li>Three deterministic pump cycles (temperature, pressure, vibration)</li>
      <li>Isolation Forest trained on a <em>separate</em> healthy baseline (not the demo faults)</li>
      <li>Charts that mark multivariate outliers and show a tool-call trace</li>
      <li>One tool contract reused by UI, REST, agent, and MCP</li>
    </ul>

    <h3>How to try it (30 seconds)</h3>
    <ul>
      <li>Pick <strong>cycle-002</strong> and sensor <strong>pressure</strong> on Sensor overview</li>
      <li>Open <strong>Ask the agent</strong> → keep Offline demo → ask about pressure in cycle-002</li>
      <li>Expand <strong>Tool execution trace</strong> to see list → query → detect → chart</li>
      <li>Optional: enable Groq mode only if a server key is configured</li>
    </ul>

    <h3>What this is not</h3>
    <ul>
      <li>Not live plant monitoring or a safety system</li>
      <li>Not failure probabilities — scores are outlier scores only</li>
      <li>Not legal or maintenance advice for real equipment</li>
    </ul>

    <p class="about-foot">
      Built for interviews and portfolio review: grounded tools, honest limits, free-tier friendly hosting.
    </p>
    <div class="about-actions">
      <button type="button" class="about-primary" id="about-close">Got it — continue</button>
    </div>
  </div>
</div>
"""

ABOUT_HEAD_JS = """
<script>
(function () {
  function wire() {
    var overlay = document.getElementById('about-overlay');
    if (!overlay) return;
    var closeBtn = document.getElementById('about-close');
    var openBtn = document.getElementById('about-open');
    function show() {
      overlay.hidden = false;
      document.body.classList.add('about-open');
    }
    function hide() {
      overlay.hidden = true;
      document.body.classList.remove('about-open');
      try { sessionStorage.setItem('taa_about_seen', '1'); } catch (e) {}
    }
    if (closeBtn && !closeBtn._taa) {
      closeBtn._taa = true;
      closeBtn.addEventListener('click', hide);
    }
    if (openBtn && !openBtn._taa) {
      openBtn._taa = true;
      openBtn.addEventListener('click', show);
    }
    if (!overlay._taaBackdrop) {
      overlay._taaBackdrop = true;
      overlay.addEventListener('click', function (ev) {
        if (ev.target === overlay) hide();
      });
    }
    if (!document._taaEsc) {
      document._taaEsc = true;
      document.addEventListener('keydown', function (ev) {
        if (ev.key === 'Escape' && overlay && !overlay.hidden) hide();
      });
    }
    var seen = false;
    try { seen = sessionStorage.getItem('taa_about_seen') === '1'; } catch (e) {}
    if (!seen) show();
    else overlay.hidden = true;
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wire);
  else wire();
  setTimeout(wire, 400);
  setTimeout(wire, 1200);
})();
</script>
"""

HEADER_HTML = f"""
<div id="shell-header">
  <div class="brand"><span class="brand-icon">TA</span> TELEMETRY ANOMALY AGENT</div>
  <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
    <button type="button" id="about-open" class="about-link-btn">About this build</button>
    <span class="status"><span class="dot"></span> EVIDENCE, NOT GUESSWORK</span>
  </div>
</div>
<section id="hero">
  <div class="eyebrow">OPERATIONS INTELLIGENCE · SYNTHETIC DEMO</div>
  <h1>From sensor readings to<br><span>evidence-backed investigations.</span></h1>
  <p class="intro">
    Explore a simulated pump, flag unusual multivariate patterns with Isolation Forest,
    and inspect every tool call. Offline demo needs no key; optional Groq mode only calls allowlisted tools.
  </p>
  <p class="byline">Built by <strong>{AUTHOR}</strong> · {AUTHOR_ROLE}</p>
  <ul class="tags">
    <li>Isolation Forest</li>
    <li>Tool-calling agent</li>
    <li>REST + MCP</li>
    <li>Gradio · FastAPI</li>
  </ul>
</section>
<aside id="disclaimer">
  <span aria-hidden="true">ⓘ</span>
  <div>
    <strong>Portfolio demo only — not a live monitoring or safety system.</strong><br>
    All readings are synthetic. Anomaly scores are not failure probabilities.
    Do not use this app for real equipment decisions.
  </div>
</aside>
"""

FOOTER_HTML = f"""
<footer id="site-footer">
  <span>TELEMETRY ANOMALY AGENT</span>
  <span>Built by {AUTHOR} · Software Engineer</span>
</footer>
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
        gr.HTML(ABOUT_MODAL_HTML)
        gr.HTML(HEADER_HTML)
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
        gr.HTML(FOOTER_HTML)
        cycle.change(overview, [cycle, sensor], [metrics, chart, table])
        sensor.change(overview, [cycle, sensor], [metrics, chart, table])
        submit.click(
            run_investigation, [question, cycle, mode, sensor],
            [answer, trace, investigation_chart], concurrency_limit=2,
        )
        ui.load(overview, [cycle, sensor], [metrics, chart, table])

        download.click(export_csv, [cycle], [download])
    return ui
