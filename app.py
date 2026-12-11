"""Run with: python -m uvicorn app:app --host 127.0.0.1 --port 7860."""

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from telemetry.api import create_api  # noqa: E402
from telemetry.ui import CSS, build_ui  # noqa: E402

app = gr.mount_gradio_app(
    create_api(), build_ui(), path="/",
    theme=gr.themes.Soft(primary_hue="sky", neutral_hue="slate"),
    css=CSS, max_file_size="1mb", show_error=False,
)
