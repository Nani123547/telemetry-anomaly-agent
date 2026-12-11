"""Run with: python -m uvicorn app:app --host 127.0.0.1 --port 7860."""

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from telemetry.api import create_api  # noqa: E402
from telemetry.ui import ABOUT_HEAD_JS, CSS, build_ui  # noqa: E402

app = gr.mount_gradio_app(
    create_api(), build_ui(), path="/",
    head=ABOUT_HEAD_JS,
    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("DM Sans"), "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#0c1115",
        body_text_color="#e7f2f4",
        block_background_fill="#141c21",
        block_border_color="#263138",
        block_label_text_color="#adbac1",
        block_title_text_color="#e7f2f4",
        border_color_primary="#263138",
        button_primary_background_fill="#a5edc0",
        button_primary_text_color="#163729",
        button_primary_background_fill_hover="#b8f3ce",
        input_background_fill="#0c1318",
        input_border_color="#34424a",
    ),
    css=CSS, max_file_size="1mb", show_error=False,
)
