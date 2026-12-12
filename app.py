"""Transcript Check: upload one page, get the chance it is a transcript.

Run locally:      python app.py
Pick a version:   MODEL_ROOT=registry MODEL_VERSION=v0001 python app.py
On the Space, MODEL_ROOT and MODEL_VERSION are set as Space variables.
"""

import sys

import gradio as gr

from transcript_check.predictor import InputError, Predictor
from transcript_check.registry import DamagedModelError, VersionNotFoundError

TITLE = "Transcript Check"
# Always show the light theme, whatever the visitor's system setting is.
LIGHT_MODE = "() => document.body.classList.remove('dark')"
INTRO = (
    "Upload an image of **one page** (PNG or JPG). The app gives the chance that the "
    "page is an academic transcript. It was trained on synthetic pages only, so treat "
    "the score as a first check, not a decision. Do not upload real personal documents."
)


def classify(predictor, upload):
    """Markdown answer for one upload. Bad input gives a clear message, never a traceback."""
    try:
        score, seconds = predictor.timed_predict(upload)
    except InputError as err:
        return f"**Could not score this file.** {err}"
    label = predictor.label(score)
    return (
        f"## {label.capitalize()}\n"
        f"Chance it is a transcript: **{score:.0%}** (score {score:.3f}, "
        f"threshold {predictor.threshold})\n\n"
        f"Model version {predictor.version}, scored in {seconds:.2f} s."
    )


def build_demo(predictor):
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}\n{INTRO}")
        with gr.Row():
            upload = gr.File(label="Page image", file_types=None)
            answer = gr.Markdown()
        gr.Button("Check", variant="primary").click(
            lambda f: classify(predictor, f), inputs=upload, outputs=answer
        )
        gr.Markdown(f"<small>{predictor.describe()}</small>")
    return demo


def load_predictor():
    """The predictor named by MODEL_ROOT / MODEL_VERSION, or exit with a clear message."""
    try:
        return Predictor.from_env()
    except (VersionNotFoundError, DamagedModelError) as err:
        sys.exit(f"Transcript Check cannot start: {err}")


if __name__ == "__main__":
    predictor = load_predictor()
    print(predictor.describe(), flush=True)
    build_demo(predictor).launch(theme=gr.themes.Default(), js=LIGHT_MODE)
