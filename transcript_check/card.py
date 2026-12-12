"""A short model card (MODEL_CARD.md) for each saved version.

The card is written from metadata.json only, so it can never say something the
saved files do not back up. Missing fields are shown as "not recorded".
"""

from pathlib import Path

CARD_FILE = "MODEL_CARD.md"
MISSING = "not recorded"

INTENDED_USE = (
    "Scores how likely one uploaded page image is an academic transcript, "
    "as a first check before a person looks at it. It is a feasibility "
    "prototype for a course project, not a production screening tool."
)
LIMITS = [
    "Trained and tested only on synthetic pages (MERIT and pages we drew), so "
    "scores on real uploads may be lower.",
    "Labels come from how each page was made, not from a person checking it.",
    "It does not check whether a transcript is authentic or forged.",
    "English pages only; the OCR step uses Tesseract with the 'eng' language.",
]


def _value(meta, key):
    value = meta.get(key)
    if value is None or value == "" or value == {}:
        return MISSING
    return value


def _metrics_table(metrics):
    if not isinstance(metrics, dict) or not metrics:
        return f"Metrics: {MISSING}\n"
    lines = ["| Metric | Value |", "| --- | --- |"]
    for name, value in metrics.items():
        shown = f"{value:.3f}" if isinstance(value, float) else str(value)
        lines.append(f"| {name} | {shown} |")
    return "\n".join(lines) + "\n"


def make_card(meta):
    """The model card as Markdown text."""
    version = _value(meta, "version")
    inputs = []
    if meta.get("uses_image"):
        inputs.append("the page image")
    if meta.get("uses_text"):
        inputs.append("the OCR text of the page")
    reads = " and ".join(inputs) if inputs else MISSING

    parts = [
        f"# Model card: Transcript Check {version}\n",
        "## Model\n",
        f"- Approach: {_value(meta, 'approach')}",
        f"- Model class: {_value(meta, 'model_class')}",
        f"- Backbone: {_value(meta, 'backbone')}",
        f"- Reads: {reads}",
        f"- Decision threshold: {_value(meta, 'threshold')}",
        f"- Created: {_value(meta, 'created')}",
        f"- Git commit: {_value(meta, 'git_commit')}",
        f"- Data fingerprint: {_value(meta, 'fingerprint')}\n",
        "## Intended use\n",
        INTENDED_USE + "\n",
        "## Results\n",
        _metrics_table(meta.get("metrics")),
        f"Baselines: {_value(meta, 'baselines')}\n",
        f"Tied with: {_value(meta, 'tied')}\n",
        "## Limits\n",
        "\n".join(f"- {line}" for line in LIMITS) + "\n",
        "## Files\n",
        f"- {_value(meta, 'model_file')} (SHA-256 {_value(meta, 'model_sha256')})",
        "- metadata.json holds every setting and library version used.\n",
    ]
    return "\n".join(parts)


def write_card(folder, meta):
    """Write MODEL_CARD.md into a version folder and return its path."""
    path = Path(folder) / CARD_FILE
    path.write_text(make_card(meta), encoding="utf-8")
    return path
