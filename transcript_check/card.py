"""A short model card (MODEL_CARD.md) for each saved version.

The card is written from metadata.json only, so it can never say something the
saved files do not back up. Missing fields are shown as "not recorded".

cli.py saves metrics as {"validation": <results row>, "test": <metrics>} and
baselines as {"validation": [<results rows>], "test": {name: <metrics>}}. A flat
dict of numbers is also accepted, so older versions still get a card.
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
    if value is None or value == "" or value == {} or value == []:
        return MISSING
    return value


def _num(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    return MISSING if value is None else str(value)


def _spread(row, name):
    """'0.987 (0.980 to 0.995)' from a results row, or the single value."""
    mean = row.get(f"{name}_mean", row.get(name))
    low, high = row.get(f"{name}_min"), row.get(f"{name}_max")
    if low is None or high is None:
        return _num(mean)
    return f"{_num(mean)} ({_num(low)} to {_num(high)})"


def _split_metrics(meta):
    """(validation row, test metrics) from either metrics layout."""
    metrics = meta.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return {}, {}
    if "validation" in metrics or "test" in metrics:
        return metrics.get("validation") or {}, metrics.get("test") or {}
    return metrics, {}


def _results(meta):
    val, test = _split_metrics(meta)
    if not val and not test:
        return f"Metrics: {MISSING}\n"
    lines = [
        f"Transcript class, threshold {_value(meta, 'threshold')}.\n",
        "| Rows | F1 | Recall | Precision |",
        "| --- | --- | --- | --- |",
    ]
    if val:
        lines.append(
            f"| Validation, mean of seeds (range) | {_spread(val, 'f1')} | "
            f"{_spread(val, 'recall')} | {_spread(val, 'precision')} |"
        )
    if test:
        lines.append(
            f"| Test, scored once | {_num(test.get('f1'))} | "
            f"{_num(test.get('recall'))} | {_num(test.get('precision'))} |"
        )
    extra = []
    if "cross_source_recall" in val:
        extra.append(f"- Cross-source recall: {_num(val['cross_source_recall'])}")
    if "seconds_per_prediction" in val:
        extra.append(
            f"- Seconds per prediction, OCR included: {_num(val['seconds_per_prediction'])}"
        )
    return "\n".join(lines) + "\n" + ("\n" + "\n".join(extra) + "\n" if extra else "")


def _baselines(meta):
    baselines = meta.get("baselines")
    if not baselines:
        return f"Baselines: {MISSING}\n"
    if not isinstance(baselines, dict) or not ("validation" in baselines or "test" in baselines):
        return f"Baselines: {baselines}\n"
    val_rows = {r.get("approach"): r for r in baselines.get("validation") or []}
    test_rows = baselines.get("test") or {}
    lines = [
        "| Baseline | Validation F1 | Validation recall | Test F1 | Test recall |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in list(val_rows) + [n for n in test_rows if n not in val_rows]:
        val, test = val_rows.get(name, {}), test_rows.get(name, {})
        lines.append(
            f"| {name} | {_spread(val, 'f1') if val else MISSING} | "
            f"{_spread(val, 'recall') if val else MISSING} | "
            f"{_num(test.get('f1'))} | {_num(test.get('recall'))} |"
        )
    return "\n".join(lines) + "\n"


def _data(meta):
    settings = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
    seed, n_seeds = settings.get("seed"), settings.get("n_seeds")
    seeds = (
        ", ".join(str(seed + i) for i in range(n_seeds))
        if isinstance(seed, int) and isinstance(n_seeds, int)
        else MISSING
    )
    return (
        "\n".join(
            [
                "- 1,200 single-page greyscale images, 600 transcripts and 600 other "
                "documents: MERIT grade reports (de-Rodrigo/merit, MIT licence) and pages "
                "we drew with synth.py. No real transcripts and no personal data.",
                "- Split once into train, validation and test, grouped by school or "
                "template so no group is in two splits. See DATA.md.",
                f"- Data fingerprint: {_value(meta, 'fingerprint')}",
                f"- Seeds: {seeds}",
            ]
        )
        + "\n"
    )


def _limits(meta):
    lines = list(LIMITS)
    val, _ = _split_metrics(meta)
    cross = val.get("cross_source_recall")
    if isinstance(cross, int | float):
        lines.insert(
            1,
            f"Cross-source recall is {cross:.3f}: trained on the pages we drew only, "
            f"the model found that share of the MERIT transcripts, so a new transcript "
            "layout can be missed.",
        )
    return "\n".join(f"- {line}" for line in lines) + "\n"


def make_card(meta):
    """The model card as Markdown text."""
    version = _value(meta, "version")
    inputs = []
    if meta.get("uses_image"):
        inputs.append("the page image")
    if meta.get("uses_text"):
        inputs.append("the OCR text of the page")
    reads = " and ".join(inputs) if inputs else MISSING
    tied = meta.get("tied")
    tied_text = ", ".join(tied) if isinstance(tied, list) and tied else _value(meta, "tied")

    parts = [
        f"# Model card: Transcript Check {version}\n",
        "## Model\n",
        f"- Approach: {_value(meta, 'approach')}",
        f"- Model class: {_value(meta, 'model_class')}",
        f"- Backbone: {_value(meta, 'backbone')}",
        f"- Reads: {reads}",
        f"- Decision threshold: {_value(meta, 'threshold')}",
        f"- Created: {_value(meta, 'created')}",
        f"- Git commit: {_value(meta, 'git_commit')}\n",
        "## Intended use\n",
        INTENDED_USE + "\n",
        "## Data\n",
        _data(meta),
        "## Results\n",
        _results(meta),
        "### Baselines\n",
        _baselines(meta),
        f"Tied on validation F1: {tied_text}\n",
        "## Limits\n",
        _limits(meta),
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
