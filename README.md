# Transcript Check

A Gradio app that scores how likely an uploaded document page is a transcript.
AIGC 5005 Final Project (Capstone Feasibility Prototype), team Insight Flow AI.

## Team

| Member | GitHub | Part |
| --- | --- | --- |
| Ankitha Shivalinga | Ankitha-shivalinga | P1 Data and scope |
| Yule Kwon | yule-k | P2 Config, tracking, baselines, classical model |
| [TODO] | [TODO] | P3 Hugging Face models, evaluation, CLI |
| [TODO] | [TODO] | P4 Registry, predictor, app, deployment |

## Install

```bash
conda env create -f environment.yml
conda activate transcript-check
```

## Data

```bash
python -m transcript_check.data --stub   # 20-page sample in data/stub/ (already committed)
python -m transcript_check.data          # full data: 400 MERIT + 800 synthetic pages
```

See DATA.md for sources, licences and the split.

## Checks

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Links

- Space: [TODO]
- Demo video: [TODO]

## Working together

Work on a branch, open a pull request, and get one teammate to review it before merging into `main`.
Commit from your own GitHub account.

## Sources

- MERIT dataset, `de-Rodrigo/merit` on Hugging Face, MIT licence.
- AI assistants: parts of the code were drafted with Claude (Anthropic) and reviewed by the member who owns that part.
