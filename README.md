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
tesseract --version        # the OCR program, installed by environment.yml
```

If you already have the environment, update it after pulling changes to environment.yml:
```
conda env update -f environment.yml
```
**Windows: Tesseract cannot find `eng.traineddata`.** Conda installs the language files in the environment's `share\tessdata` folder, but Tesseract may not look there. Set the environment variable `TESSDATA_PREFIX` to that folder (for example `C:\Users\<you>\miniconda3\envs\transcript-check\share\tessdata`), then check that `tesseract --list-langs` lists `eng`. macOS needs no extra step.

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
