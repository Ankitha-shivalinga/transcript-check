---
title: Transcript Check
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---

# Transcript Check

A Gradio app that scores how likely an uploaded document page is a transcript.
AIGC 5005 Final Project (Capstone Feasibility Prototype), team Insight Flow AI.

## Team

| Member | GitHub | Part |
| --- | --- | --- |
| Ankitha Shivalinga | Ankitha-shivalinga | P1 Data and scope |
| Yule Kwon | yule-k | P2 Config, tracking, baselines, classical model |
| [TODO] | [TODO] | P3 Hugging Face models, evaluation, CLI |
| Amr Mohamed | amr7772 | P4 Registry, model card, predictor, app, deployment |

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

## Running the app

The app loads one saved version from the registry. Two environment variables pick it:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ROOT` | `registry` | folder that holds the versions |
| `MODEL_VERSION` | newest version | for example `v0001` |

```bash
MODEL_VERSION=v0001 python app.py        # then open http://127.0.0.1:7860
```

If the version does not exist, the app stops with one line that lists the versions it found.
On the Space, both variables are set under Settings > Variables.

Each version folder (`registry/v0001/`) has `model.joblib`, `metadata.json` and `MODEL_CARD.md`.
Saving always makes a new folder, and loading checks the model file against the SHA-256 in
`metadata.json`, so an edited or damaged file is refused. For the Hugging Face models only the
small logistic-regression head is saved; the backbone is downloaded when the app starts, so the
first prediction after a cold start is slow.

To check the deployed version and time one upload (OCR included):

```bash
python -m transcript_check.app_check --image data/stub/images/x0001.png
```

This writes `reports/app_check.txt`: the start-up line, the prediction and its time, the message
for a bad upload, and the message for a missing version.

## Deployment

The Space runs on free CPU hardware. `packages.txt` installs Tesseract, and `requirements.txt`
installs the CPU build of torch. To update it:

```bash
git remote add space https://huggingface.co/spaces/<user>/transcript-check
git push space main
```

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
