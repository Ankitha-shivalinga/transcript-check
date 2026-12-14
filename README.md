---
title: Transcript Check
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Transcript Check: is this document a transcript?

Space: https://huggingface.co/spaces/amreleraqi09/transcript-check
Video: https://humberital-my.sharepoint.com/:v:/r/personal/n10012818_humber_ca/_layouts/15/stream.aspx?id=%2Fpersonal%2Fn10012818_humber_ca%2FDocuments%2FShared%20Link%2FIF_transcript_check_Demo_final.mp4&share=cQrZ42h_sy9mTrECA20Gqv66EgUCcLui627JOuFpmq0N8B2RKw
Model card: `registry/v0001/MODEL_CARD.md` (the shipped version)

AIGC 5005 Final Project (Capstone Feasibility Prototype), team Insight Flow AI.

## What it does

Transcript Check scores how likely one uploaded page image is an academic transcript, from 0 to 1.
It is a feasibility prototype for HRPA: can pretrained models tell transcripts from other documents,
without fine-tuning the backbone, accurately enough and in under 5 seconds on a laptop CPU? It does
not check whether a transcript is authentic. Scope and success criteria are in SCOPE.md.

## Team

| Member | GitHub | Part | Files owned |
| --- | --- | --- | --- |
| Ankitha Shivalinga | Ankitha-shivalinga | P1 Data and scope | SCOPE.md, DATA.md, `data.py`, `synth.py`, data tests |
| Yule Kwon | yule-k | P2 Config, tracking, baselines, classical model | `config.py`, `tracking.py`, `ocr.py`, `baselines.py`, `classical.py`, `score.py` and their tests |
| Gurleen Sran | srangurleen-cnd | P3 Hugging Face models, evaluation, CLI | `hf_common.py`, `hf_image.py`, `hf_text.py`, `evaluate.py`, `cli.py`, CHOICE_RULE.md and their tests |
| Amr Mohamed | amr7772 | P4 Registry, model card, predictor, app, deployment | `registry.py`, `card.py`, `predictor.py`, `app_check.py`, `app.py`, `packages.txt`, the Space and their tests |

## How to run it

```bash
git clone https://github.com/Ankitha-shivalinga/transcript-check.git
cd transcript-check
conda env create -f environment.yml
conda activate transcript-check
tesseract --version                 # the OCR program, installed by environment.yml
```

If you already have the environment, update it after pulling changes to environment.yml:
`conda env update -f environment.yml`.

**Windows: Tesseract cannot find `eng.traineddata`.** Conda installs the language files in the
environment's `share\tessdata` folder, but Tesseract may not look there. Set the environment variable
`TESSDATA_PREFIX` to that folder (for example
`C:\Users\<you>\miniconda3\envs\transcript-check\share\tessdata`), then check that
`tesseract --list-langs` lists `eng`. macOS needs no extra step.

Build the data, then run the one training command:

```bash
python -m transcript_check.data       # 1,200 pages: 400 MERIT + 800 drawn (data/stub/ has a 20-page sample)
python -m transcript_check.cli        # scores every approach, chooses, scores test once, saves a version
python -m transcript_check.cli --explore   # validation rows only: no test scores, no new version
```

The full run writes `reports/results.csv`, `reports/final.json` and a new folder in `registry/`.
Then start the app (see Running the app) and run the tests:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Configuration

Settings live in `configs/base.yaml`, not in the code. Precedence, from weakest to strongest:
defaults in `config.py` < `configs/base.yaml` < `TCHECK_*` environment variables < overrides passed
in code. For example, `TCHECK_N_MERIT=100` builds a smaller data set. Copy `.env.example` to `.env`
for local secrets; `.env` is ignored by Git. Only `HF_TOKEN` is used, to push to the Space.

## Data and split

All 1,200 pages are synthetic: 400 MERIT grade reports (`de-Rodrigo/merit`, MIT licence) and 800
pages we draw with `synth.py`. Every page is greyscale and resized to the same size, so colour and
size do not give away the label. The split is made once with seed 42 and grouped by school template,
so no template is in two splits: train 687, validation 272, test 241. The model sees only the image
(and its OCR text); `source`, `kind` and `group_id` are never features. Details in DATA.md.

## Experiments

We compared two baselines (majority
class, keyword rule) with three models: TF-IDF + logistic regression on OCR text, a frozen DiT image
model with a logistic-regression head, and a frozen MiniLM text model with the same head. Each runs
on seeds 42, 43 and 44. The choice rule was written before any scoring (CHOICE_RULE.md): best mean
validation F1 for the transcript class, anything within 0.01 is tied, ties go to the higher
cross-source recall (only if validation precision is at least 0.80), then to the faster model. The
test rows are scored once, for the chosen model only. Results are in `reports/results.csv`.

The three models tied at validation F1 1.000 (keyword rule 0.919, majority 0.000). The DiT image
model won on cross-source recall (0.206, against 0.120 for MiniLM and 0.000 for the classical
model) and is also the fastest (0.41 s per upload). On the 241 test pages, scored once, it reached
F1 0.996 with no false alarms and one missed transcript. Details and two error-analysis findings
are in REPORT.md.

## Versions

`registry/` holds one folder per saved version (`v0001`, `v0002`, ...), each with `model.joblib`,
`metadata.json` and `MODEL_CARD.md`. Saving never overwrites a folder, and loading checks the model
file against the SHA-256 in `metadata.json`, so an edited or damaged file is refused. The version
that ships is `v0001` (the DiT image model), named in `reports/final.json`. Load only the versions in this
repository; do not load model files that someone sends you. For the Hugging Face models only the
small logistic-regression head is saved; the backbone is downloaded when the app starts.

## Running the app

The app loads one saved version. Two environment variables pick it:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ROOT` | `registry` | folder that holds the versions |
| `MODEL_VERSION` | newest version | for example `v0001` |

```bash
MODEL_VERSION=v0001 python app.py        # then open http://127.0.0.1:7860
```

If the version does not exist, the app stops with one line that lists the versions it found. A bad
upload (no file, not an image, too small) gets a plain message instead of a traceback.

To check a version and time one upload (OCR included):

```bash
python -m transcript_check.app_check --image data/stub/images/x0001.png
```

This writes `reports/app_check.txt`: the start-up line, the prediction and its time, the message for
a bad upload, and the message for a missing version.

### The Space

The Space runs on the free ZeroGPU hardware, which is what Hugging Face gives free Gradio Spaces.
The model runs on CPU; `app.py` declares one empty `@spaces.GPU` function only because that hardware
will not start without one. ZeroGPU runs Python 3.10 or 3.12, and our pinned packages need 3.11 or
newer, so the block at the top of this file asks for 3.12 (the conda environment uses 3.11). The
Space's `requirements.txt` pins `torch==2.13.0`, the newest version ZeroGPU accepts, instead of
2.15.0; everything else matches this repository. The shipped version is set under the Space's
Settings > Variables (`MODEL_VERSION`). To update the Space after a merge:

```bash
git remote add space https://huggingface.co/spaces/amreleraqi09/transcript-check
git push space main
```

## Tests

Each member tests their own module: data and split (`test_data.py`), config, OCR, baselines,
classical model and tracking (`test_config.py`, `test_ocr.py`, `test_baselines.py`,
`test_classical.py`, `test_tracking.py`, `test_score.py`), Hugging Face models and evaluation
(`test_models.py`, `test_evaluate.py`, `test_run.py`), and the registry, card, predictor and app
(`test_registry.py`, `test_card.py`, `test_predictor.py`, `test_app.py`). The tests run on the
20-page stub and tiny stand-in backbones, so they need no download.

## Limitations

- Every page is synthetic, from one public set and our own drawings, with one split. Scores on real
  uploads may be lower.
- The label comes from how each page was made, not from a person checking it.
- Trained on drawn pages only, the shipped model recognised 21% of the MERIT transcripts
  (cross-source recall 0.206 in `reports/final.json`), so it can miss a transcript layout it has not seen.
- It does not check authenticity or forgery, and it reads English pages only.
- The free Space sleeps when no one uses it, so the first visit can take a minute.

## Working together

Work on a branch, open a pull request, and get one teammate to review it before merging into `main`.
Commit from your own GitHub account.

## Sources

- MERIT dataset, `de-Rodrigo/merit` on Hugging Face, MIT licence.
- AI assistants: parts of the code were drafted with Claude (Anthropic) and reviewed by the member who owns that part.
