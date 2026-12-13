# Transcript Check: feasibility report

Team Insight Flow AI, AIGC 5005 Final Project. Written for HRPA. Every number below must match a
file in this repository (`reports/`, `registry/`, DATA.md).

## Summary

[TODO P2, written last: the verdict (feasible, feasible with conditions, or not feasible as stated)
in three sentences with the key numbers.]

## Problem and capstone link

[TODO P2]

## Data availability and quality

[TODO P1]

## Approach and why

[TODO P3: split, columns in or out, what we compared and why we chose.]

## Baseline and final results

[TODO P3: baseline beside every approach, the spread over seeds, the test score scored once, two
error-analysis findings.]

## Deployment

**Which version ships.** The app serves one saved version from `registry/`: `[v000N]`, the
`[hf_image_dit]` model chosen by the full run (see `reports/final.json`). Its model card is
`registry/[v000N]/MODEL_CARD.md`. Every version folder holds three files: the model
(`model.joblib`), `metadata.json` (settings, data fingerprint, scores, library versions) and the
model card. For the image model we save only the small logistic-regression head. The DiT backbone
is not copied into the repository; it is downloaded from Hugging Face the first time the app starts.

**How a stranger starts it.** The public Space is at https://huggingface.co/spaces/amreleraqi09/transcript-check. Nothing needs installing:
open the page, upload a PNG or JPG of one page and press Check. To run it on a laptop:

```bash
git clone https://github.com/Ankitha-shivalinga/transcript-check.git
cd transcript-check
conda env create -f environment.yml
conda activate transcript-check
MODEL_VERSION=[v000N] python app.py      # then open http://127.0.0.1:7860
```

`MODEL_ROOT` (default `registry`) and `MODEL_VERSION` (default: the newest version) choose what
loads. On the Space both are set as variables, so the version that ships is written down in one
place and does not change when someone saves a new version.

**What the Space needs.** Free Gradio Spaces run on Hugging Face's ZeroGPU hardware. Our model
runs on CPU, but that hardware forced two settings on the Space: Python 3.12 (ZeroGPU offers 3.10
or 3.12, and our pinned packages need 3.11 or newer) and `torch==2.13.0` instead of the repo's
2.15.0, because ZeroGPU accepts nothing newer. Every other package is pinned to the same version
as the repo. `packages.txt` installs Tesseract, which the text models need for OCR.

**Safety checks built in.** Saving never overwrites a version: each save makes a new folder.
Loading checks the model file against the SHA-256 stored in `metadata.json` and refuses a file
that was changed or damaged. If `MODEL_VERSION` names a version that does not exist, the app
stops with one line that lists the versions it found instead of a traceback. A bad upload (no
file, a file that is not an image, an image smaller than 64 pixels) gets a plain message, and so
does any other error during scoring; the details go to the log only.

**Speed.** One upload takes `[x.xx]` seconds on the Space's free CPU after the first request,
OCR included, against our limit of 5 seconds. On validation rows the evaluation measured
`[0.478]` seconds per prediction for this model. The first request after the Space wakes up is
slower because the backbone loads; the app scores one blank page at start-up so that this wait
happens before the first visitor. The full record is in `reports/app_check.txt`: the line the
app prints on start, one prediction with its time, the message for a bad upload and the message
for a missing version.

**Limits of the deployment.** The free Space sleeps after a period without visitors, so the first
visit can take up to a minute while it restarts. The app accepts one page at a time and does not
store uploads. It was trained on synthetic pages only, so the page tells visitors not to upload
real personal documents and to treat the score as a first check, not a decision.

## Technical risks that remain

[TODO P1 and P3: a table of evidence, likelihood, damage and what we do in the first three weeks of
the capstone.]

| Risk | Evidence | Likelihood | Damage | First three weeks of the capstone |
| --- | --- | --- | --- | --- |
| | | | | |

## Plan for the capstone

[TODO P2: what to build next, what data to ask for, what result would change the verdict.]

## Team and sources

| Member | Part |
| --- | --- |
| Ankitha Shivalinga | P1 Data and scope |
| Yule Kwon | P2 Config, tracking, baselines, classical model |
| Gurleen Sran | P3 Hugging Face models, evaluation, CLI |
| Amr Mohamed | P4 Registry, model card, predictor, app, deployment |

- MERIT dataset, `de-Rodrigo/merit` on Hugging Face, MIT licence.
- Pretrained models: `microsoft/dit-base-finetuned-rvlcdip` and
  `sentence-transformers/all-MiniLM-L6-v2` on Hugging Face.
- [TODO all: AI assistants used, and anything else we did not write.]
