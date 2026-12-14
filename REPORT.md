# Transcript Check: feasibility report

Team Insight Flow AI, AIGC 5005 Final Project. Written for HRPA. Every number below must match a
file in this repository (`reports/`, `registry/`, DATA.md).

## Summary

**Verdict: not feasible as stated.** The chosen model (DiT image model with a small logistic-regression head) scored F1 1.000 on validation and 0.996 on the 241 test pages, with one missed transcript and no false alarms, in 0.41 seconds per upload. It also beat the keyword rule on the hard negatives (F1 1.000 against 0.919). But when it was trained on our drawn pages only, it
recognised 21% of the MERIT transcripts, against 64% for the keyword rule. SCOPE.md names this case, a model trained on drawn pages that falls apart on MERIT pages, as "not feasible as stated".
The idea is worth continuing in the capstone only if a model reaches the SCOPE target on real, sponsor-approved samples.

## Problem and capstone link

A membership coordinator at HRPA receives applications with uploaded supporting documents. Before reviewing an application, the coordinator opens every file by hand to check whether it is a transcript or something else, such as a school letter, a course registration or a résumé.
Transcript Check gives each uploaded page a score from 0 to 1, so the coordinator can open the likely transcripts first and ask for a resubmission when a file is clearly something else. A person still makes every decision.

A missed transcript costs more than a false alarm: it can lead to a wrong request to resubmit, which delays the application. A false alarm costs a few seconds. So recall on the transcript class matters
most, and SCOPE.md sets the target at recall of at least 0.90 with precision of at least 0.80.

HRPA has four registration types. In the Student type, applicants submit a course registration, a school letter or an unofficial transcript. This project covers only the Student type and only the
question "is this page a transcript?". It does not check whether a transcript is authentic. We expect to explore that in the capstone.

## Data availability and quality

**What we could get.** Real transcripts identify a person, and no HRPA files could be used, so every page is synthetic. We used two sources, both public or made by us:

| Source | Pages | Label | Licence |
|---|---|---|---|
| MERIT (`de-Rodrigo/merit`, `en-digital-seq`), synthetic school grade reports | 400 | transcript | MIT |
| Drawn by our script (`synth.py`) with invented names, schools and courses | 200 | transcript | our own |
| Drawn by our script: school letters, course registrations, enrolment verifications, tuition statements (hard negatives, 360) and résumés, cover letters, invoices (easy negatives, 240) | 600 | not a transcript | our own |

That gives 1,200 single-page images, 600 of each class. `python -m transcript_check.data` downloads the MERIT pages (no login needed), draws the rest and writes `data/manifest.csv`. No images are committed. Every page is grey scale and resized to 1,400 pixels on the long side, so colour and page size give no clue to the source or label.

**How the label is defined.** The label comes from how a page was built, not from a person checking it. MERIT pages are grade reports, so they are transcripts. A drawn page is a transcript when its kind is `transcript`. A transcript is any record that lists courses with a grade for each, whatever its title. Some drawn transcripts are titled "Grade Report" or "Statement of Grades", and many hard negatives mention a GPA or list courses without grades. The label is exact for these pages. How well it carries over to real uploads is unknown.

**Split.** The split is made once with seed 42, stratified by label and source, and grouped by `group_id` (one school template), so a template never appears in two splits: train 687, validation 272, test 241. That is 57/23/20 rather than exactly 60/20/20, because whole groups must stay together. MERIT does not name the school. A first grouping that used each page's subject list put every MERIT page in a group of its own, because subjects change from student to student. We replaced it before any model was trained with the grade format and the school years a page covers, which gives 10 MERIT groups of 27 to 82 pages. These groups stand in for school templates. They are not a true school ID, so pages from one school may still sit in both train and test.

**Quality checks.** No missing values and no duplicate IDs. The data script refuses a manifest with an unknown label or split, or with one group in two splits, and 48 tests check the split sizes, both labels in every split, no group leakage and a stable fingerprint. The data fingerprint `effd1e99c56a…c656c9e` is the same in DATA.md, `reports/final.json` and the shipped model's metadata, so the results above come from this exact data.

**What the data cannot show.**
- **Drawn pages are too uniform.** They are plain text on a blank page in three layouts, while MERIT pages have logos, stamps and shaded headers. This is the gap behind the 21% cross-source recall.
- **Some formats are missing entirely:** scans, phone photos, handwriting, multi-page PDFs, other languages, and the international transcripts that matter for HRPA's internationally educated applicants.
- **The test split covers one MERIT grade format.** The 75 MERIT test pages all use plain-number grades. Letter-plus-number grades are only in train and validation, so the test score says nothing about that format.
- **No personal information.** All names, student numbers and schools are invented.

## Approach and why

**Split.** The 1,200 pages were split once into train (687 pages), validation (272) and test (241). The split is stratified by label and grouped by group_id so pages with the same group_id never appear in two splits. The test rows were scored once at the end.

**Inputs:** The models read the page image and its OCR text. The columns doc_id, path, source, kind and group_id are not used as inputs because they identify the page or its template and would leak the answer.

**What We Compared:** Two baselines and three approaches:

- *Majority baseline:* always predicts the most common label in the training rows.
- *Keyword rule baseline:* Scores a page by the share of 4 keywords found in its OCR text.
- *A. Classical:* OCR text, TF-IDF features and logistic regression.
- *B. DiT image model:* microsoft/dit-base-finetuned-rvlcdip (MIT licence) used as a frozen feature extractor with a logistic-regression head. It was trained to sort 16 document types and none of them is "transcript", so we use its embeddings, not its predictions.
- *C. MiniLM text model:* sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0 licence) on the OCR text, with a logistic-regression head.

"Frozen" means the pretrained model is never changed. Only the small head is trained and saved (about 23 KB), and the large model is downloaded from the Hugging Face Hub when it is first used. Embeddings are cached on disk, so reruns are quick.

**How We Chose:** The rule was written in CHOICE_RULE.md before any scoring and agreed with the team:

1. Only the three real models can be chosen, and only if one upload takes under 5 seconds on a laptop CPU, OCR included for the text models.
2. The best mean validation F1 sets the top. Models within 0.01 of it are tied.
3. Among tied models, the highest cross-source recall wins (trained on drawn pages only, scored on MERIT pages), but only if the model's validation precision is at least 0.80, the same bar as in SCOPE.md. Then the faster model wins.
4. The test rows are scored once, for the chosen model and the baselines only.

**Result of the Rule:** The classical, DiT and MiniLM models tied at a validation F1 of 1.000. The DiT image model was chosen because it had the highest cross-source recall (0.206, against 0.120 for MiniLM and 0.000 for the classical model). It is also the fastest (0.41 s per upload).

**Limits of the Method.** The models are deterministic, so the three seeds (42, 43, 44) give identical scores and the reported range is 0. The real uncertainty is larger than that range suggests: there is one split, and the validation set has 272 pages.

## Baseline and final results

| Approach | Val F1 | Val recall | Val precision | Cross-source recall | Seconds per upload |
|---|---|---|---|---|---|
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.000 | 1.24 |
| Keyword rule baseline | 0.919 | 1.000 | 0.850 | 0.640 | 1.42 |
| A. Classical | 1.000 | 1.000 | 1.000 | 0.000 | 1.34 |
| B. DiT image + head (**chosen**) | 1.000 | 1.000 | 1.000 | 0.206 | 0.41 |
| C. MiniLM text + head | 1.000 | 1.000 | 1.000 | 0.120 | 1.20 |

Validation scores are the mean over three seeds. Seconds are the median for one upload on a laptop CPU; the baselines and the text approaches include OCR.

**Test Rows (241 pages, scored once).**

| | F1 | Recall | Precision | Accuracy | False alarms | Missed |
|---|---|---|---|---|---|---|
| DiT image + head (chosen) | 0.996 | 0.992 | 1.000 | 0.996 | 0 | 1 |
| Keyword rule baseline | 0.419 | 0.370 | 0.484 | 0.494 | 47 | 75 |
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.506 | 0 | 119 |

The chosen model is far better than both baselines on the test rows. The keyword rule's recall falls from 1.000 on validation to 0.370 on test. Both splits contain MERIT pages (114 in validation, 75 in test), so the drop is not simply MERIT against drawn pages. The splits are grouped by group_id so the rule seems to work on some groups and not on others. We did not investigate this further.

### Error Analysis (Validation Rows)

**Finding 1: It Fails on pages from another source.** The chosen model makes no errors on the 272 validation pages (error rate 0.0 in every segment). But when trained on drawn pages only and scored on MERIT pages it had never seen, it recognised only 21% of them (MiniLM 12%, classical 0%). The simple keyword rule recognised 64%. This suggests the models learned the look of the drawn pages, not what makes a transcript. The MERIT pages look more like real documents, with stamps, signatures, headers and shaded table headers, while the drawn pages are plain text on a blank sheet, so the models have not learned what these extra features look like.

**Finding 2: Validation is too easy, so it cannot separate the models.** All three models score F1 1.000 on validation, so validation cannot tell them apart. The ten least confident predictions are all still correct (error between 0.01 and 0.10). 7 of them are transcripts and 3 are course registrations, the look-alike pages. All the course registrations are in group L2. This suggests that the drawn validation pages come from the same page generator as the training pages and look alike even though no group_id is shared, so the score says little about new formats.

**A caution about the test score:** The test F1 of 0.996 should not be read as the accuracy to expect on new formats. P1 noted that MERIT school names appear in both the training and test splits, so the model may have seen those schools. The cross-source recall of 0.21 is the better estimate of how it behaves on a format it has not seen.

## Deployment

**Which version ships.** The app serves one saved version from `registry/`: `v0001`, the
DiT image model (`hf_image_dit`) chosen by the full run (see `reports/final.json`). Its model card is
`registry/v0001/MODEL_CARD.md`. Every version folder holds three files: the model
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
MODEL_VERSION=v0001 python app.py      # then open http://127.0.0.1:7860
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

**Speed.** On the Space, the first upload after start took 2.68 seconds and the next ones took
0.06 to 0.09 seconds, against our limit of 5 seconds. The image model needs no OCR. On a laptop
CPU the evaluation measured 0.41 seconds per upload (`reports/results.csv`). When the Space starts,
the app scores one blank page so the backbone downloads and loads before the first visitor; that
warm-up took 4.9 seconds. The full record is in `reports/app_check.txt`: the line the app prints on
start, the predictions with their times, the message for a bad upload and the message for a
missing version.

**Limits of the deployment.** The free Space sleeps after a period without visitors, so the first
visit can take up to a minute while it restarts. The app accepts one page at a time and does not
store uploads. It was trained on synthetic pages only, so the page tells visitors not to upload
real personal documents and to treat the score as a first check, not a decision.

## Technical risks that remain

| Risk | Evidence | Likelihood / damage | In the first weeks of the capstone |
|---|---|---|---|
| Models trained on drawn pages do not recognise other transcript formats | Cross-source recall 0.21 (DiT), 0.12 (MiniLM), 0.00 (classical) against 0.64 for the keyword rule; drawn pages are plain text on a blank sheet, while MERIT pages have stamps, signatures and shaded headers | High / High | Ask the sponsor for approved, redacted real samples and train on them |
| Validation is too easy, so scores say little | F1 1.000 for three different models; no validation errors | High / Medium | Add harder negatives and score them separately |
| The test score may be inflated by shared MERIT schools | MERIT does not name the school, so pages are grouped by grade format and school years as a stand-in; pages from one school may still be in train and test. Test F1 0.996 against cross-source recall 0.21 | High / Medium | Regroup by school before trusting any test score |
| Labels come from how pages were made, not from a person | Every label is set by the data script; no staff member has labelled a real upload | High / High | Have HRPA staff label the sample uploads, and score the current model on them first |
| One small validation set and deterministic models | 272 validation pages; seeds give identical scores | Medium / Medium | Use grouped cross-validation |
| Text approaches depend on OCR | Text approaches take about 1.2 to 1.4 s per upload against 0.41 s for the image model | Medium / Low | Prefer the image path, or cache OCR |
| First request on the Space downloads a large model | The backbone is not stored in the registry; it downloads on first use. The app warms it up at start-up but a Space that has been asleep downloads it again | Medium / Low | Keep the space awake for the demo or use a smaller backbone |

## Plan for the capstone

**What we learned.** Our data is too uniform to separate the models. Three different models scored F1 1.000 on validation, and when we shuffled the training labels the classical model's F1 dropped to between 0.26 and 0.64, so the perfect score comes from easy data, not from a bug. The classical model's top words are course codes from our page generator, which explains its 0% recall on MERIT pages it had not seen.

**What to build next.**

1. Score the current model on real, redacted Student-type uploads before training anything new. This is the first number that says how it behaves on real files.
2. Make the split harder: group MERIT pages by school so no school is in two splits, and keep the cross-source check (train on one source, score on the other) as a standard result.
3. Add more varied pages: scans, photos taken with a phone, stamps, signatures and multi-column layouts, for both transcripts and look-alike documents.
4. Keep the image model as the main path, because it is the fastest (0.41 s) and does not need OCR. Fine-tune it only if the frozen version stays below the target on real samples.

**Data to ask HRPA for.** 100 to 200 redacted Student-type uploads, with both transcripts and the other two accepted documents (course registrations and school letters), each labelled by a staff member. We also need to know which file formats applicants upload (PDF, phone photo, scan) and how many pages a file usually has.

**What would change the verdict.**

- **Feasible:** recall of at least 0.90 at precision of at least 0.80 on the real samples, with no training on them.
- **Feasible with conditions:** the same target is reached only after training on HRPA's samples. Then HRPA must keep supplying new samples as document formats change.
- **Not feasible:** recall stays near today's 21% on real samples. Then the keyword rule plus a person checking each file is the better option.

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
- [P1] AI assistants: Claude (Anthropic) drafted `synth.py`, `data.py`, `tests/test_data.py`, the first drafts of SCOPE.md and DATA.md, and this report's data section. Ankitha Shivalinga ran every step, checked the results and reviewed all of it.
- [P2] AI assistants: Team collaboration plan and setup guide and P2's code(methodologies to be covered for the first time such as OCR, some codes)and reviewed by Yule Kwon.
- - [P3] Used AI assistance to troubleshoot and resolve coding errors encountered during the project. AI support was used to clarify errors and suggest corrections, while I reviewed and implemented the necessary changes to ensure the code worked as expected.
