# SCOPE: Transcript Check

Written by the group before building, and merged by pull request before any model code. Items marked [TODO] need the team before this is merged.

## Team

Four members, own problem, built to pitch to HRPA (Human Resources Professionals Association).

| Member | GitHub username | Part |
| --- | --- | --- |
| Ankitha Shivalinga | Ankitha-shivalinga | P1 Data and scope: SCOPE.md, DATA.md, `data.py`, `synth.py`, data tests |
| Gurleen Sran | srangurleen-cnd | P3 Hugging Face models, evaluation, CLI |
| Yule Kwon | yule-k | P2 Config, tracking, baselines, classical model: `config.py`, `tracking.py`, `ocr.py`, `baselines.py`, `classical.py` and their tests |
| Amr Mohamed | amr7772 | P4 Registry, model card, predictor, app, deployment |

## Problem and user

A membership coordinator at a professional association receives applications with uploaded supporting documents. Before reviewing an application, she needs to know whether each file is a transcript or something else, such as a school letter, a course registration or a résumé. Today she opens every file by hand and sorts them herself. Transcript Check gives each upload a score, so she opens the likely transcripts first and asks the applicant to resubmit when a file is clearly something else.

## Decision it supports

The coordinator decides which files to open first and whether to ask an applicant for a transcript. A missed transcript (scored low) can lead to a wrong request to resubmit, which delays the application and annoys the applicant. A false alarm (a letter scored high) costs a few seconds of the coordinator's time. Missing a transcript costs more, so recall on the transcript class matters most. The score only ranks files. A person still makes every decision.

## Task and target

Binary image classification of one uploaded page: transcript (1) or not a transcript (0). The output is a score from 0 to 1. The label comes from how each document was built, not from a person's judgement. MERIT pages are school grade reports, so they are labelled 1. Pages we draw ourselves get their label from the kind of document drawn (`transcript` is 1, every other kind is 0). The team set this definition. A transcript is any record that lists courses or subjects with a grade for each, whatever its title ("Grade Report" and "Statement of Grades" count). A page that mentions a GPA or lists courses without a grade for each is not a transcript.

## Data

- **Positives:** MERIT (`de-Rodrigo/merit`, config `en-digital-seq`), a fully synthetic set of school grade reports, MIT licence. We stream the first 400 pages of the train split, so only those pages are downloaded.
- **Positives and negatives we draw:** `synth.py` draws 200 transcripts and 600 non-transcripts with invented schools, names and courses. 60% of the negatives are hard negatives (school letters that mention a GPA, course registrations, enrolment verifications, tuition statements). The rest are easy (résumés, cover letters, invoices).
- **Getting it:** `python -m transcript_check.data` rebuilds everything the same way for every member. Images are not committed.
- **Known at prediction time:** only the page image. `source`, `kind` and `group_id` describe how a page was made and are never model inputs.
- **Privacy:** no real person or document. No real transcripts and no HRPA data. The public HRPA list of required documents was used only to choose the negative kinds.
- **Proof that we opened it:** full build with seed 42: 1,200 rows, 7 columns, 275 groups (10 MERIT, 265 drawn), 600 transcripts and 600 non-transcripts. Split: train 687, val 272, test 241. MERIT pages are 1654 × 2339 with a `ground_truth` JSON of subjects and grades. First rows:

```
doc_id  path                   label  source  kind        group_id                    split
m0001   data/images/m0001.png  1      merit   transcript  merit-number-y9             train
m0002   data/images/m0002.png  1      merit   transcript  merit-letter+number-y10+y9  train
m0003   data/images/m0003.png  1      merit   transcript  merit-number-y11            train
```

## Success

- **Measure:** F1 and recall for the transcript class on the validation rows, over three seeds, reported as the mean and range. The test rows are scored once, for the chosen model only.
- **Baselines to beat:** always the commonest label (F1 of 0), and a keyword rule on OCR text ("transcript", "grade", "GPA", "credits").
- **Worth continuing:** recall of at least 0.90 at a precision of at least 0.80, and an F1 at least 0.05 above the keyword rule on the hard negatives. Hard negatives are where the keyword rule should fail, so they show whether a model adds anything.
- **Not feasible as stated:** no model beats the keyword rule on hard negatives, a model trained on our drawn pages falls apart on MERIT pages, or one prediction takes more than 5 seconds on a laptop CPU.

## Deployment

A Gradio page on a public Hugging Face Space, since all the data is public or synthetic. The coordinator uploads one page image and gets a score and a label.

## Risks

| Risk | Fallback |
| --- | --- |
| Synthetic pages differ from real transcripts, so scores are too optimistic | Score MERIT and our drawn pages separately, train on one source and test on the other, and state the gap as a limit |
| Easy negatives make every model score near 100% | Report the hard negatives as their own segment and judge success on them |
| The same template in train and test inflates scores | Split by `group_id` (school template), so no group is in two splits |
| OCR plus the model takes more than 5 seconds | Use an image-only model, resize pages, or score only the top of the page |
| Labels come from how pages were built, not from a person | State it in DATA.md and REPORT.md, and ask a sponsor for a labelled sample |

## Out of scope

Checking whether a transcript is authentic or forged (named as a next step in the report), reading grades out of a transcript, multi-page PDFs, other HRPA documents (PR cards, work permits, certificates of standing), and real applicant files.

## Capstone link

HRPA offers four registration types (Practitioner, Student, Allied Professional, and Internationally Educated Professional). In the Student type, applicants submit one of three documents: a copy of their course registration, a letter from their school, or an unofficial transcript. Our project covers only the Student type and only the transcript. It does not cover predicting whether a document is authentic, which we expect to explore in the real capstone project.
