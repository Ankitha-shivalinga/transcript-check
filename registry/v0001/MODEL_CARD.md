# Model card: Transcript Check v0001

## Model

- Approach: hf_image_dit
- Model class: HFImageModel
- Backbone: microsoft/dit-base-finetuned-rvlcdip
- Reads: the page image
- Decision threshold: 0.5
- Created: 2026-12-12T17:51:29
- Git commit: 8eb5b3c

## Intended use

Scores how likely one uploaded page image is an academic transcript, as a first check before a person looks at it. It is a feasibility prototype for a course project, not a production screening tool.

## Data

- 1,200 single-page greyscale images, 600 transcripts and 600 other documents: MERIT grade reports (de-Rodrigo/merit, MIT licence) and pages we drew with synth.py. No real transcripts and no personal data.
- Split once into train, validation and test, grouped by school or template so no group is in two splits. See DATA.md.
- Data fingerprint: effd1e99c56ad53625aec5fd2f2e348f397c7bd35a48f6e4102a10028c656c9e
- Seeds: 42, 43, 44

## Results

Transcript class, threshold 0.5.

| Rows | F1 | Recall | Precision |
| --- | --- | --- | --- |
| Validation, mean of seeds (range) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 |
| Test, scored once | 0.996 | 0.992 | 1.000 |

- Cross-source recall: 0.206
- Seconds per prediction, OCR included: 0.414

### Baselines

| Baseline | Validation F1 | Validation recall | Test F1 | Test recall |
| --- | --- | --- | --- | --- |
| majority | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.000 | 0.000 |
| keyword_rule | 0.919 (0.919 to 0.919) | 1.000 (1.000 to 1.000) | 0.419 | 0.370 |

Tied on validation F1: classical_tfidf, hf_image_dit, hf_text_minilm

## Limits

- Trained and tested only on synthetic pages (MERIT and pages we drew), so scores on real uploads may be lower.
- Cross-source recall is 0.206: trained on the pages we drew only, the model found that share of the MERIT transcripts, so a new transcript layout can be missed.
- Labels come from how each page was made, not from a person checking it.
- It does not check whether a transcript is authentic or forged.
- English pages only; the OCR step uses Tesseract with the 'eng' language.

## Files

- model.joblib (SHA-256 765a5e3f115d47131b7db54ef7c52d13c5449c459464240b383256bffb72b1f9)
- metadata.json holds every setting and library version used.
