# Transcript Check: Report

<!-- P1's sections go here, using the headings from the Team Guide. -->

## Approach and Why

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

## Baseline and Final Results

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

## Technical Risks That Remain

| Risk | Evidence | Likelihood / damage | In the first weeks of the capstone |
|---|---|---|---|
| Models trained on drawn pages do not recognise other transcript formats | Cross-source recall 0.21 (DiT), 0.12 (MiniLM), 0.00 (classical) against 0.64 for the keyword rule; drawn pages are plain text on a blank sheet, while MERIT pages have stamps, signatures and shaded headers | High / High | Ask the sponsor for approved, redacted real samples and train on them |
| Validation is too easy, so scores say little | F1 1.000 for three different models; no validation errors | High / Medium | Add harder negatives and score them separately |
| The test score may be inflated by shared MERIT school names | MERIT school names appear in both train and test (P1's note); test F1 0.996 against cross-source recall 0.21 | High / Medium | Regroup by school before trusting any test score |
| One small validation set and deterministic models | 272 validation pages; seeds give identical scores | Medium / Medium | Use grouped cross-validation |
| Text approaches depend on OCR | Text approaches take about 1.2 to 1.4 s per upload against 0.41 s for the image model | Medium / Low | Prefer the image path, or cache OCR |
| First request on the Space downloads a large model | The backbone is not stored in the registry; it downloads on first use. The app warms it up at start-up but a Space that has been asleep downloads it again | Medium / Low | Keep the space awake for the demo or use a smaller backbone |

## Deployment

<!-- P4's section goes here. -->