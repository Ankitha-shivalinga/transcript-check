# Data card: Transcript Check

Owner: P1 (Ankitha Shivalinga). The numbers below come from the full build (`python -m transcript_check.data`, seed 42) and match `reports/data_summary.json`.

## Source and licence

| Part | Source | Licence | How we get it |
| --- | --- | --- | --- |
| Transcripts (label 1) | MERIT, Hugging Face `de-Rodrigo/merit`, config `en-digital-seq`, split `train` ([dataset card](https://huggingface.co/datasets/de-Rodrigo/merit), [code](https://github.com/nachoDRT/MERIT-Dataset)) | MIT | Streamed by `data.py`. Only the first `n_merit` pages are downloaded (400 by default). No account or token is needed |
| Transcripts and non-transcripts (labels 1 and 0) | Drawn by `transcript_check/synth.py` with Pillow's built-in font | Our own work, in this repository | Drawn by `data.py` from the seed in `configs/base.yaml` |

All counts and paths come from `configs/base.yaml`. Any of them can be replaced with a `TCHECK_` environment variable, for example `TCHECK_N_MERIT=100`.

## Kind of data

All of it is synthetic. MERIT is a published synthetic set of school grade reports. The rest are pages we generate. No real transcript, no real person and no sponsor data is used. HRPA's public list of required documents was used only to choose which non-transcript kinds to draw.

## Size and columns

The full build has 1,200 page images and 275 groups: 600 transcripts (400 MERIT pages in 10 groups, 200 drawn) and 600 non-transcripts (all drawn), with 265 groups for the drawn pages. The synthetic-only build (`--synth-only`) has 800 rows and 265 groups.

Every page is converted to grey scale and resized to 1,400 pixels on its long side. MERIT pages and drawn pages start at the same A4 size (1654 × 2339), so page size and colour do not give away the source or the label.

`data/manifest.csv` has one row per page:

| Column | Meaning | Known at prediction time? | Used? | Reason if not used |
|--------|---------|---------------------------|-------|--------------------|
| doc_id | Unique page ID (`m0001` MERIT, `s0001` drawn) | No | No | An identifier. The prefix gives away the source |
| path | Where the image is, relative to the repository | The image is | Yes, as the input | |
| label | 1 transcript, 0 not a transcript | No | Target | |
| source | `merit` or `synth` | No | No | Tells how the page was made. Used only to report scores by source |
| kind | `transcript`, `school_letter`, `course_registration`, `enrolment_verification`, `tuition_statement`, `resume`, `cover_letter`, `invoice` | No | No | It is the label in more detail, so it would leak. Used for error analysis (hard vs easy negatives) |
| group_id | School template: `synth-<kind>-L<layout>-S<school>` or `merit-<hash>` | No | No | Used only to keep a template inside one split |
| split | `train`, `val` or `test` | No | No | Made once by `data.py` |

## Label

The label comes from how each page was built, not from a person. MERIT pages are grade reports, so they are 1. A drawn page is 1 when its kind is `transcript`, otherwise 0. The team set this rule (see SCOPE.md). A transcript is any record that lists courses or subjects with a grade for each, whatever its title. Some drawn transcripts are titled "Grade Report" or "Statement of Grades", without the word "transcript". The label is exact for these pages, because we know what we drew. How well it carries over to real uploads is unknown, and that is the main limit of this data.

## Split

`data.py` makes the split once, with the seed from `configs/base.yaml`. The shares are 60% train, 20% val and 20% test. Pages are taken in strata of (label, source). Inside each stratum, whole groups are shuffled and handed to the split furthest below its target. One school template never appears in two splits, and every split gets both labels.

| Split | MERIT (1) | Drawn transcripts (1) | Drawn non-transcripts (0) | Total |
|-------|-----------|-----------------------|---------------------------|-------|
| train | 211 | 117 | 359 | 687 (57%) |
| val | 114 | 39 | 119 | 272 (23%) |
| test | 75 | 44 | 122 | 241 (20%) |

The shares are 57/23/20 rather than exactly 60/20/20. MERIT has only 10 groups of 27 to 82 pages, and a whole group has to stay in one split.

## Quality

- **Missing values:** none. Every row has every column, and `validate_manifest` refuses a manifest with missing columns, duplicate IDs, unknown labels or splits, or a group in two splits.
- **Duplicates:** each drawn page uses its own random draw. Near-duplicates are possible within one template, which is why the split is grouped.
- **Class balance:** 50/50 in the full build (600 / 600). The synthetic-only build is 25/75 (200 / 600).
- **MERIT groups:** MERIT does not name the school, and the subjects on a page change from student to student. `merit_group_id` stands in for the template with the grade format (plain numbers or letter plus number) and the school years the page covers. This gives 10 groups. A first attempt that also used the subject list put every MERIT page in a group of its own (665 groups in total), which would have let one template sit in both train and test. It was replaced before any model was trained.
- **Test coverage:** the 75 MERIT test pages come from two groups (`merit-number-y10` and `merit-number-y12`), both with plain-number grades. The letter-plus-number format is in train and val only, so the test score says nothing about that format. Use the validation rows to compare formats.
- **Looks wrong / watch for:** MERIT pages and our drawn pages look different (fonts, layout, logos). A model can learn "drawn by us" instead of "transcript". Drawn transcripts are included so `source` does not decide the label, and results should be reported by source.

## Bias and privacy

- **Missing from the data:** real scans and phone photos, handwriting, multi-page PDFs, languages other than English, and transcripts from outside the MERIT and invented school styles. International transcripts, which matter for HRPA's internationally educated applicants, are not represented.
- **Personal information:** none. Names, student numbers, schools and addresses are invented by `synth.py`. MERIT is synthetic too.

## Fingerprint

`data/fingerprint.json` holds one SHA-256 over every manifest row and the pixels of every image, plus one hash per image. It hashes pixels, not PNG bytes, so it does not change with the zlib version. Every model version stores it in its metadata.

- Synthetic-only build, seed 42: `95ffb7325011eb4b8ef7e7260caeee7b5469b898f64f4650e72c4c081f660b0c`
- Full build, seed 42 (1,200 rows): `effd1e99c56ad53625aec5fd2f2e348f397c7bd35a48f6e4102a10028c656c9e`

## Confidentiality statement

The repository holds code, settings, the manifest, the fingerprint and the 20-page stub in `data/stub/`. The full page images (`data/images/`) are not committed and are rebuilt by the data script. There is no sponsor data, no real transcript and no secret in the repository or the Space, so both can be public. No sponsor approval was needed, because no sponsor material is used.
