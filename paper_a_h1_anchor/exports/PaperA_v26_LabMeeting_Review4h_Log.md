# PaperA v26 Lab-meeting deck — Review4h change log

Base: `PaperA_v26_LabMeeting_Review4g_EN.pptx` (45 slides).
Result: `PaperA_v26_LabMeeting_Review4h_EN.pptx` / `.pdf` (47 slides).

Request: the deck introduced anchors but never said how the five drugs are
chosen or how they are used. Rather than scattering notes across existing
slides, add one plain-language slide in the Introduction and one detailed
slide in the Methods.

## New slides

### Slide 7 (Introduction) — "Where the five anchor drugs come from"

Three-step flow, then two short notes and a takeaway.

| Element | Content |
| :--- | :--- |
| Step 1 | Reference screens — hundreds of cell lines, every drug already measured |
| Step 2 | Choose five anchor drugs from the reference data alone, before any new sample arrives; 68-drug strip with the five anchors highlighted |
| Step 3 | A new sample — measure only those five drugs; baseline RNA + 5 responses → predict the remaining drugs |
| Note 1 | "The same five drugs for every sample": a new sample does not pick its own anchors |
| Note 2 | "Why the choice is repeated in this study": choosing and testing must use different samples, so selection is redone inside each training split (slide 11) |
| Takeaway | The anchors are an assay design decision made in advance, not a per-sample choice |

Source line: Methods 4.1–4.2 · how the five are selected: slides 10–11 · model inputs: slide 6.

### Slide 11 (Methods) — "Which drugs become anchors, fold by fold"

| Element | Content |
| :--- | :--- |
| Subtitle | 3 outer folds per screen, split by cell line · CTRPv2 622 · GDSC2 680 · PRISM20Q2 430 lines · choices use the training folds only |
| Diagram | 68 drugs → (8 candidate anchors | 60 scored drugs) → (5 measured anchors, K = 5 | 3 unused candidates) |
| Why 8 are set aside | The same 60 drugs are scored at every budget K = 0, 1, 3, 5, 8 |
| Table | Anchors selected in each fold, CTRPv2 Dual: fold 0 greedy (RNA residual) ceranib-2 · leptomycin B · topotecan · ciclopirox · rapamycin; fold 1 greedy (Dual utility) ceranib-2 · topotecan · PD318088 · rapamycin · leptomycin B; fold 2 greedy (Dual utility) MLN2238 · rapamycin · 17-AAG · GDC-0941 · 1S,3R-RSL-3 |
| What follows | Anchors differ by fold (rapamycin 3/3; ceranib-2, leptomycin B, topotecan 2/3; folds 0 and 2 share only rapamycin) · chemically diverse (mean pairwise Tanimoto 0.916–0.925) · the evidence is about the selection procedure, not one fixed five-drug panel · in use, the procedure is fitted once to the full reference to fix one panel |

Source line: Methods 4.1–4.2 · Supplementary Table S5 · fold structure, policies and counts: A3 · selected vs random anchors: A18.

## Source of every value on the two new slides

| Value | Source |
| :--- | :--- |
| CTRPv2 622 / GDSC2 680 / PRISM20Q2 430 lines | Manuscript Results (Supplementary Table S2 per-screen counts) |
| 3 outer folds by deterministic hashing of cell lines; tissues not held out | Methods 4.1 |
| 8 candidate anchors per fold, training-derived, reused from the earlier benchmark; 60 scored drugs | Methods 4.1; Supplementary Methods S3 |
| Inner CV orders the 8 candidates; first five measured at K = 5 | Methods 4.2 |
| CTRPv2 per-fold anchors and policies | `tables/H1V2_SELECTED_ANCHORS_MOA.tsv` (study CTRPv2, modality dual, ranks 1–5); policy names shortened from RNA-Residual-Greedy / Supervised-Greedy-Dual |
| Recurrence counts (rapamycin 3/3; ceranib-2, leptomycin B, topotecan 2/3) | Same TSV; matches Supplementary Table S5 |
| Mean pairwise Tanimoto diversity 0.916–0.925 | Supplementary Table S5 caption |
| Deployment fits Stage 1 once to the complete reference atlas to define a single five-drug panel | Methods 4.2, final sentence |

## Renumbering (no content change)

Two inserted slides shift the main deck from 22 to 24 slides; the appendix
divider and A1–A22 follow. Old → new: slides 1–6 unchanged, 7–9 → 8–10,
10–22 → 12–24. `MAIN_COUNT` 22 → 24 in `helpers_en7.js`, so every `AP(n)`
appendix link moves with it. Updated references:

- Slide 2 outline, Introduction line: added "where the anchors come from".
- Slide 4 source: data slide 9, predictor 10, comparators 12, results 15–16.
- Slide 5 link "Metrics: slide 13"; notes "slides 12 and 13".
- Slide 6 notes: "Comparators are on slide 12".
- Slide 8 track links: Slides 14–17, Slide 21, Slides 18–20, Slide 21; source line data 9, selection 10–11, comparators and metrics 12–13.
- Slide 22 notes: "slides 15 and 16".
- A3 source: "(slide 9)".
- A19 answer links: Slide 16, Slide 21, Slide 14.
- `linkcheck7.py` appendix offset 23 → 25.

## Verification

- `validate.py`: All validations PASSED.
- `linkcheck7.py`: 47 links, 0 mismatches.
- `wrapcheck.py`: only the known intentional warning on slide 9 (the
  "CTRPv2 · GDSC2 · / PRISM20Q2" table cell) plus one balanced two-line wrap
  on slide 11; no new widows.
- Slides 7, 8 and 11 inspected in the rendered PDF: no overflow, overlap or
  collision with the source line.
- PDF: 47 pages.

Review4g is unchanged and remains available.
