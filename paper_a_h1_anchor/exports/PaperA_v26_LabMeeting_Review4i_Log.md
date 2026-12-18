# PaperA v26 Lab-meeting deck — Review4i change log

Base: `PaperA_v26_LabMeeting_Review4h_EN.pptx` (47 slides).
Result: `PaperA_v26_LabMeeting_Review4i_EN.pptx` / `.pdf` (47 slides).
Request: `PaperA_v26_Review4h_Anchor_Slides_Edit_Request.md` (2026-12-17).

Slide order, slide count and the CTRPv2 anchor table are unchanged. No value
was recomputed; this revision changes wording, placement and speaker notes.

## Slide 7 — Where the five anchor drugs come from

| Item | Change |
| :--- | :--- |
| 2.1 | Card 1 now reads "Hundreds of reference cell lines with measured drug-response profiles"; "every drug already measured" removed from the slide and from the notes |
| 2.2 | Lower-left box: "One fixed panel for each fitted model" / "All samples evaluated with that model use the same five anchor drugs." Lower-right box: "In this study" / "Each outer training fold selects a panel for its held-out samples (slide 11)." |
| 2.3 | Removed "Decided before any new sample arrives", "A new sample does not pick its own anchors", "panel chosen in advance" and the closing bold takeaway. Card 2 now carries the single advance-selection message: "Selected in advance from reference training data" |
| 2.4 | Card 3 sub: "… → predict responses to the other drugs"; strip caption: "responses to the other drugs are predicted" |
| Notes | Rewritten to match: reference profiles (no completeness claim), one fixed panel per fitted model, per-fold selection in this study, pointers to slides 10 and 11 |

Card 3 keeps "Measure the five selected drugs" (allowed by 4.4).

## Slide 10 — Anchors and predictor are chosen in training folds, then fixed

| Item | Change |
| :--- | :--- |
| 3.1 | Stage 1 card gained a "Selection criterion" block: "Choose the policy with the best inner-validation prediction performance." Notes add: "We compare selection policies using how well the resulting anchor responses help predict responses to the other drugs in inner validation", and keep the non-random/diagnostic-random distinction and the `NDCG@5 + λsel·ρ` objective in the detail paragraph and A3 |
| 3.2 | Removed the 68 = 8 + 60 strip, the "5 measured anchors (K = 5); 3 unused, never scored" caption and the "60-drug evaluation panel: same at every K" caption. Replaced by one link line: "Candidate pool, evaluation panel and the anchors selected in each fold: slide 11". Stage cards grew from 2.85 to 3.55 in height for the criterion block |
| — | The retrospective line and the outer-split exposure note are unchanged |

## Slide 11 — Which drugs become anchors, fold by fold

| Item | Change |
| :--- | :--- |
| 4.1 | "3 unused candidates / Never measured, never scored" → "3 candidates unused at K = 5 / Excluded from scoring at every K". Notes: "At K = 5, three candidate responses are not supplied to the predictor. At K = 8, all eight are supplied. All eight candidate drugs remain outside the evaluation panel" |
| 4.2 | "Inner CV orders the 8 candidates; the first five are measured" → "The selected policy orders the candidates; the first five are used at K = 5." Notes: inner CV chooses the policy; the selected policy is then applied to the fixed outer-fold candidate pool using the outer training data |
| 4.2 | Notes keep the pool provenance: pools were reused from the earlier benchmark, each originally built only from that outer fold's training data |
| 4.3 | Tanimoto bullet removed from the slide. Notes: "Supplementary Table S5 reports mean pairwise Tanimoto diversity of 0.916–0.925 across cohorts", stated as a multi-cohort summary, not a CTRPv2 three-fold value. No formula and no causal claim added |
| 4.4 | "68 drugs / in the screen" → "68-drug study panel"; "60 scored drugs" → "60-drug evaluation panel" (sub: "Scored in the held-out samples of this fold"); "5 measured anchors (K = 5)" → "5 anchor responses used (K = 5)"; "the same 60 drugs are scored at every budget" → "the same 60-drug evaluation panel is used at every K (0, 1, 3, 5, 8)" |
| 5.1 | Right column retitled "What the table shows" and cut to the two requested messages: "Panels varied across training folds; rapamycin appeared in all three CTRPv2 panels." and "All samples in a held-out fold used the panel chosen from its corresponding training samples." The 2/3 frequencies, the fold 0/2 overlap, the Tanimoto value and the future-use panel statement moved to the notes, the last as "For future use, the same Stage 1 procedure would be fitted once to the complete reference atlas…" |
| 5.2 | Notes source paragraph replaced: "Full fold-specific anchor identities, ranks and policy labels are available in H1V2_SELECTED_ANCHORS_MOA.tsv in the v26 reproducibility package. Supplementary Table S5 summarizes recurring and representative anchors." No path or hash on the slide |

The cohort line counts stayed on the slide (CTRPv2 622 · GDSC2 680 ·
PRISM20Q2 430) because the subtitle row still had room after the right-hand
column was cut.

## Line breaks

Card and box text was reflowed so no line breaks fall inside a drug name. The
fixed wordings from the request are kept verbatim; where one needed two lines,
the break was placed at a clause boundary ("All samples evaluated with that
model / use the same five anchor drugs."). Slide 7 card body text went from
17 pt to 15 pt and the Stage 1 criterion is 14 pt so that each fits without a
one-word last line.

## Verification

- `validate.py`: All validations PASSED.
- `linkcheck7.py`: 48 links, 0 mismatches (one new link, slide 10 → slide 11).
- `wrapcheck.py`: only the known intentional warning on slide 9 (the
  "CTRPv2 · GDSC2 · / PRISM20Q2" table cell). No widow on slides 7, 10 or 11.
- Slides 7, 10 and 11 inspected in the rendered PDF: no overflow, no overlap,
  no break inside a drug name.
- PDF: 47 pages.

Review4h is unchanged and remains available.
