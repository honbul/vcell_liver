# PaperA v26 Lab Meeting — Review4d (EN) change log

Base: Review4c_EN (43 slides). Result: 44 slides = 21 main + appendix divider + A1–A22.

## Slide 3 — background rewritten again
- Removed the 24-square strip comparison (abstract, large, forced the text into narrow wrapped columns).
- Top: four one-line rows, full width — Purpose / Usual approach [1–9] / Limit [10], [11–14] / This study (accent).
- Bottom: compact schematic trade-off for one new tumor (x: tumor cells needed, y: accuracy for each drug):
  RNA only (few cells, lower accuracy) → dashed lift → This study (RNA + 5 tested drugs); Test every drug (many cells, high accuracy).
  Right of it, the question: "Can a few tested drugs raise accuracy for the other drugs without needing many tumor cells?"
- Notes rewritten in plain language.

## New slide 20 — "What this study adds, and its limits"
- Claim (one sentence): in retrospective pan-cancer 2D screens, a few measured responses from a new sample add drug-specific information that RNA alone misses.
- Why it matters: practical middle setting · controls for broad sensitivity (matched K = 0, B2) · assay design follows the goal.
- Limitations: retrospective · in vitro, fixed drug libraries · reduced-well 2D only, wells exclude RNA-seq · HCC exploratory.
- Wording follows Manuscript Discussion (paragraphs 1–2, 4, limitations paragraphs).

## Other
- Key findings (slide 19): Scope line removed (now covered on slide 20); notes point to the next slide.
- Outline Discussion line: "Key findings, contributions and limitations, next steps".
- Manuscript review and next steps moves to slide 21. MAIN_COUNT 20 → 21; appendix slides shift by +1 (all appendix links regenerated via AP()).
- Checks: validate PASSED · 40 internal links, 0 mismatches · no widows on changed slides.

## Revision 2: slide 7 drug-response lane in plain words
- The four arrowed steps implied an order that has no meaning (sign and averaging commute; masking is a rule, not a step), and the bold "Signed" box had no special reason to be emphasized.
- Replaced with five unordered, equally weighted items under "Drug-response values: preprocessing":
  Value used (published AUC; LIMORE activity area) · Repeats (averaged per sample and drug) · Direction (flipped if needed: higher = more sensitive) · Missing (left empty: not filled in, not scored) · Scale (each dataset keeps its own units).
- Added the "Scale" item explicitly: no normalization across datasets (models are trained and tested within one dataset; transfer-only 0–1 rescaling stays in notes and A2).
- The roles line (anchors = input · training folds = labels · held-out = hidden, then scored) is kept. Notes rewritten.

## Revision 3: slide 3 as a side-by-side comparison
- Removed the semicolon-joined rows and the schematic trade-off plot (axes were invented for the message; form did not fit content; it also forced the question onto three lines).
- Goal line (one line): "Pick the drugs each tumor responds to. Even tumors of the same type differ."
- Three cards with the same structure (title · source · measured on the tumor · +/−):
  Predict from RNA [1–9] (+ no drug testing; − misses much of the response [10]) ·
  Test every drug [11–14] (+ reads the response directly; − needs more tumor cells than a sample usually gives) ·
  This study (accent; RNA + 5 drugs; + cells for only 5 drugs; + adds measured responses to the RNA input).
- Question on one line: "Can 5 tested drugs improve RNA-based prediction for the other drugs?"
- Notes rewritten to follow the cards left to right.

## Revision 4: results slides — chart fit and abbreviation keys
- Slide 12: forest of differences (Dual was the invisible zero line) → absolute per-drug ρ bars for B1 0.354 / Dual K = 0 0.359 / B2 0.473 / Dual 0.523 (marginal 95% CI), with "Dual minus this model" paired CIs in a right column. Title: "Pan-cancer: Dual had the highest per-drug ρ (0.523)". Values from Table 1 (A9).
- Slide 13: single-row forest plots → two-bar comparisons (B1 = B2 vs Dual): interaction ρ 0.403 → 0.481 (Δ +0.077 [+0.069, +0.086]); top-five recovery 3.25 → 3.32 of 5 (ΔP@5 +0.014 [+0.008, +0.018]). Plain-language metric definitions under each heading; note that B2 equals B1 on these metrics (A6). New title: "Beyond a sample-wide shift: drug-specific gain, small top-five gain".
- Slide 17: three-row forest → stage plot of GDSC2 Dual per-drug ρ: published 0.453 → recomputed full curve 0.390 → three-dose 0.370, with step and total paired CIs (−0.064 = 76%, −0.020 = 24%, total −0.084). Middle level = published − recompute step (Results 2.4). New title: "GDSC2: most of the drop came from recomputing the response, not fewer doses".
- Abbreviation keys (small text above the source line) on slides 11–19: K, Dual, Anchor-only, B0, B1, B2, B2*, B4, P@5/Precision@5, per-drug ρ, interaction ρ, λsel, w, Pl., reps, n/e.
- Slide 16: "Fail: P@5 margin / B1 superiority" → "Fail: P@5 below margin / NDCG@5 not > B1".
- Slide 18: footnote no longer repeats the B2* definition (now in the key).
- Slides 14, 15, 16, 18 kept their chart forms (multiple strata/designs/contrasts with CIs, where a forest or plate schematic fits).
- Checks: validate PASSED · 41 links, 0 mismatches.
