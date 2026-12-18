# Paper A v26 Lab Meeting — Review4c (EN): slide 3 layout + de-duplication

Base: Review4b (46 slides: 23 main + divider + A1–A22) → Review4c (43 slides: 20 main + divider + A1–A22). Review4b is kept.

## Slide 3 (background)
- Text and the comparison figure are now separate.
- **Left, three short blocks:**
  - Predict from RNA: scales, but leaves much of the variation unexplained [1–10].
  - Test drugs directly: functional readout, but full panels need more material and capacity [11–14].
  - Gap: can a few measured responses improve RNA-based prediction for the other drugs?
- **Right:** "Drug responses measured per sample". Schematic strips: RNA only (none) / full drug panel (every drug) / this study (five drugs).

## Removed or merged (duplicate information)
| Review4b slide | Action | Reason |
|---|---|---|
| 7 Study scope and evaluation design | Removed | Data tracks and train/test per analysis are already on slide 6. Transfer inputs are on slide 18. |
| 9 Within-cohort evaluation | Merged into new slide 8 | Train/held-out boxes repeated slides 5–6. The 68 = 8 + 60 drug strip and the retrospective caveat moved to slide 8. "Tissues not held out" moved to the notes. |
| 10 Anchor and predictor selection | Kept as new slide 8 | New title: "Anchors and predictor are chosen in training folds, then fixed". Card sub-lines and the takeaway (same as card 3) removed. Link line moved into the source. |
| 21 What the HCC analyses add | Removed | Restated slides 16 and 20. Its interpretation ("reference size, biology and assay changed together") now ends Key findings item 4 and its notes. The λsel A17 pointer moved to the HCC slide footnote. |

## Trimmed within slides
- **Comparators (now 9):** removed the sentence that repeated the B2 table row; kept the A5 link.
- **Pan-cancer (now 12):** the Family A line moved to the notes (already there); A4 link moved to the source.
- **Interaction/top-five (now 13):** removed sub-lines repeating slide 10 definitions and the "own axis" sentence; plots moved up.

## New main order
| # | Slide |
|---|---|
| 1 | Title |
| 2 | Outline |
| 3 | Background |
| 4 | Question |
| 5 | Inputs/outputs |
| 6 | Workflow |
| 7 | Data → inputs |
| 8 | Selection + drug panel |
| 9 | Comparators |
| 10 | Metrics |
| 11 | K budget |
| 12 | Pan-cancer |
| 13 | Interaction/top-five |
| 14 | Tissues |
| 15 | Reduced-well method |
| 16 | Reduced-well results |
| 17 | GDSC2 reconstruction |
| 18 | HCC |
| 19 | Key findings |
| 20 | Next steps |

## Renumbered references
- `MAIN_COUNT = 20`, so A1 = slide 22.
- Slide 4: metrics link → slide 10.
- Notes: "slides 9 and 10" (slide 4), "slide 9" (slide 5), "slides 12 and 13" (slide 19).
- Slide 6:
  - Results links → slides 11–14, 15–17 and 18.
  - Source → slides 7, 8 and 9–10.
- A3 source → slide 7.
- A19 links → 11, 13 and 18.
- Outline: Methods line shortened.

## Checks
- validate passed.
- 40 links, 0 mismatches.
- Only one widow remains: the accepted slide 7 table cell.
- Full 43-page render inspected.

## Revision 2: slide 3 background and slide 7 labels
- **Slide 3** now explains what a drug response is, what it is for, and why it is costly.
  - Title: "Drug responses are informative but costly to measure for every drug".
  - Left text, four blocks:
    - How it is measured: doses → viability curve → AUC.
    - What it is for: finding drugs a tumor responds to [11–14]; large screens train RNA-based predictors [1–9].
    - Limits: many wells of live tumor cells per drug, so full panels are material-limited; RNA-only leaves variation unexplained [10].
    - Gap.
  - Right, top: schematic dose–response curve with AUC (`PaperA_v26_LabMeeting_doseresp_talk.py`; illustrative, not data). Caption: "e.g. CTRPv2: 16 doses × 2 replicates = 32 wells per drug" (A2).
  - Right, bottom: "Drugs measured per sample" strips (RNA only / full panel / this study, 5 drugs).
- **Slide 7**
  - Title: "From public data to model inputs and prediction targets".
  - Lane headings: "Baseline RNA → model input" and "Drug-response values → what the model learns and predicts". Replaces "RNA input" and "Response matrix".
  - Step boxes: Published readout (AUC or activity area) → Averaged per sample and drug → Signed: higher = more sensitive → Missing values masked.
  - Bottom line: "Roles of the response values: anchors = input · training folds = labels · held-out = hidden, then scored". Replaces the units line; units are in the source line and A2.
- **Checks:** validate passed; 40 links, 0 mismatches; slides 3 and 7 rendered and inspected.

## Revision 3: slide 3 rewritten for a non-specialist audience

- Removed the dose–response/AUC schematic and the "how it is measured" block (added complexity without serving the "why").
- New title: "Why combine RNA with a few measured drug responses?"
- Top: three-step story — 1 Purpose (choose drugs per tumor) · 2 Usual approach (screens [1–9] → RNA-based prediction) · 3 Limit (RNA leaves much variation unexplained [10]).
- Bottom: one comparison, "For one new tumor: how many drugs are tested on its cells?" — RNA only (0) / Test every drug [11–14] (24, direct but material-hungry) / This study (5, RNA + 5 tested drugs → predict the rest).
- Speaker notes rewritten in plain language. Link count 40 → 39 (A2 "wells" link removed with the CTRPv2 well caption).
- `PaperA_v26_LabMeeting_doseresp_talk.py` is no longer used in the deck.
