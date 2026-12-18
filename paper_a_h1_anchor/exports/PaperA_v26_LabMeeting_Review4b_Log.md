# Paper A v26 Lab Meeting — Review4b (EN): two schematic slides added

Base: PaperA_v26_LabMeeting_Review4_EN.pptx (44 slides) → Review4b (46 slides). Review4 files unchanged.

## Added
- **Slide 5 (Introduction) · Inputs and outputs: RNA-only prediction vs this study**
  - Two lanes: input → model → output.
    - Conventional (B1): RNA + drug structure/targets → all drugs predicted.
    - Dual: the same inputs + 5 measured anchors → 60 queries predicted.
  - Output strip: the 68-drug pan-cancer panel (5 measured / 3 unused / 60 queries). Both models are scored on the same 60 queries.
  - Query panels for the other cohorts (LIMORE 60, LICOB 68, transfer 45) are in the notes and A1.
- **Slide 6 (Methods) · Study design and workflow**
  - Top row: five pipeline steps (Data → Inputs → Training folds → Held-out samples → Evaluation), each linked to its detail slide.
  - Bottom row: four analyses with the data each uses (anchor budget / pan-cancer / reduced-well / HCC), linked to slides 13, 14–16, 17–19 and 20–21.

## Renumbering
- Old slides 5–21 → 7–23. Appendix: A1 = slide 25, A22 = slide 46 (`MAIN_COUNT = 23`).
- Slide-number references updated:
  - Slide 4: link "slide 10" → 12; notes "slides 9 and 10" → 11 and 12.
  - Slide 22 notes: "slides 12 and 13" → 14 and 15.
  - A3 source line: "slide 6" → 8.
  - A19 links: 13/18/11 → 15/20/13.
- Outline (slide 2): Introduction and Methods descriptions now mention the new slides.

## Checks
- validate.py: all passed.
- Internal links: 50, mismatches: 0.
- Line wraps on slides 5–6: no widows.
- LibreOffice render of slides 5–6 inspected.

## Revision 2 (feedback on slides 5–6)
- **Slide 5**
  - Input: "5 measured anchors" → "5 measured anchor responses".
  - Model boxes end in "→ drug response" in both lanes.
  - Output header is now "Output: predicted drug response", and both lanes say "Predicted drug response". The word "queries" was removed from this slide.
  - Output strip: the 60 scored drugs look the same in both lanes. Only the 5 anchors (measured inputs) are highlighted in the Dual lane.
  - Takeaway: "Same output, one added input: five measured anchor responses from the new sample."
- **Slide 6** (redesigned)
  - Title: "Study design: predict the hidden drug responses of held-out samples".
  - Five steps with verbs and mini matrices: Collect → Split samples → Train → Predict → Score. The diagrams show training/test rows, anchor columns, hidden "?" cells, and predicted vs measured.
  - Legend: RNA / measured / anchor response (input) / hidden / predicted.
  - Bottom table "The same steps, run in four settings" (Setting · Data · What changes · Results), with links to slides 13, 14–16, 17–19 and 20–21.
- Checks: validate passed; 45 links, 0 mismatches; no widows on slides 5–6; render inspected.

## Revision 3
### Deck-wide "query" → "scored drug(s)"
On-slide text and speaker notes, main deck and appendix.
- **Slide 4**
  - Definition: "Query · predicted; response is scored" → "Scored drug · predicted, then scored".
  - Matrix bracket: "Queries" → "Scored drugs".
  - Goal sentences: "query drugs" → "scored drugs".
- **Slide 9:** "Test queries" → "Scored drugs"; "60 fixed query drugs" / "60 queries" → "60 fixed scored drugs" / "60 scored drugs".
- **Slide 10:** "Score held-out queries once" → "Score held-out responses once"; takeaway "query panel" → "scored-drug panel".
- **Slides 13–16 captions and sources:** "60 query drugs" → "60 scored drugs".
- **A1 glossary:** "Query (Q)" → "Scored drugs", with the manuscript term noted: "manuscript: query, Q".
- **A2:** column "Drugs (query)" → "Drugs (scored)".
- **A3:** "query panel" → "scored-drug panel"; "observed queries" → "observed scored drugs".
- **A6, A7, A8:** "query drug" / "observed-query masks" → "scored drug" / "observed-entry masks".
- **A9 and A15 headers:** "Q = 60/68/45" → "60/68/45 scored drugs".
- Code comments and object names are unchanged.

### Slide 6 rebuilt in the style of the reference image
- **Top:** "Datasets · three retrospective tracks". Three cards, each with a results link:
  - Primary · Pan-cancer 2D: CTRPv2 · GDSC2 · PRISM20Q2 (938); 60 scored drugs per screen.
  - Assay · Reduced-well 2D: CTRPv2 (271) · GDSC2 (679); raw curves, same folds, fixed predictor.
  - Exploratory · HCC: LIMORE 2D (50) · LICOB 3D (38); within cohort + 2D → 3D transfer.
- **Bottom flow:** 1 Cohort split (3-fold outer CV, by line or donor) → 2a Training folds (2/3: inner CV, anchor policy + predictor A–D, refit and lock) / 2b Held-out fold (1/3: baseline RNA + 5 measured anchor responses; other responses hidden) → 3 Predict responses (fixed scored-drug panel; K = 0, 1, 3, 5, 8) → 4 Paired evaluation (Goal 1 NDCG@5 · P@5; Goal 2 per-drug ρ · interaction ρ; vs B1 · K = 0 · B2, 95% CI).
- Numbers checked against slides 7 and 17 and A2: 938, 271/622, 679/680, 50, 38.

### Checks
- validate passed; 44 links, 0 mismatches.
- Full 46-page render. Inspected slides 4, 6, 9, 10, 25–27, 33 and 40.

## Revision 4 · slide 3 background
- **Title:** "Baseline gene expression explains only part of drug-response variation" → "Two current approaches each fall short for a new tumor sample".
- **Layout:** the three bullets and the ordered axis (RNA only → RNA + 5 anchors → full panel) were replaced by a three-column comparison.
  - Columns: Predict from RNA / Test the full drug panel / This study (RNA + 5 drugs, highlighted).
  - Rows: Measured (schematic drug strip: 0 / all / 5 filled), Strength, Limitation.
- **Citations follow the manuscript Introduction:**
  - RNA-based prediction [1–9].
  - "RNA leaves variation unexplained" [10] (manuscript cites ref 10 for this sentence).
  - Functional precision oncology [11–14].
- **Takeaway:** "Can five measured responses close part of the gap that RNA leaves, without testing the full panel?"
- **Notes:** rewritten to lead with "why this study"; kept the cost-axis caveat and the A22 related-methods pointer.
- **Checks:** validate passed; 44 links, 0 mismatches; no widows on slide 3; render inspected.
