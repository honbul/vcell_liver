# Paper A v26 lab-meeting deck: Methods and layout revision log (2026-12-11)

Request: `PaperA_v26_PPT_Integrated_Methods_and_Layout_Revision_Request.md`.

Files:
- `PaperA_v26_LabMeeting_Methods_Revision_EN.pptx` / `.pdf`
- `PaperA_v26_LabMeeting_Methods_Revision_KO.pptx` / `.pdf`

Structure: 21 main slides, 1 appendix divider and appendix A1–A21, 43 slides in total. All 32 internal links were checked and go to their target slides.

## 1. Old → new slide map

| New | Old | Change |
|---:|---|---|
| 1 | 1 | Status line added: "Retrospective analysis and manuscript review". Opening notes rewritten. |
| 2 | 2 | Outline updated for the new Methods and Results order. |
| 3 | 3 | One-sentence study aim added. Related work (Table S1, not executed baselines) covered in the notes. |
| 4 | 4 | "Model 1–5" renamed "Sample 1–5". Sample, Anchor and Query defined. Anchor and Query columns marked on the matrix. |
| 5 | 5 + 6 | Merged into **Study scope and evaluation design**: primary, assay-design and two HCC extension rows, each with Train → Test boxes. |
| 6 | new (A2/A3, SI) | **From public data to model inputs**: source table; RNA path forking into a kernel branch and a PCA branch; response matrix path. |
| 7 | 7 | **Training and held-out evaluation**: training and held-out areas separated; test inputs vs test queries; 68 = 8 + 60 drug strip. |
| 8 | new (A3/A4) | **Anchor selection and predictor selection**: Stage 1 → Stage 2 → Refit and freeze. |
| 9 | 8 | Kept. Anchor-only described as "not a pure RNA effect". |
| 10 | 9 | Shortened to interaction ρ and reading paired CIs. |
| 11 | 12 | Fig. 2a moved to the first results slide. Redrawn from source data without the in-figure paired-contrast callouts. |
| 12 | 10 | Bar chart and table replaced by a paired forest plot. The post-hoc row is separated. Absolute values shown on one line. |
| 13 | 11 | The 4 × 4 table replaced by two visuals: an interaction ρ comparison and top-five hits 3.25 → 3.32. |
| 14 | 13 | Kept. |
| 15 | 14 | Kept. Notes say this was not a new assay and that well counts exclude RNA sequencing and reference costs. |
| 16 | 15 | Gate table on the left. Paired Δρ forest plot on the right, aligned row by row. CIs appear once. |
| 17 | 16 | Kept. The 76/24% split is described as a split of one observed gap. |
| 18 | 17 | The transfer analysis placed in a separate box ("Separate question"). |
| 19 | 18 | Repeated cohort descriptions shortened. Interpretation reduced to one sentence. |
| 20 | 19 | Kept. Notes now point to slides 12 and 13. |
| 21 | 20 | Retitled **Manuscript review and next steps**. |
| 22–43 | 21–42 | Appendix A1–A21 kept. The A19 links were updated to 13, 18 and 11. The A3 RNA note was corrected. |

## 2. Accuracy points applied

- **Primary analysis:** the three screens are evaluated separately and then averaged, not pooled into one matrix. HCC is not a test subset of the pan-cancer screens.
- **Transfer:** no target training donors and no target RNA, but each test donor's five anchors are used.
- **RNA processing:** the kernel branch (training mean/SD, then clipping) and the PCA branch (centered training ranks) are separate paths.
  - Ranking is not called batch correction.
  - Response units stay cohort-specific.
  - Missing responses are masked.
- **Anchor budget:** K ∈ {0, 1, 3, 5, 8} is compared, not optimized. K = 5 is the practical budget.
  - Random orderings are diagnostic only.
  - Inner reserve vs outer pool: Appendix A3.
  - "Dual" means an input condition.
- **Wording:** no "optimal", "saturation" or "plateau" language. A19 updated to match.
- **Unchanged:** all numbers, CIs, comparators and post-hoc labels are from the manuscript and SI.

## 3. Items to check against the source data

- **Slide 11:** the figure is a talk-only redraw of Fig. 2a from `tables/source_data/Figure_2a_Anchor_Budget.tsv`, without the callout boxes.
  - Redraw script: `PaperA_v26_LabMeeting_fig2a_talk.py` in this folder.
  - Check that it matches the manuscript figure before external use.
- **Slide 4:** the line "Sample = one cell line or organoid donor" reflects the donor-level aggregation (Methods 4.1).
- **PDFs:** rendered with LibreOffice.
  - The English PDF uses Carlito, which has the same metrics as Calibri.
  - The Korean PDF uses Noto Sans CJK instead of Malgun Gothic, so spacing around Latin text may look wider than in PowerPoint.
