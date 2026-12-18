# PaperA v26 Lab-meeting deck — Review4j change log

Base: `PaperA_v26_LabMeeting_Review4i_EN.pptx` (47 slides).
Result: `PaperA_v26_LabMeeting_Review4j_EN.pptx` / `.pdf` (48 slides).

One new Introduction slide; every later main slide moves up by one. No result
value was changed.

## New slide 4 — How related approaches differ from this study

Four rows: three representative studies and this study.

| Study | Drugs measured in the new sample | Approach | Relation to this study |
| :--- | :--- | :--- | :--- |
| CellHit [18], Nucleic Acids Res. 2025 | 0 (RNA only) | Aligns the sample's RNA to reference cell-line screens to predict drug sensitivity | No drug is tested; corresponds to our RNA-only baseline (B1) |
| TCRP [15], Nat. Cancer 2021 | 0 (needs labelled samples from the new tissue) | Few-shot: a cell-line model is adapted using a few samples from the new tissue | Adapts per tissue; we use only the new sample's own measurements |
| Abdel-Rehim et al., npj Precis. Oncol. 9, 180 (2025) | 30 (probing panel; 23–90 compared) | Screens the new sample with a probing panel; a random forest trained on past screens predicts the rest of the library | Closest design; we measure 5 drugs instead of ~30, and add RNA |
| This study | 5 + baseline RNA | Combines baseline RNA with five anchor responses to predict viability for the other drugs of a fixed panel | Gain tested against RNA only, the same model at K = 0, and a sensitivity shift (B2) |

Footer: inputs and design only, no method rerun, not a performance ranking; link to A22.
Speaker notes describe each study, name AnchorDrug, DrEval and IMPROVE as covered in A22,
and flag that Abdel-Rehim et al. is not cited in the v26 manuscript or Supplementary Table S1.

Abdel-Rehim et al. facts were checked against verbatim text of PMC12166088:
probing panel of 30 drugs; panels of 23, 45 and 90 drugs in PRISM, "45 drugs (or less)"
recommended; random forest with 50 trees; "relies on historical screening data as descriptors".
The Methods feature description could not be read, so the slide does not state that the
method uses no omics; it says only that we add RNA.

## Other edits

| Slide | Change |
| :--- | :--- |
| 2 | Introduction line: "Question, related approaches, what is predicted …"; notes mention the comparison |
| 3 | Notes end: "The next slide compares this setting with three related approaches, and the one after shows how we test the question." Source: "related approaches: slide 4 and A22" |
| A22 | Back-link "Introduction: slide 3" → "slide 4" |
| All | Slide references and hyperlinks to old slides 4–24 shifted to 5–25 (main text, notes, track links on slide 9, A3 source, A19 answer links) |

## Checks

- validate.py: PASSED
- linkcheck: 50 links, 0 mismatches
- wrapcheck: only the known intentional slide 10 table cell (formerly slide 9)
- PDF: 48 pages; slide 4 inspected in the render

Manuscript not changed. KO deck not updated.
