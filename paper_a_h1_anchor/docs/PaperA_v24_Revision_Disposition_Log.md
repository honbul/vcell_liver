# Paper A v24 Revision Disposition Log (Prose & Paragraph Flow: R01–R06, D01–D02, M01–M04, C01–C04)

- **Date:** 2026-12-08
- **Revision:** `v23 -> v24`
- **Canonical Source:** `exports/PaperA_Manuscript_Source.md`
- **Primary Outputs:** `exports/PaperA_Manuscript_Submission_v24.docx`, `exports/PaperA_NatureComms_Typeset_v24.pdf`, `exports/PaperA_Supplementary_Information_v24.pdf` (plus byte-identical unversioned copies), `exports/PaperA_v24_Reproducibility_Package.zip`, `tables/source_data/`, `tables/v24_format_verification.json`, `tables/PAPER_A_V24_ARTIFACT_PROVENANCE.tsv`
- **Public Repository Sync:** Pushed under `paper_a_h1_anchor/` on `main` (and tag `paper-a-v24`) in `https://github.com/honbul/vcell_liver`.
- **Preserved Invariants:** Zero changes to metrics, 95% CIs, Table S14, outer splits, `Q8` panels (`45/60/68`), original `PASS`/`PASS*`/`Fail` shortlist gates, LICOB $\lambda_{\text{sel}} = 0.12$ / $0.06$ distinction, `v23` 37-reference list, peer unnumbered Data/Code availability headings, Abstract 2D cell-culture scope, and concise availability prose.

## Summary Disposition Table (R01–R06, D01–D02, M01–M04, C01–C04)

| Item | Applied | Location | Summary of Change |
| :--- | :--- | :--- | :--- |
| **R01** | Yes | Results §2.1 | Placed tuned-B1 check (`Table S12`) directly after matched `K = 0`, target/RNA-covariate checks (`Table S13`) directly after `B2/B3` shift controls, and alternative-endpoint summary (`Table S13`) directly after `B0`/shortlist turnover; removed old trailing duplicate paragraphs. |
| **R02** | Yes | Results §2.2 | Broadened heading to *Anchor budgets, tissue consistency, and modeling choices*; split fixed-family ranking sentence naming `per-drug ρ` and `NDCG@5` explicitly; reordered policy paragraph to inner CV (`Table S4`) → anchor diversity (`Table S5`) → post-hoc outer-fold same-pool Random-5 (`Table S11`). |
| **R03** | Yes | Results §2.5 | Moved LICOB inner donor-scaling (`Fig. S4`) right after $\lambda_{\text{sel}} = 0.06$ sensitivity (explicitly naming `mean inner-validation NDCG@5 and per-drug ρ` with outer test folds fixed) and updated §2.5 intro order; split LIMORE post-hoc checks by question (tuned B1 & doubling time after B1 results; fixed-Dual-anchor nested-vs-fixed comparison after Anchor-only comparison); scoped closing paragraph to within-cohort HCC analyses. |
| **R04** | Yes | Results §2.4 | Reordered GDSC2 reconstruction paragraph so `0.0637 (76.2%)` and `0.0199 (23.8%)` immediately follow per-drug $\rho$ decrease (`of the per-drug correlation decrease`), followed by the small `NDCG@5` change (`-0.0013`). |
| **R05** | Yes | Results §2.4 | Split CTRPv2 inclusion sentence into three clean sentences separating measured-characteristic comparisons from previously computed Dual–B1 gains (`Fig. S3`) and included-only reduced-well evaluation. |
| **R06** | Yes | Results §2.5 | Split LICOB Dual per-drug comparisons (`B1`, matched `K = 0`, tuned `B1`) into two sentences and fixed `Bsimple` relative clause so `Bsimple` is not read as the agent comparing methods. |
| **D01** | Yes | Discussion | Split pan-cancer post-hoc analysis (`Table S13`, with `RNA proliferation score is an indirect proxy` scoped to pan-cancer) to follow Discussion paragraph 2; kept LIMORE `n = 27` doubling-time subset inside the HCC biological-scope paragraph and placed LICOB donor-scaling in its own concise paragraph immediately after; removed old mixed paragraph. |
| **D02** | Yes | Discussion | Reorganized limitations into two thematic paragraphs: general evaluation scope (fixed library, in vitro viability, retrospective development) and reduced-well analysis scope (2D-only, well-budget cost exclusions & 12 controls, CTRPv2 43.6% coverage, prospective 2D validation & organoid assay design). |
| **M01** | Yes | Methods §4.1 | Removed redundant equal-weight metric averaging (covered in §4.4) and transfer donor/RNA repetition (covered in preceding paragraph); ordered response definitions as native endpoints → doubling-time availability → source-only transfer scaling. |
| **M02** | Yes | Methods §4.1 | Replaced code-like phrasing (`keys and complete finiteness`, `Repository sequencing quality control`, `The PCA path`) with natural scientific prose matching Supplementary Methods S1. |
| **M03** | Yes | Methods §4.2 | Clarified prior aggregation explicitly as *"The fixed feature supplied the prior to two additional within-cohort fits, bringing the within-cohort total to 6 of 12."* |
| **M04** | Yes | Methods §4.2 | Tightened Stage 1 selection phrasing to *"Inner cross-validation selected among the non-random policies using mean validation utility $\text{NDCG@5} + \lambda_{\text{sel}}\,\rho$..."* |
| **C01** | Yes | Supplementary Fig. S3 caption | Scoped $\chi^2$ (`13.35`, d.f. `= 16`, `p = 0.647`) explicitly to tissue composition, separating it from PC1–PC5 and stored response-mean comparisons. |
| **C02** | Yes | Supplementary Table S13 caption | Replaced *"leave the main efficacy and E2 criteria in place"* with *"These post-hoc analyses supplement the primary benchmarks; the original raw-curve shortlist criteria remain unchanged."* |
| **C03** | Yes | Figure 1b caption | Split long three-branch panel **b** sentence into four crisp sentences by evaluation scope. |
| **C04** | Yes | Supplementary Fig. S4 caption | Tightened title to *Exploratory LICOB inner-validation performance across training-set sizes* and split opening sentence cleanly while keeping `dependent inner-fit evaluations` and independent-cohort scope caveats. |
