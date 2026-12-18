---
title: "Five functional anchors improve per-drug sensitivity ranking in retrospective in vitro cancer screens"
author: "Author List [To be completed prior to submission] (Department / Institution [To be completed prior to submission])"
date: "Manuscript Revision v28 | December 2026"
---

**Running Title:** Functional Anchors for Drug Response Prediction

**Correspondence:** [To be completed prior to submission]

---

# Abstract

Across three retrospective pan-cancer screens (938 distinct cell lines), responses to five selected drugs improved predictions for held-out cell lines within fixed drug libraries. Combining these responses with gene expression increased per-drug Spearman $\rho$ from 0.3544 to 0.5231. A five-anchor control adjusting overall sample sensitivity reached 0.4729; the paired gain over this control was 0.0503. Within-line NDCG@5 increased modestly, from 0.9519 to 0.9571. Retrospective subsampling of viability measurements from two-dimensional cell cultures identified multi-concentration designs that met top-five ranking criteria and would require 42.6–58.1% fewer anchor-assay wells, although some reduced per-drug correlation. In two exploratory hepatocellular carcinoma cohorts, combined models improved per-drug ranking over gene expression alone, but per-drug advantages over the sensitivity control and top-five gains over gene expression alone remained uncertain.

---

# 1. Introduction

Predicting drug response in cancer cell lines and organoids supports preclinical discovery and precision oncology [1–3]. Large pharmacogenomic atlases such as CTRPv2 [4,5], GDSC [6,7], PRISM [8], and CCLE/DepMap [9] enable drug-response prediction from baseline gene-expression profiles and descriptors of drug chemical structure [1–3]. However, baseline gene expression leaves substantial variation in drug sensitivity unexplained [10]. Testing large drug panels at multiple concentrations can require more tumor material and assay capacity than are available. A practical question is therefore whether responses to a small set of selected drugs (anchor responses) can supplement baseline gene expression to improve predictions for other drugs in the same library.

Functional precision oncology complements molecular profiling by directly measuring drug responses in live tumor cells. Prospective studies in hematologic malignancies, including Pharmacoscopy [11], EXALT [12], and acute myeloid leukemia tumor boards [13], reported clinical benefit from ex vivo drug profiling, and patient-derived organoid platforms support preclinical testing in solid tumors [14]. Several computational methods predict unmeasured drug responses from a sample's partial response profile, including MinDrug and the models developed by Abdel-Rehim and colleagues [15–17]. ScreenDL/ScreenAhead combines transcriptomic information with measured responses for sample-specific adaptation [18], and both PPC (which pairs multi-study ex vivo harmonization with few-shot viability prediction) and ScreenShot use limited drug–dose response measurements to predict additional responses [19,20]. Adjacent approaches differ more substantially in inputs, endpoints, or evaluation units, including multi-sample tissue adaptation [21], anchor selection for transcriptional perturbation prediction [22], single-cell prioritization with ex vivo validation [23], reference-screen alignment from baseline RNA alone (CellHit) [24,25], and matrix-completion–regression ensembles [26] (**Supplementary Table S1**). Building on this response-panel and functional-adaptation work, we quantify the information added by five measured drug responses under a common retrospective evaluation protocol.

Predictions for a new sample serve two distinct goals: ranking drugs within a sample to prioritize active treatments, and ranking samples by sensitivity to each drug. Anchor responses need not improve both goals equally, raising two practical questions. First, a sample may be broadly sensitive or resistant across many drugs, which can raise per-drug correlations across samples without capturing drug-specific sensitivity. Recent benchmarks also emphasize evaluation designs matched to the intended application and comparison with well-tuned simple baselines [27,28], consistent with earlier community assessments [29]. We therefore compare anchor-augmented predictions with matched predictions without anchors and with controls that add only an overall sample-sensitivity adjustment.

Second, published screens summarize full multi-concentration curves, so the number of concentrations and replicate wells required for each anchor remains unclear. Sensitivity estimates depend on curve fitting [30–32], data processing pipelines [33], and growth rate [34]. We therefore retrospectively reanalyzed viability measurements from two-dimensional (2D) cell-culture screens after reducing the number of drug concentrations or replicate wells. We tested how these reduced-well designs affected each prediction goal.

Patient-derived tumor models have captured treatment sensitivity in gastrointestinal cancers [35,36] and provide a relevant preclinical setting to examine whether findings from large cell-line screens extend to different sample populations and assay conditions. In hepatocellular carcinoma (HCC), systemic therapy includes multi-kinase inhibitors [37]. Two public HCC resources provide baseline gene-expression and viability profiles: LIMORE 2D cell lines (*n* = 50 analyzed here) [38] and LICOB three-dimensional (3D) adult HCC organoids (*n* = 38 donors) [39].

We use these cohorts to test whether anchor responses improve predictions over baseline gene expression alone and whether combined models outperform separately selected Anchor-only models. We also evaluate models trained on cell-line reference data in organoid donors, providing five measured anchor responses for each test donor. Because reference size, biological composition, drug panels, and assay protocols differ simultaneously across cohorts, these comparisons are exploratory.

Here we retrospectively evaluate predictors that combine baseline gene expression with responses to five drugs selected within training folds across three pan-cancer 2D screens (CTRPv2, GDSC2, and PRISM20Q2) and the two HCC cohorts (**Fig. 1**). Throughout, evaluated drugs are represented in the reference data, whereas test cell lines and organoid donors are excluded from training. We evaluate within-sample top-five drug ranking using NDCG@5 and Precision@5, and sensitivity ranking across samples for each drug using per-drug Spearman $\rho$. Matched zero-anchor predictions and sensitivity-shift controls test the contribution of anchor measurements. A separate doubly centered interaction metric assesses response patterns after removing sample and drug mean effects. Retrospective subsampling of concentrations and replicate wells in the 2D raw-curve datasets then characterizes how assay requirements differ across prediction goals and screening datasets.

![](../figures/fig1_study_design.png)

**Figure 1 | Study overview of anchor-augmented drug-response prediction and retrospective evaluations.** **a**, Prediction workflow for an unseen cell line or organoid donor within a fixed compound library. Inside each outer training fold, an anchor ordering and predictor are selected from training data only and held fixed across anchor budgets (Methods). At test time, *K* = 5 selected drugs measured in the test sample (training-selected anchors) combined with baseline gene expression (omitted in Anchor-only and transfer arms) predict unmeasured viability responses for the fixed query drug panel (*Q* = 60 in pan-cancer screens and LIMORE, *Q* = 68 in LICOB, and *Q* = 45 in transfer). Within-sample top-five drug ranking (NDCG@5, Precision@5) is evaluated alongside sample ordering for each drug (per-drug Spearman $\rho$) and residual sample-by-drug correlation after removing sample and drug means (doubly centered interaction $\rho$). **b**, Three retrospective evaluations. Pan-cancer 2D screening included 938 distinct cell lines, with per-drug $\rho$ values of 0.35 for RNA-only B1, 0.36 for matched Dual *K* = 0, and 0.52 for Dual *K* = 5. Retrospective 2D raw-curve subsampling identified candidate multipoint designs that would require 42.6–58.1% fewer incremental wells (hypothetical 2D plate layouts in **Supplementary Fig. S1**; 3D reduced-well designs not evaluated). Exploratory HCC evaluations separated within-cohort analyses (LIMORE 2D cell lines, *n* = 50, *Q* = 60; LICOB 3D adult HCC organoids, *n* = 38 donors, *Q* = 68) from source-only LIMORE → LICOB transfer across 53 shared drugs (*Q* = 45; 0 target training donors, no target-cohort RNA, *K* = 5 measured test-donor anchors).

---

# 2. Results

## 2.1 Functional anchors add predictive value beyond baseline gene expression and matched zero-anchor models

Each pan-cancer 2D screen used a dense panel of 68 compounds. Within each lineage-blocked outer fold, an eight-compound candidate anchor pool was kept fixed, allowing all anchor policies and budgets *K* ∈ {0, 1, 3, 5, 8} to be evaluated on the same 60 query drugs (Methods). Together, the three screens included 938 distinct cell lines. Shared cell lines received identical outer-fold assignments across screens and were resampled jointly for paired bootstrap inference.

Across these 938 cell lines, combining baseline gene expression with five anchor responses (**Dual**) improved all four metrics relative to the RNA-only baseline (**B1**; **Table 1**; **Fig. 2a**; per-screen results in **Supplementary Table S2**). Per-drug $\rho$ increased from 0.3544 to 0.5231 (paired $\Delta = +0.1687$, 95% CI [+0.1516, +0.1857]), and doubly centered interaction $\rho$ increased from 0.4033 to 0.4806 (+0.0773 [+0.0687, +0.0859]). Within-sample drug ranking also improved by +0.0052 [+0.0039, +0.0066] for NDCG@5 (0.9519 to 0.9571) and +0.0135 [+0.0084, +0.0183] for Precision@5 (0.6498 to 0.6633). Across shared held-out query observations for individual compounds, Dual exceeded B1 on per-drug $\rho$ for 66 of 66 evaluated CTRPv2 drugs, 66 of 67 GDSC2 drugs, and 67 of 67 PRISM20Q2 drugs (**Supplementary Fig. S6**).

Because nested cross-validation selected among four model families whereas B1 used a fixed kernel, Dual evaluated with zero anchors (**Dual *K* = 0**) slightly exceeded B1 (NDCG@5 0.9539 vs. 0.9519; per-drug $\rho$ 0.3593 vs. 0.3544). Within each fold, the same fitted Dual model performed better with five anchor responses than with none on all four metrics ($\Delta\rho = +0.1638$ [+0.1478, +0.1798], $\Delta\text{NDCG@5} = +0.0032$ [+0.0021, +0.0044]; all paired 95% CIs were entirely above zero in every individual screen; **Table 1**; **Supplementary Table S2**; direct matched contrasts in **Supplementary Methods S3**). In a post-hoc check, Dual retained a pan-cancer per-drug advantage over the RNA-only kernel after its penalty was tuned within each outer training fold ($\Delta\rho = +0.1569$; 95% CI, +0.1413 to +0.1730; **Supplementary Table S12**).

**Table 1 | Pan-cancer 2D held-out evaluation across 938 distinct cell lines (three-screen macro; 60 query drugs per task; 2,000 joint lineage-cluster bootstraps).**

| Model Arm / Paired Contrast (Pan-Cancer Macro, *n* = 938) | NDCG@5 [95% CI] | Per-Drug ρ [95% CI] | Interaction ρ [95% CI] | Precision@5 [95% CI] |
| :------------------------- | :-----------: | :-----------: | :-----------: | :-----------: |
| **Absolute performance (marginal 95% CIs)** | | | | |
| B0 (Drug mean, *K* = 0) | 0.9438 [0.9410, 0.9464] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.6257 [0.6170, 0.6344] |
| B1 (RNA-only kernel, *K* = 0) | 0.9519 [0.9495, 0.9541] | 0.3544 [0.3330, 0.3721] | 0.4033 [0.3882, 0.4170] | 0.6498 [0.6410, 0.6582] |
| B2 (Scalar shift, *K* = 5) | 0.9519 [0.9495, 0.9541] | 0.4729 [0.4546, 0.4854] | 0.4033 [0.3882, 0.4170] | 0.6498 [0.6410, 0.6582] |
| Dual (*K* = 0, same fitted model) | 0.9539 [0.9516, 0.9560] | 0.3593 [0.3395, 0.3756] | 0.4049 [0.3906, 0.4181] | 0.6505 [0.6420, 0.6590] |
| Anchor-only (*K* = 5, no RNA) | 0.9517 [0.9493, 0.9539] | 0.4514 [0.4327, 0.4647] | 0.3480 [0.3339, 0.3607] | 0.6327 [0.6242, 0.6410] |
| Dual (RNA + *K* = 5 anchors; primary arm) | 0.9571 [0.9550, 0.9591] | 0.5231 [0.5072, 0.5327] | 0.4806 [0.4686, 0.4906] | 0.6633 [0.6548, 0.6717] |
| **Paired differences (Dual *K* = 5 minus comparator; paired 95% CIs)** | | | | |
| Paired Δ: Dual (*K* = 5) minus B1 | **+0.0052 [+0.0039, +0.0066]** | **+0.1687 [+0.1516, +0.1857]** | **+0.0773 [+0.0687, +0.0859]** | **+0.0135 [+0.0084, +0.0183]** |
| Paired Δ: Dual (*K* = 5) minus B2 | **+0.0052 [+0.0039, +0.0066]** | **+0.0503 [+0.0411, +0.0596]** | **+0.0773 [+0.0687, +0.0859]** | **+0.0135 [+0.0084, +0.0183]** |
| Paired Δ: Dual (*K* = 5) minus Dual (*K* = 0) | **+0.0032 [+0.0021, +0.0044]** | **+0.1638 [+0.1478, +0.1798]** | **+0.0757 [+0.0677, +0.0834]** | **+0.0128 [+0.0083, +0.0173]** |

*Note. Bold values denote paired 95% CIs excluding zero. Absolute metrics have marginal 95% CIs. The locked B2 uses five anchors and the Anchor-only anchor order; matched Dual-order B2 and B3 contrasts are reported in Supplementary Table S14. Supplementary Table S2 gives per-screen results (CTRPv2, 622 lines; GDSC2, 680 lines; PRISM20Q2, 430 lines) and additional control contrasts.*

A sample-wide shift derived from five anchor responses raised per-drug correlation from 0.3544 to 0.4729. Dual reached 0.5231, a paired gain of +0.0503 over the locked shift control (95% CI, +0.0411 to +0.0596; B2 and B3 used the Anchor-only five-anchor order at the same budget and observed queries). Matching B2 to Dual's exact five anchors with its frozen base gave a pan-cancer per-drug $\Delta\rho$ of +0.0540 [+0.0452, +0.0631] (post hoc; fold-level anchor overlaps and matched B2/B3 contrasts in **Supplementary Table S14**). Dual also exceeded the affine shift and both permutation controls, and exceeded Anchor-only across all four metrics (**Supplementary Table S2**). Anchor-only exceeded B1 in per-drug correlation, with an uncertain NDCG@5 difference and lower Precision@5.

In further post-hoc analyses, per-drug gains over B1 and B2 were positive in all three target-annotation groups in the pan-cancer aggregate (**Supplementary Table S13**). Adjustment for the RNA proliferation proxy or *ABCB1* expression changed the pan-cancer Dual–B1 per-drug difference by less than 0.001.

Drug means alone (**B0**) already achieved NDCG@5 = 0.9438 (Precision@5 = 0.6257) because compound potencies vary widely across drugs, leaving limited room for within-sample ranking gains. Relative to B1, Dual (*K* = 5) changed at least one compound in 47.0% of screen-specific sample shortlists and increased the mean number of true top-five compounds recovered from 3.25 to 3.32 per shortlist. Relative to B1, recovery improved in 16.1% of shortlists and worsened in 9.5%; relative to Dual *K* = 0, the corresponding proportions were 13.7% and 7.4% (overlap with B0 shortlists and illustrative CTRPv2 cases in **Supplementary Table S3**). Post-hoc analyses using alternative endpoints showed higher pan-cancer aggregate z-NDCG@5 and top-20% responder AUROC for Dual than B1, with an uncertain z-Precision@5 difference. At the screen level, z-Precision@5 increased in CTRPv2 and decreased in GDSC2 and PRISM20Q2 (**Supplementary Table S13**).

![](../figures/fig2_pancancer_anchor_utility.png)

**Figure 2 | Pan-cancer anchor budget scaling and tissue-stratified consistency across 53 evaluable strata.** **a**, Three-screen pan-cancer macro (*n* = 938 distinct cell lines; fixed query panel *Q* = 60) per-drug Spearman $\rho$ (left) and top-five NDCG@5 (right) across measured anchor budgets *K* = 0, 1, 3, 5, and 8 using the same fitted model per fold for Dual (navy) and Anchor-only (coral), relative to RNA-only B1 (dashed slate), sample-independent drug mean B0 (dotted gray), and the locked scalar-shift control B2 at *K* = 5 (amber diamond with marginal 95% CI, using the Anchor-only five-anchor order; exact-Dual-anchor B2 in **Supplementary Table S14**). Shaded bands show marginal 95% CIs from 2,000 joint lineage-cluster bootstraps; callouts summarize paired Dual *K* = 5 gains over B1, B2, and matched Dual *K* = 0 (exact four-decimal CIs in **Table 1**; shortlist hit counts in **Supplementary Table S3**). **b**, Screen-faceted paired $\Delta$ per-drug $\rho$ (Dual *K* = 5 minus B1; 95% CIs) across all 53 evaluable tissue-screen strata requiring ≥10 lines per stratum (53/53 positive point estimates; 35/53 filled circles with 95% CIs > 0; 18/53 open circles spanning zero; *n/e* marks unevaluable cells with <10 lines). Amber bands highlight pan-cancer liver strata within these large reference screens (CTRPv2 *n* = 19, CI > 0; GDSC2 *n* = 13 and PRISM20Q2 *n* = 12, CIs spanning zero), distinct from the smaller HCC cohorts evaluated separately below.

---

## 2.2 Anchor budgets, tissue consistency, and modeling choices

Across *K* = 0, 1, 3, 5, and 8 on fixed 60-drug query panels, gains in within-sample ranking became smaller beyond three to five anchors, whereas per-drug $\rho$ continued to rise (**Fig. 2a**). Increasing *K* from 5 to 8 changed Dual NDCG@5 by only +0.00025 (0.9571 to 0.9574), while per-drug $\rho$ increased by +0.0160 (0.5231 to 0.5391). We therefore used *K* = 5 as a practical evaluation budget; an exploratory *K* = 12 analysis on a 56-drug query panel is summarized in **Supplementary Methods S3**.

Across all **53 evaluable tissue–screen strata** (each tissue group with ≥10 cell lines within a screen; **Fig. 2b**), Dual had higher per-drug $\rho$ than B1 in 53 of 53 strata, and the paired 95% CI was entirely above zero in 35 strata (CTRPv2 15/16, GDSC2 12/19, PRISM20Q2 8/18). All three pan-cancer liver strata had positive point estimates, although only CTRPv2 (*n* = 19) excluded zero. Doubly centered interaction $\rho$ was higher for Dual than B1 in **65 of 66 evaluable strata**, which used a lower threshold (≥3 lines; Methods). These subgroup results describe performance within the large pan-cancer screening references, distinct from the smaller HCC cohorts evaluated separately below.

We next compared the four model families separately at *K* = 5 (**Supplementary Fig. S2**; **Supplementary Methods S2**). For pan-cancer Dual, regularized kernel and empirical Bayes models (Family A) ranked highest on per-drug $\rho$ and NDCG@5. Gradient boosting (Family B [40,41]) ranked next on per-drug $\rho$, and the two-stage reranker (Family D) on NDCG@5. Family D ranked highest in LICOB, whereas neural models (Family C [42]) scored lowest across cohorts, consistent with recent drug-response benchmarks [27,28].

Inner cross-validation favored supervised greedy policies in the larger 2D cohorts and unsupervised diversity in LICOB; selected policies exceeded the three-seed random mean on composite utility in 29 of 31 fold–input combinations (Methods; **Supplementary Table S4**). Selected anchors varied across folds and covered several source-reported target classes (**Supplementary Table S5**). In a post-hoc outer-fold comparison within each original eight-drug candidate pool, we tuned a Family A model for each selected or random panel using the same rules (**Supplementary Table S11**). Selected-5 minus the mean of 20 fixed-seed Random-5 policies gave a pan-cancer per-drug $\Delta\rho$ of +0.0062 [+0.0022, +0.0100] for Dual and +0.0240 [+0.0189, +0.0295] for Anchor-only, with **Supplementary Table S11** separating seed variation from paired lineage uncertainty.

---

## 2.3 Reduced-well 2D designs have different effects on drug ranking and per-drug correlation

We subsampled raw viability curves from 271 of 622 eligible CTRPv2 cell lines and 679 of 680 eligible GDSC2 cell lines (**Supplementary Fig. S1**). CTRPv2 used 16 concentrations in duplicate, whereas GDSC2 used seven concentrations without replication; PRISM20Q2 was omitted because its pooled barcoded assay does not generate 96-well plates per sample. Prediction models were kept fixed, and anchor calibration used training data only (see **Raw-curve subsampling and shared training-only calibration**). We compared published response summaries (**Published-anchor**) with response summaries reconstructed from all available concentrations (**reconstructed Full-curve**) to separate reconstruction effects from subsequent concentration and replicate removal.

Incremental well counts comprised the wells needed to measure five anchor drugs plus 12 unshared control wells per sample (8 vehicle controls and 4 blank or positive-killing controls), excluding baseline gene-expression sequencing and reference-atlas construction costs.

**Table 2 | Retrospective 2D raw-curve subsampling schedules, well budgets, design-criteria outcomes, and Δρ CI status under Dual (*K* = 5; fixed models and a common calibration fitted on training data).**

| Screen / Schedule (Doses × Reps) | Wells (Saved) | ΔNDCG@5 vs. Reconst. Full [95% CI] | ΔPer-Drug ρ vs. Reconst. Full [95% CI] | Design criteria | Δρ CI |
| :------------------------ | :-----------: | :-----------: | :-----------: | :-----------: | :-----------: |
| **CTRPv2 (*n* = 271 complete-curve lines out of 622 eligible lines; 172-well two-plate baseline)** | | | | | |
| Full-curve (16 × 2, reconst.) | 172 (0.0%, >96w) | Ref (NDCG@5 = 0.9546) | Ref (ρ = 0.5985) | Reference | – |
| Full-curve 1rep (16 × 1) | 92 (46.5%) | +0.0000 [−0.0011, +0.0011] | +0.0004 [−0.0021, +0.0028] | Criteria met | CI spans 0 |
| Reduced-8pt (8 × 2) | 92 (46.5%) | −0.0004 [−0.0013, +0.0004] | −0.0020 [−0.0045, +0.0006] | Criteria met | CI spans 0 |
| Reduced-6pt (6 × 2) | 72 (58.1%) | −0.0007 [−0.0020, +0.0006] | **−0.0056 [−0.0097, −0.0021]** | Criteria met | CI below 0 |
| Reduced-3pt (3 × 2) | 42 (75.6%) | **−0.0025 [−0.0045, −0.0004]** | **−0.0193 [−0.0284, −0.0105]** | Criteria not met: P@5 / B1 | CI below 0 |
| Single-dose (1 × 2) | 22 (87.2%) | +0.0000 [−0.0017, +0.0019] | **−0.0258 [−0.0335, −0.0179]** | Criteria met | CI below 0 |
| **GDSC2 (*n* = 679 complete-curve lines out of 680 eligible lines; 47-well single-plate baseline)** | | | | | |
| Full-curve (7 × 1, reconst.) | 47 (0.0%, ≤96w) | Ref (NDCG@5 = 0.9491) | Ref (ρ = 0.3896) | Reference | – |
| Reduced-6pt (6 × 1) | 42 (10.6%) | +0.0002 [−0.0006, +0.0011] | +0.0005 [−0.0040, +0.0046] | Criteria not met: <20% well savings | CI spans 0 |
| Reduced-3pt (3 × 1) | 27 (42.6%) | −0.0005 [−0.0017, +0.0007] | **−0.0199 [−0.0302, −0.0092]** | Criteria met | CI below 0 |
| Single-dose (1 × 1) | 17 (63.8%) | −0.0006 [−0.0018, +0.0005] | **−0.0142 [−0.0268, −0.0022]** | Criteria met | CI below 0 |

*Note: Reference = reconstructed full-curve baseline (all Δ values equal schedule minus reconstructed Full-curve). Design criteria required ≥20% incremental anchor-well savings relative to reconstructed Full-curve, paired 95% CI lower bounds ≥ −0.010 (ΔNDCG@5) and ≥ −0.020 (ΔPrecision@5) vs. reconstructed Full-curve, and ΔNDCG@5 lower bounds > 0 vs. B0 and B1 (required because the 0.010 non-inferiority margin exceeded the +0.0052 pan-cancer gain over B1). Paired Δρ CI status relative to reconstructed Full-curve is reported in a separate column (per-drug ρ is not a design criterion; "CI spans 0" does not establish equivalence). Incremental wells comprise the wells needed to measure five anchor drugs plus 12 unshared control wells per sample (all reduced schedules and all GDSC2 schedules fit within one 96-well plate; RNA sequencing and reference-atlas costs excluded). Post-hoc matched K = 0 and equal-cost B2 comparisons are reported in Supplementary Table S6; these comparisons were not components of the design criteria and were not used to revise schedule classifications. Bold values denote paired 95% CIs excluding zero.*

Candidate designs had to reduce incremental wells by at least 20%, meet the fixed retrospective top-five non-inferiority criteria relative to reconstructed Full-curve, and outperform B0 and B1 on NDCG@5 (**Table 2**; **Supplementary Table S6**). Per-drug correlation was assessed separately (**Fig. 3a,b**).

In CTRPv2 Dual (*n* = 271), both single-plate 92-well designs met the design criteria in the archived data and would require 46.5% fewer wells per sample than the 172-well reference layout (**Table 2** and **Fig. 3a**). Reduced-8pt retained eight concentrations in duplicate and Full-curve 1rep retained all 16 concentrations with one well per concentration; paired per-drug $\rho$ intervals relative to reconstructed Full-curve spanned zero for both schedules.

More aggressive schedules met the design criteria while reducing per-drug correlation (paired $\Delta\rho$ 95% CI below zero), including the CTRPv2 six-concentration design (72 wells, 58.1% saved), the GDSC2 three-concentration design (27 wells, 42.6% saved), and both single-concentration schedules (**Table 2**; **Supplementary Table S6**). Other reduced schedules did not meet the criteria (CTRPv2 Reduced-3pt missed Precision@5 non-inferiority and B1 superiority; GDSC2 Reduced-6pt saved <20% of wells), and no Anchor-only design exceeded B1 on NDCG@5.

On matched raw-curve samples, reduced-well schedules retained per-drug gains over the same predictor without anchors. NDCG@5 gains over matched *K* = 0 were uncertain for the CTRPv2 schedules and the 27- and 17-well GDSC2 designs (while remaining positive for the 47- and 42-well GDSC2 designs; **Supplementary Table S6**). For example, the 17-well GDSC2 Dual schedule gained +0.0674 [+0.0485, +0.0856] in per-drug $\rho$ over matched *K* = 0 and +0.0299 [+0.0092, +0.0496] over equal-cost B2 using the same five measurements, with an uncertain Precision@5 difference versus *K* = 0 (−0.0024 [−0.0071, +0.0023]).

![](../figures/fig3_e2_well_budget_compression.png)

**Figure 3 | Retrospective 2D raw-curve well-budget trade-offs and paired post-hoc contrasts.** **a, b**, Marginal 95% CIs for NDCG@5 (top) and per-drug $\rho$ (bottom) across evaluated subsampled schedules (incremental wells comprise five anchor drugs plus 12 unshared control wells per sample) on CTRPv2 (*n* = 271 complete-curve lines of 622 eligible; **Supplementary Fig. S3**) and GDSC2 (*n* = 679 of 680; all schedules fit within one 96-well plate from its 47-well baseline). Point labels give doses × replicates; design-criteria outcomes and paired $\Delta\rho$ CI status relative to reconstructed Full-curve are reported in **Table 2**. Points represent evaluated schedules; lines connect schedules for comparison. Diamonds mark the single-replicate 16×1 schedule at the same 92-well coordinate as 8×2 (colored by model arm); the adjacent 92-well panel separates 8×2 and 16×1 categorically by arm rather than by well count. Dashed slate: RNA-only B1 (0w); dotted navy: Dual Published-anchor. **c, d**, Direct paired difference 95% CIs (2,000 lineage-cluster bootstraps; exact values in **Supplementary Table S7**) for $\Delta$NDCG@5 (**c**) and $\Delta$ per-drug $\rho$ (**d**), separating equal 92-well allocation (top, teal) from subsampled schedules versus Published-anchor Dual predictions (bottom: CTRPv2 navy, GDSC2 coral; filled circles exclude zero). Descriptive stage arrows in **d** contrast the GDSC2 reconstruction-stage shift (−0.0637, 76.2%) against thinning from 7 to 3 doses in Reduced-3pt (−0.0199, 23.8% of the −0.0836 total decrease).

---

## 2.4 Sample inclusion and response-summary reconstruction

The CTRPv2 reduced-well analysis included the 271 of 622 eligible cell lines (43.6%) with complete post-QC 16-concentration duplicate grids. Comparisons of included and excluded lines found no statistically significant differences in measured tissue categories, baseline gene-expression PC1–PC5, or stored response means. **Supplementary Fig. S3** also shows previously computed Dual–B1 prediction gains; reduced-well performance was evaluated only in the included lines.

Response reconstruction had little detectable effect in CTRPv2 ($\Delta\rho = -0.0017$ [−0.0057, +0.0021]) but accounted for most of the GDSC2 correlation gap (**Fig. 3c,d**; **Supplementary Table S7**). In GDSC2 Dual, per-drug $\rho$ decreased from 0.4533 with Published-anchor to 0.3696 with three concentrations (Reduced-3pt; $\Delta\rho = -0.0836$ [−0.0965, −0.0709]). Replacing the published curve-fit AUC with the raw reconstructed full-grid summary accounted for **0.0637 (76.2%)** of the per-drug correlation decrease, and removing four of seven concentrations accounted for **0.0199 (23.8%)**. The NDCG@5 change from Published-anchor to Reduced-3pt was small (−0.0013 [−0.0025, +0.0000]). The reconstruction stage combined changes in response summarization, normalization, quality control, and calibration [30–34].

---

## 2.5 Exploratory evaluation in smaller HCC cell-line and patient organoid cohorts

The liver strata in **Fig. 2b** remain part of the large pan-cancer screening references. We next evaluated functional anchors in two smaller, disease-specific HCC cohorts: LIMORE 2D cell lines and LICOB 3D adult patient-derived organoids (PDOs), alongside internal donor-number scaling within LICOB and source-only transfer from LIMORE to LICOB (**Fig. 4**; **Supplementary Table S8**). These cohorts differed simultaneously in reference size, molecular composition, drug panels, and assay conditions [38,39].

![](../figures/fig4_hcc_endpoints_and_tkis.png)

**Figure 4 | Exploratory HCC comparisons by cohort and reference model.** Columns show paired differences in per-drug Spearman $\rho$, NDCG@5, Precision@5, and doubly centered interaction $\rho$, calculated as the first model minus the second in each row. LIMORE includes 50 cell lines with 60 query drugs; LICOB includes 38 donors with 68 query drugs; transfer evaluates the same 38 donors on 45 shared query drugs. Dual combines gene expression with five anchor responses; Anchor-only uses five anchor responses without RNA. B1 is RNA-only, B4 is the anchor-space *k*NN baseline, and B2 shifts an inner-selected anchor-free prediction using the measured anchor responses. Matched *K* = 0 uses the same fitted predictor without anchors. The within-cohort B2 rows (asterisks) use Dual's exact five anchors in the post-hoc sensitivity analysis; the transfer B2 row uses the same anchors as Anchor-only. LICOB uses the primary selection weight $\lambda_{\text{sel}} = 0.12$. Points and paired 95% percentile intervals summarize 2,000 cluster-bootstrap draws over cell lines or donors. Filled markers indicate intervals excluding zero. Transfer uses five test-donor anchor responses, zero target training donors, and no target RNA. Full results are in **Supplementary Tables S8 and S14**.

In **LIMORE 2D HCC cell lines (*n* = 50 lines, *Q* = 60 query drugs [38])**, Dual (*K* = 5) improved per-drug $\rho$ over both B1 (0.4869 vs. 0.4218; paired $\Delta = +0.0650$ [+0.0142, +0.1176]) and matched Dual *K* = 0 ($\Delta = +0.0718$ [+0.0226, +0.1230]). Dual also exceeded both permutation controls in per-drug correlation. The interaction-correlation difference from B1 was uncertain ($\Delta\rho = +0.0418$; 95% CI, −0.0170 to +0.1033). The differences from B2 and B3 were larger; both controls selected B0 in one fold (**Supplementary Table S8**). Gains over B1 were small and uncertain for both NDCG@5 ($\Delta = +0.0054$ [−0.0091, +0.0191]) and Precision@5 ($\Delta = +0.0080$ [−0.0360, +0.0520]; mean hit counts in **Supplementary Table S3**).

In post-hoc analyses, Dual retained its per-drug advantage over penalty-tuned B1 on the 50 LIMORE lines (**Supplementary Table S12**). Adjustment for measured doubling time in 27 matched lines yielded an uncertain change in the Dual–B1 difference (**Supplementary Table S13**).

In LIMORE, Dual achieved higher Precision@5 than the separately selected Anchor-only model (paired difference, +0.0480; 95% CI, +0.0080 to +0.0880; **Fig. 4**; **Supplementary Table S8**). The selected model families differed in folds 0 and 2, and two of the five anchors differed in fold 2 (**Supplementary Table S14**). With the Dual five-anchor set held fixed, a separate post-hoc comparison found lower per-drug $\rho$ and NDCG@5 for nested selection than for fixed Family A, and lower per-drug $\rho$ than for fixed Family D (**Supplementary Table S14**).

In **LICOB 3D adult HCC PDOs (*n* = 38 donors, *Q* = 68 query drugs [39])**, baseline gene expression alone showed low, imprecise correlation (B1 $\rho = 0.1170$ [−0.0160, +0.2247]; NDCG@5 = 0.8697). Both five-anchor arms exceeded B1 in per-drug $\rho$: Anchor-only reached 0.3938 (paired $\Delta = +0.2769$ [+0.1473, +0.3918]), and Dual reached 0.3974 (+0.2805 [+0.1550, +0.4037]; **Supplementary Table S8**). Dual also exceeded its matched *K* = 0 model ($\Delta\rho = +0.2804$ [+0.1570, +0.4009]) and penalty-tuned B1 ($\Delta\rho = +0.2930$ [+0.1647, +0.4146]; **Supplementary Tables S8 and S12**). Compared with the separately selected Anchor-only model (which differed from Dual in fold 0; **Supplementary Table S14**), all four paired Dual minus Anchor-only CIs included zero (**Supplementary Table S8**).

On NDCG@5, Anchor-only exceeded Bsimple (0.8771 vs. 0.8558; $\Delta = +0.0214$ [+0.0047, +0.0396]). Bsimple selected anchor-space *k*NN (B4) in all three folds; both methods used the same five anchor measurements. Contrasts of Anchor-only NDCG@5 against B1, B2, B3, matched *K* = 0, and N1 all spanned zero. Under the primary LICOB selection weight ($\lambda_{\text{sel}} = 0.12$), Dual recovered fewer observed top-five drugs on average than B1 or matched *K* = 0 (1.95 vs. 2.08 and 2.13 hits), and more donor shortlists worsened than improved relative to B1 (28.9% vs. 15.8%; **Supplementary Table S3**). All paired Precision@5 CIs nonetheless included zero (**Fig. 4**; **Supplementary Table S8**).

In a post-hoc sensitivity analysis repeating the full LICOB pipeline with $\lambda_{\text{sel}} = 0.06$ (the weight used in the other cohorts; **Supplementary Table S10**), Anchor-only selections and predictions were unchanged across all three folds. The revised selection procedure chose different policies or model families for Dual in two folds, increasing Precision@5 from 0.3895 to 0.4263 (paired $\Delta = +0.0368$ [+0.0053, +0.0684]; 2.13 vs. 1.95 mean hits) while lowering the per-drug $\rho$ point estimate from 0.3974 to 0.3451 ($\Delta = -0.0523$ [−0.1147, +0.0026]). Under $\lambda_{\text{sel}} = 0.06$, Dual still improved per-drug $\rho$ and doubly centered interaction $\rho$ over B1 and its newly matched *K* = 0 model. The new *K* = 0 model had Precision@5 = 0.4368 (2.18 hits), and Dual showed no clear top-five gain over either baseline or additional benefit over Anchor-only (**Supplementary Table S10**).

In a separate exploratory analysis, increasing the number of fitting donors within LICOB inner cross-validation was associated with higher mean inner-validation NDCG@5 and per-drug $\rho$, with outer test folds held fixed (**Supplementary Fig. S4**; **Supplementary Methods S3**).

Across six exploratory drug-by-cohort evaluations for HCC multi-kinase inhibitors (lenvatinib, sorafenib, and regorafenib; unadjusted for multiple testing; **Supplementary Fig. S5**; **Supplementary Table S9**) [37], only LICOB lenvatinib showed a paired Dual per-drug gain over B1 whose 95% CI excluded zero (+0.348 [+0.035, +0.657]), while its Dual-versus-Anchor-only difference remained uncertain (−0.002 [−0.252, +0.215]). The remaining five evaluations had 95% CIs spanning zero across comparators, including negative absolute Dual correlations for LIMORE sorafenib (−0.042) and regorafenib (−0.197).

In **source-only 2D-to-3D transfer (LIMORE → LICOB; *Q* = 45 shared query drugs)**, a model trained on the LIMORE cell-line reference with a pan-cancer covariance prior (Stage 1 weight $\alpha = 0.25$; **Supplementary Methods S2**) was evaluated using five anchor responses measured in each test LICOB donor, with zero target training donors and no target-cohort RNA (**Fig. 4**). Anchor-only (*K* = 5) exceeded the anchor *k*NN baseline Bsimple (B4) on NDCG@5 (0.7812 vs. 0.7315; $\Delta = +0.0497$ [+0.0152, +0.0822]) and per-drug $\rho$ (0.3361 vs. 0.2727; +0.0634 [+0.0172, +0.1125]). Relative to the same model at *K* = 0, per-drug $\rho$ improved (+0.3361 [+0.2287, +0.4208]), whereas the NDCG@5 gain remained uncertain (+0.0323 [−0.0037, +0.0654]). Its per-drug difference from B2 was uncertain ($\Delta\rho = -0.0251$; 95% CI, −0.0749 to +0.0287; **Supplementary Table S8**).

In both within-cohort HCC analyses, Dual improved per-drug ranking over B1, whereas its advantage over B2 remained uncertain. In the post-hoc comparison using Dual's exact five anchors, $\Delta\rho$ was −0.0080 (95% CI, −0.0757 to +0.0535) in LIMORE and +0.0694 (−0.0113 to +0.1618) in LICOB (**Supplementary Table S14**). Top-five gains over B1 were uncertain in both cohorts. Compared with separately selected Anchor-only models, Dual improved Precision@5 in LIMORE, whereas the corresponding differences in LICOB remained uncertain under both selection weights.

---

# 3. Discussion

Responses to five anchor drugs add predictive information beyond baseline gene expression across pan-cancer 2D screens (*n* = 938 distinct cell lines). Dual outperformed RNA-only (B1) and matched zero-anchor models across all four metrics (**Supplementary Table S2**). A scalar sensitivity adjustment (B2) raised per-drug $\rho$ from 0.3544 to 0.4729; Dual reached 0.5231, exceeding this control by 0.0503 (95% CI, +0.0411 to +0.0596). The advantage remained positive in the post-hoc comparison using Dual's exact five anchors (**Supplementary Table S14**). The clearest gain was in ranking samples by their in vitro sensitivity to each drug, whereas within-sample ranking had limited headroom because the drug-mean baseline already achieved NDCG@5 ≈ 0.944. Relative to RNA-only B1, Dual increased the mean number of true top-five compounds recovered per shortlist from 3.25 to 3.32.

Our study builds on response-panel prediction and transcriptomic adaptation methods [15–20] (**Supplementary Table S1**). Within the present cohorts, we quantify the gains from five measured responses using a fixed query panel, matched zero-anchor predictions, and sample-sensitivity controls. We evaluate both drug ranking within samples and sensitivity ranking across samples, and examine how concentration and replicate choices affect these outcomes. The results characterize the value of the additional measurements under this protocol; comparative performance against other response-panel or foundation-model methods requires evaluation under matched splits, query panels, measurement budgets, and assay conditions (**Supplementary Methods S3**).

In the pan-cancer aggregate, Dual improved relative-response z-NDCG@5 and top-20% responder AUROC over B1, whereas the z-Precision@5 difference remained uncertain; relative-response top-five recovery varied across screens (**Supplementary Table S13**). Per-drug gains extended across groups defined by source-reported target overlap. Exploratory adjustment for the RNA proliferation proxy or *ABCB1* expression changed the pan-cancer Dual–B1 per-drug difference by less than 0.001. The RNA proliferation score is an indirect proxy rather than a measured growth rate.

Retrospective analysis of viability measurements from 2D cell cultures showed that assay requirements depended on the prediction goal. Several reduced-well designs met the fixed retrospective top-five ranking criteria while lowering per-drug correlation (**Table 2**; **Supplementary Table S6**), indicating that shortlist non-inferiority does not imply preserved per-drug stratification and that assay design should match the intended prediction task. At a fixed single-plate 92-well budget, the two CTRPv2 options also illustrate a practical trade-off between denser concentration coverage and replicate-based quality control (**Table 2**; **Supplementary Table S7**).

In GDSC2 Dual, reconstructing response summaries from raw curves accounted for 76.2% of the total correlation decrease from published anchors to the three-concentration design (Reduced-3pt). Although the same trapezoidal estimator was used across full and reduced grids to compare concentration thinning consistently, reconstruction also changed normalization, quality control, and calibration, preventing attribution to a single preprocessing step. It nevertheless highlights the need to align response processing between reference data and new assays [30–34].

In the exploratory HCC cohorts, Dual improved per-drug ranking over gene expression alone. Its per-drug advantage over B2 and its top-five advantage over gene expression alone remained uncertain. Compared with separately selected Anchor-only models, Dual achieved higher Precision@5 in LIMORE, whereas all four Dual-versus-Anchor-only intervals in LICOB included zero. Under the primary selection weight ($\lambda_{\text{sel}} = 0.12$), Dual recovered fewer observed top-five drugs than B1 on average in LICOB, with an uncertain paired difference.

Reference size, biological composition, drug panels, assay protocols, and model selection differed across HCC cohorts. In LIMORE, the nested predictor had lower per-drug $\rho$ and NDCG@5 than fixed Family A in a post-hoc comparison on the same held-out lines (**Supplementary Table S14**). LICOB model choices and shortlist performance also changed with the selection weight (**Supplementary Table S10**). These findings show that performance within these cohorts was sensitive to modeling choices.

These between-cohort differences prevent attribution of the HCC results to cohort size or culture format alone. The original LICOB study reported molecular and growth differences in its broader biobank [39], but we did not reassess those properties in the 38 donors analyzed here. Measured doubling time was available for only 27 of the LIMORE lines analyzed here; exploratory adjustment within this subset yielded an uncertain change in the Dual–B1 difference (**Supplementary Table S13**).

In an exploratory analysis within LICOB, using more donors for model fitting was associated with higher mean inner-validation performance (**Supplementary Fig. S4**). This trend motivates controlled comparisons with evaluation samples and drug panels held fixed to test whether larger references improve shortlist recovery and whether adding RNA provides further benefit.

This study has several limitations. Predictions target unseen cell lines or donors within a fixed compound library rather than novel chemical scaffolds, and outcomes were based on in vitro viability. Because all five cohorts were examined during exploratory development, the nested evaluations remain retrospective even though final frozen predictions were scored once.

The retrospective reduced-well analysis was limited to 2D cultures because LICOB lacked raw dose–response curves [39]. The well-budget estimates exclude RNA sequencing and reference-atlas costs and assume 12 unshared control wells per sample. In CTRPv2, raw-curve subsampling covered 271 of 622 eligible cell lines (43.6%; **Supplementary Fig. S3**), leaving possible selection bias from unmeasured differences. The candidate 2D designs require prospective assessment of edge effects, batch drift, and plate-level quality control across independent batches; active experimental design frameworks for scalable screening [43] address sequential measurement selection in distinct settings (including drug combinations), and assay design for organoids also requires dedicated investigation [14,35,36].

Across the retrospective pan-cancer screens, five anchor measurements improved in vitro per-drug sensitivity ranking, with smaller gains in within-sample shortlists. The exploratory HCC analyses showed per-drug gains over gene expression alone, with uncertain additional gains over the scalar sensitivity control and uncertain top-five gains over gene expression alone. A prospective study should fix the anchor panel, predictor, and endpoints before evaluating an independently collected series of cell lines or organoids.

---

# 4. Methods

## 4.1 Cohorts, targets, RNA normalization, and lineage blocking

Compound identities were harmonized across all datasets using canonical parent InChIKeys (identifying shared active parent structures across salt and stereoisomeric forms; target annotation encoding in **Supplementary Methods S1**). Samples were matched by biological lineage or donor ID. The three pan-cancer 2D screens were CTRPv2 (622 eligible of 720 harmonized lines; 68 drugs, 60 query) [4,5], GDSC2 (680 of 714; 68 drugs, 60 query) [6,7], and PRISM20Q2 (430 of 704; 68 drugs, 60 query) [8]. We selected these large 2D screens for their broad CCLE/DepMap RNA sequencing overlap and complementary assay platforms (CTRPv2 16-dose duplicate CellTiter-Glo, GDSC2 seven-dose luminescence, and PRISM20Q2 pooled barcoded viability). Together they contained 938 distinct eligible cell lines across 28 tissues, matched to CCLE/DepMap baseline gene expression covering 17,871 aligned genes [9]. Eligible 60-drug overlaps comprised 426 lines between CTRPv2 and GDSC2, 304 between CTRPv2 and PRISM20Q2, and 277 between GDSC2 and PRISM20Q2, with 213 lines present in all three screens.

Only 24 parent compounds were shared across all three pan-cancer screens, and only four met the ≥80% lineage-coverage threshold in every screen. We therefore constructed a separate dense panel for each pan-cancer screen: eligible compounds (≥80% coverage) were prioritized by membership in the initial multi-source core compound registry, then descending coverage and lexical compound ID, and capped at 68 to match the complete LIMORE library size.

Exploratory HCC analyses used LIMORE 2D cell lines (*Q* = 60; 17,871-gene RNA) [38] and LICOB 3D adult HCC PDOs (*n* = 38 donors, with organoid lines and regions aggregated per donor; all 76 aligned drugs, *Q* = 68; 14,421-gene RNA) [39]. For LIMORE, we reused the 50-cell-line adult-HCC holdout roster constructed in our preceding analysis of the source resource [38] (**Supplementary Methods S3**). Identity metadata were used to exclude lineages represented in the registered GDSC1/2, CTRPv2, and PRISM20Q2 source rosters; one cell line was retained per lineage family, and the first 50 eligible families were selected in lexical order of the retained LIMORE cell-line IDs.

Source-only LIMORE → LICOB transfer evaluated *n* = 38 test LICOB donors with 0 target training donors and 0 target RNA features, using 53 shared drugs matched at ≥80% LIMORE coverage (45 query drugs) and *K* = 5 anchor responses measured in each test donor.

The baseline molecular input was bulk RNA sequencing from DepMap Public 25Q3 for the three pan-cancer screens [9], GEO GSE97098 for LIMORE [38], and the DrugDis LICOB expression release for the organoids [39]. We started from the deposited expression matrices and checked that sample and gene identifiers were unique and all expression values were finite before aligning genes to the reference axes (**Supplementary Methods**). No expression values were imputed. For LICOB, the 14,421-gene axis was constructed by exact HGNC gene-symbol intersection of the 23,121 unique symbols in DrugDis `LICOB.parquet` with the 17,871-gene DepMap/LIMORE protein-coding reference axis (excluding 8,700 non-overlapping symbols without alias remapping; ordered gene lists are provided in the reproducibility package, **Supplementary Methods S1 and S3**). We used within-profile ranking and training-fitted transformations without fitting an across-cohort batch correction. Sequencing quality control was performed by the source studies, and drug-response missingness was handled separately using the observed-query mask.

For profile $i$, we transformed the average within-profile gene rank $R_{ig}$ to $u_{ig}=(R_{ig}-0.5)/G-0.5$ across $G$ aligned genes and then averaged the rank vectors within each lineage or donor. The RNA kernel standardized these rank profiles using gene-wise training means and standard deviations before clipping. Models using RNA principal components fitted PCA separately to the centered training rank profiles and projected evaluation profiles onto those axes. Component scores were scaled using the standard deviations of the training scores and zero-padded to 16 components where necessary (**Supplementary Methods**).

We averaged observed drug-response values within each lineage or donor and drug before aligning the response matrix to the panel. Higher values indicated greater sensitivity. CTRPv2 used negative AUC in its native area units, GDSC2 and PRISM20Q2 used negative AUC in $[-1,0]$, LIMORE used native Activity Area, and within-cohort LICOB used negative fitted AUC from Ji et al. Supplementary Table S6 [39]. Doubling time was available for part of LIMORE, and coverage was insufficient for a uniform five-cohort growth-rate endpoint (**Supplementary Table S13**). For source-only LIMORE → LICOB transfer, we min–max scaled the full LIMORE training activity-area matrix and expressed LICOB sensitivity as $1-\mathrm{AUC}$.

We assigned lineages or donors to three outer folds by deterministic hashing and kept shared DepMap lineages together across screens (516 CTRPv2–GDSC2, 564 CTRPv2–PRISM20Q2, and 489 GDSC2–PRISM20Q2 exact overlaps in the harmonized rosters before eligibility filtering). LICOB had 25 to 26 outer-training donors and 12 to 13 held-out donors per fold, with 16 to 18 fitting donors in the full inner-training splits.

For matched comparisons with the preceding benchmark, we reused its fold-specific eight-drug candidate anchor pools ($A8$) and complementary query panels ($Q8$; provenance in **Supplementary Methods S3**). Each outer candidate pool had originally been selected using only that outer fold's training data, although the outer splits themselves had been examined during earlier exploratory work.

Within each inner training split, a new eight-compound reserve was constructed from that split's training data alone (requiring ≥80% inner-training coverage, nonzero training variance, and coverage within two percentage points of the eighth highest coverage) via greedy max-min chemical and target diversity. The fixed outer-fold pool was used for the outer evaluation and in the separately labeled post-hoc same-pool comparison. The selected policy was then applied within the outer eight-compound candidate pool while holding the query panel fixed across *K* = 0, 1, 3, 5, and 8. The unmasked query panels ranged from 45–68 drugs (45 in transfer, 60 in pan-cancer and LIMORE, and 68 in LICOB). Held-out eligibility required complete candidate anchor observations and ≥15 observed query responses (observed pan-cancer queries per line: 35–60, median 55–60), scored on identical observed masks.

## 4.2 Anchor policies, model families, and locked controls

Within each outer training fold (three nested inner folds; formulations and grids in **Supplementary Methods S1 and S2**), Stage 1 compared supervised selection, unsupervised diversity, and three fixed-seed random orderings within each training-only eight-compound inner reserve. Supervised policies used greedy forward selection maximizing inner NDCG@5, composite Dual utility, or RNA-residual utility with one-swap refinement at *K* = 5; unsupervised policies used chemical Tanimoto diversity, log-determinant diversity, or RNA-residual log-determinant diversity. The three random orderings served as diagnostic controls and were excluded from selection of the final policy. Inner cross-validation selected among the non-random policies using mean validation utility $\text{NDCG@5} + \lambda_{\text{sel}}\,\rho$, choosing supervised greedy policies in 25 of 31 task–modality folds and unsupervised diversity in five of six LICOB folds (**Supplementary Table S4**). Whereas nested evaluation selected anchors separately within each outer training fold, prospective deployment would fit this Stage 1 procedure once to the complete reference atlas to define a single five-drug panel.

Stage 2 compared four model families for combining RNA profiles with up to eight anchor responses (**Supplementary Fig. S2**):

* **Family A (Kernel and empirical Bayes):** Empirical Bayes covariance shrinkage (choosing between a chemical-similarity prior and a pan-cancer empirical correlation prior; **Supplementary Methods S2**), masked Gaussian RBF kernel ridge [44], and rank-16 separable Nyström product ridge regression [45].
* **Family B (Gradient boosting):** LightGBM [40] models trained with L2, Huber, or LambdaRank [41] objectives, together with regression–ranking blends capturing nonlinear tabular interactions and direct top-five ranking losses.
* **Family C (Set-conditioned neural process):** An anchor-order-invariant neural process using set attention and feature-wise linear modulation (FiLM) conditioning [42], implemented in PyTorch.
* **Family D (Two-stage reranker):** Out-of-fold Family A predictions combined with a LightGBM LambdaRank [40,41] top-*M* shortlist reranker, first predicting continuous responses and then reranking the top-*M* candidates.

The HCC models had two pathways for a pan-cancer covariance prior. The selected empirical Bayes model in Family A or the first stage of Family D used positive pan-cancer shrinkage ($\alpha = 0.25$) in 4 of 12 within-cohort task–modality fits and the source-only transfer fit. Families B and D also received a fixed empirical Bayes feature using the pan-cancer prior with $\alpha = 0.25$. The fixed feature supplied the prior to two additional within-cohort fits, bringing the within-cohort total to 6 of 12. **Supplementary Table S10** summarizes the LICOB selections; the full fold-level prior audit in **Supplementary Methods S2 and S3** records both prior pathways, contributing screens, and evaluated identities across the HCC analyses.

We tuned each family by grid search with expansion at either boundary within predefined admissible ranges (**Supplementary Methods S2**). The inner selection objective was $\text{NDCG@5} + \lambda_{\text{sel}}\,\rho$, with selection weight $\lambda_{\text{sel}} = 0.06$ (or $\lambda_{\text{sel}} = 0.12$ on LICOB, distinct from ridge regularization penalties $\lambda$ in Family A). The LICOB selection weight was chosen after exploratory scoping prior to the final nested run and applied across Stage 1 selection and Stage 2 tuning. This assigned twice the weight to per-drug correlation as in the other cohorts; the full-pipeline analysis at $\lambda_{\text{sel}} = 0.06$ assesses sensitivity to that exploratory choice (**Supplementary Table S10**).

Within each outer fold and input modality, inner cross-validation selected one model family and hyperparameter configuration (Family A in 8 of 15 Dual folds; Family D in 10 of 16 Anchor-only folds), and the resulting fitted model was held fixed across *K* = 0 to 8, including the matched *K* = 0 and *K* = 5 comparisons.

Locked controls comprised:

* **B0:** Training drug mean (sample-independent baseline).
* **B1:** Separable RNA $\times$ chemical structure kernel ridge fitted on training data using baseline gene expression as the sole sample input (no anchors).
* **B2 and B3:** B2 applied a sample-specific scalar shift and B3 applied a shrunken intercept and positive-slope adjustment estimated from anchor responses. Both adjusted an anchor-free baseline ($b_{id} \in \{\text{B0}, \text{B1}\}$ when RNA was available, or B0 otherwise) selected by inner cross-validation. These controls tested whether overall sample sensitivity could explain the anchor gains (all nine pan-cancer folds, 2/3 LIMORE folds, and 2/3 LICOB folds selected B1; **Supplementary Methods S1**).
* **B4 and Bsimple:** Anchor-space *k*-nearest neighbors (B4; $k \in \{3, 5, 10\}$) and **Bsimple** (best inner baseline among B0–B4: B1 in 9/9 pan-cancer folds; B4 in 2/3 LIMORE folds, 3/3 LICOB folds, and transfer). When B4 was selected, Bsimple used the same five anchors as Anchor-only. Comparisons with Dual used the same anchor budget and observed query responses.
* **Dual (*K* = 0) and permutations:** Same fitted Dual model evaluated with zero anchors (**Dual *K* = 0**), complete anchor-response vectors permuted across held-out samples (**N1** for Anchor-only and **N1-Dual** for Dual), and permuted RNA (**N2** for Dual; contrasts in **Supplementary Tables S2 and S8**).

## 4.3 Raw-curve subsampling and shared training-only calibration

The raw archives contained 1,512,411 CTRPv2 and 574,896 GDSC2 well-level records. CTRPv2 measured 16 concentrations in duplicate after 72 h exposure. Profiles matched by single-nucleotide polymorphisms used the archived plate-level log-ratio $L$ to compute fractional viability $2^{\min(L,0)}$ [4]. GDSC2 seeded cells 24 h before 72 h drug exposure. For raw intensity $I$, its fractional viability was
$$V=\operatorname{clip}\!\left[\frac{I-\overline{I}_{\mathrm{blank}}}{\overline{I}_{\mathrm{vehicle}}-\overline{I}_{\mathrm{blank}}},\,0,\,1\right].$$
The control means came from the same plate, scan and model. Quality control required a positive denominator, at least eight vehicle wells (NC-1), at least four blank wells, and $Z'\ge0.3$ [6,7,46]. PRISM20Q2 pooled barcoded viability data lacked per-line 96-well grids. The designs use five measured anchors and 12 unshared control wells per sample, so $W=12+\sum_{k=1}^5\mathrm{doses}_k\,\mathrm{replicates}_k$ (Supplementary Fig. S1).

Dose grids were fixed for each candidate anchor using inner-training fold 0, matching concentration values within a ±2% relative tolerance. Reduced multi-dose subgrids selected measured $\log_{10}(\mu\text{M})$ points closest to equally spaced targets with endpoints fixed. Single-dose schedules selected the concentration nearest two thirds of the logarithmic interval (independent of drug identity), and single-replicate schedules selected the first replicate ordered by barcode.

We summarized every reconstructed multi-dose curve by normalized trapezoidal $-\text{AUC}$ over log concentration, including the seven-point GDSC2 full grid, to keep response summarization consistent across full and reduced grids and avoid unstable nonlinear fits on sparse grids. Prediction models remained fixed throughout.

For each anchor drug and fold, an affine map with a non-negative slope fitted to at least 20 nonconstant inner-training pairs aligned the reconstructed full-grid negative AUC to the published anchor scale. The same map was applied to all multi-concentration schedules. A single concentration produces $-\mathrm{viability}$ rather than a trapezoidal $-\mathrm{AUC}$, so it was first mapped to the full-grid AUC scale using a separate training-only affine fit. The shared full-to-native map was then applied.

## 4.4 Evaluation metrics, aggregation rules, and reproducibility analyses

Primary sample eligibility required ≥15 observed query responses (see **Cohorts, targets, RNA normalization, and lineage blocking**). Let $m_i$ denote the number of observed query responses for sample *i*. For $m_i \ge 5$, **within-sample ranking** was evaluated using **NDCG@5** [47] (with tie-adjusted linear normalized rank gains $g_{id} = (\text{rank}(y_{id}) - 1)/(m_i - 1)$ removing target scale differences across screens and discount $1/\log_2(j+1)$ at rank $j = 1, \dots, 5$) and **Precision@5** (expected top-five overlap adjusted for ties divided by 5).

**Across-sample sensitivity** ranking was measured by **per-drug $\rho$**, averaging per-drug Spearman correlations across valid drugs per fold. In tissue-stratified pan-cancer analyses, per-drug $\rho$ required ≥10 eligible lines per tissue–screen stratum (53 strata).

**Interaction** correlation (**doubly centered interaction $\rho$**) assessed sample-by-drug variation after removing overall sample sensitivity and mean drug potency: row and column means were removed alternately for 24 iterations on observed entries, separately for the response and prediction matrices, before computing Spearman correlation across residual entries (requiring ≥3 lines per tissue–screen stratum in stratified analyses, yielding 66 strata).

Paired cluster bootstraps with 2,000 draws estimated percentile 95% CIs. In the main anchor benchmark, distinct cell-line identities were resampled jointly across screens; NDCG@5 and Precision@5 were weighted across outer folds by resampled sample counts, correlations were averaged equally across folds, and pan-cancer macro averaged equally across the three screens. Within each screen, the raw-curve subsampling module gave equal weight to all three outer folds for every metric and paired contrast regardless of complete-curve attrition.

Sample-count weighting, replay checks, and replicate AUC precision are detailed in Supplementary Methods S3. Additional comparisons used the same held-out support and training-only calibration or tuning where applicable. CTRPv2 composition analyses (271 included vs. 351 excluded lines; **Supplementary Fig. S3**) used a chi-square test across tissues with ≥10 lines plus a grouped <10-line category, alongside Mann–Whitney U and Kolmogorov–Smirnov tests on baseline gene-expression PC1–PC5 and response mean.

## Data availability

The input data were obtained from CTRPv2.1, GDSC2, PRISM 20Q2, DepMap Public 25Q3, LIMORE (GEO GSE97098), and the LICOB response tables and DrugDis expression release. Source data for the figures and tables, ordered gene lists, analysis outputs, and provenance records are provided in the accompanying reproducibility package (`PaperA_v28_Reproducibility_Package.zip`) and archived under `paper_a_h1_anchor/` in [honbul/vcell_liver](https://github.com/honbul/vcell_liver/tree/main/paper_a_h1_anchor). **Supplementary Methods S3** specifies source versions, access conditions, and artifact locations.

## Code availability

Analysis, verification, and figure-generation code is provided in `PaperA_v28_Reproducibility_Package.zip` and archived under `paper_a_h1_anchor/scripts/` in [honbul/vcell_liver](https://github.com/honbul/vcell_liver/tree/main/paper_a_h1_anchor), alongside the pinned core pipeline branches in the same repository. **Supplementary Methods S3** documents the code commits, SHA-256 checksums, and links between scripts and reported outputs.

**Author contributions, competing interests, and funding:** [To be completed prior to submission]

---

# References

1. Adam, G. et al. Machine learning approaches to drug response prediction: challenges and recent progress. *npj Precis. Oncol.* **4**, 19 (2020).
2. Baptista, D., Ferreira, P. G. & Rocha, M. Deep learning for drug response prediction in cancer. *Brief. Bioinform.* **22**, 360–379 (2021).
3. Sharifi-Noghabi, H. et al. Drug sensitivity prediction from cell line-based pharmacogenomics data: guidelines for developing machine learning models. *Brief. Bioinform.* **22**, bbab294 (2021).
4. Seashore-Ludlow, B. et al. Harnessing connectivity in a large-scale small-molecule sensitivity dataset. *Cancer Discov.* **5**, 1210–1223 (2015).
5. Rees, M. G. et al. Correlating chemical sensitivity and basal gene expression reveals mechanism of action. *Nat. Chem. Biol.* **12**, 109–116 (2016).
6. Yang, W. et al. Genomics of Drug Sensitivity in Cancer (GDSC): a resource for therapeutic biomarker discovery in cancer cells. *Nucleic Acids Res.* **41**, D955–D961 (2013).
7. Iorio, F. et al. A landscape of pharmacogenomic interactions in cancer. *Cell* **166**, 740–754 (2016).
8. Corsello, S. M. et al. Discovering the anti-cancer potential of non-oncology drugs by systematic viability profiling. *Nat. Cancer* **1**, 235–248 (2020).
9. Ghandi, M. et al. Next-generation characterization of the Cancer Cell Line Encyclopedia. *Nature* **569**, 503–508 (2019).
10. Letai, A. et al. Functional precision oncology: testing tumors with drugs to identify vulnerabilities and novel combinations. *Cancer Cell* **40**, 26–35 (2022).
11. Snijder, B. et al. Image-based ex-vivo drug screening for patients with aggressive haematological malignancies: interim results from a single-arm, open-label, pilot study. *Lancet Haematol.* **4**, e595–e606 (2017).
12. Kornauth, C. et al. Functional precision medicine provides clinical benefit in advanced aggressive hematologic cancers and identifies exceptional responders. *Cancer Discov.* **12**, 372–387 (2022).
13. Malani, D. et al. Implementing a functional precision medicine tumor board for acute myeloid leukemia. *Cancer Discov.* **12**, 388–401 (2022).
14. Pauli, C. et al. Personalized in vitro and in vivo cancer models to guide precision medicine. *Cancer Discov.* **7**, 462–477 (2017).
15. Yassaee Meybodi, F. & Eslahchi, C. Predicting anti-cancer drug response by finding optimal subset of drugs. *Bioinformatics* **37**, 4509–4516 (2021).
16. Abdel-Rehim, A. et al. Establishing predictive machine learning models for drug responses in patient derived cell culture. *npj Precis. Oncol.* **9**, 180 (2025).
17. Abdel-Rehim, A. et al. Drug response profile-based machine learning enables strategic cell line and compound selection for drug development. *Bioinformatics* **42**, btag293 (2026).
18. Sederman, C. et al. A precision oncology-focused deep learning framework for personalized selection of cancer therapy. Preprint at *bioRxiv* https://doi.org/10.1101/2024.12.12.628190 (2024).
19. Pichotta, K. et al. A pan-cancer ex vivo drug screen atlas for functional precision oncology. Preprint at *bioRxiv* https://doi.org/10.64898/2026.02.14.705918 (2026).
20. de Mathelin, A., Tosh, C. & Tansey, W. ScreenShot: a foundation model for few-shot combination drug screening. Preprint at *arXiv* https://arxiv.org/abs/2608.12219 (2026) [accepted at NeurIPS 2026].
21. Ma, J. et al. Few-shot learning creates predictive models of drug response that translate from high-throughput screens to individual patients. *Nat. Cancer* **2**, 233–244 (2021).
22. Meng, H., Chen, R., Chen, B. & Zhou, J. AnchorDrug: A system for drug-induced gene expression prediction in new contexts through active learning. *Proc. SIAM Int. Conf. Data Min. (SDM)*, 447–456 (2025).
23. Ianevski, A. et al. Single-cell transcriptomes identify patient-tailored therapies for selective co-inhibition of cancer clones. *Nat. Commun.* **15**, 8579 (2024).
24. Carli, F. et al. Learning and actioning general principles of cancer cell drug sensitivity. *Nat. Commun.* **16**, 1654 (2025).
25. Carli, F. et al. CellHit: a web server to predict and analyze cancer patients' drug responsiveness. *Nucleic Acids Res.* **53**, W143–W150 (2025).
26. Liu, C. et al. An improved anticancer drug-response prediction based on an ensemble method integrating matrix completion and ridge regression. *Mol. Ther. Nucleic Acids* **21**, 676–686 (2020).
27. Bernett, J. et al. Critical evaluation of drug response prediction models with DrEval. *Nat. Commun.* **17**, 4238 (2026).
28. Partin, A. et al. Benchmarking community drug response prediction models: datasets, models, tools, and metrics for cross-dataset generalization analysis. *Brief. Bioinform.* **27**, bbaf667 (2026).
29. Costello, J. C. et al. A community effort to assess and improve drug sensitivity prediction algorithms. *Nat. Biotechnol.* **32**, 1202–1212 (2014).
30. Haibe-Kains, B. et al. Inconsistency in large pharmacogenomic studies. *Nature* **504**, 389–393 (2013).
31. Haverty, P. M. et al. Reproducible pharmacogenomic profiling of cancer cell line panels. *Nature* **533**, 333–337 (2016).
32. Mpindi, J. P. et al. Consistency in drug response profiling. *Nature* **540**, E5–E6 (2016).
33. Smirnov, P. et al. PharmacoGx: an R package for analysis of large pharmacogenomic datasets. *Bioinformatics* **32**, 1244–1246 (2016).
34. Hafner, M. et al. Growth rate inhibition metrics correct for confounders in measuring sensitivity to cancer drugs. *Nat. Methods* **13**, 521–527 (2016).
35. Vlachogiannis, G. et al. Patient-derived organoids model treatment response of metastatic gastrointestinal cancers. *Science* **359**, 920–926 (2018).
36. Ooft, S. N. et al. Patient-derived organoids can predict response to chemotherapy in metastatic colorectal cancer patients. *Sci. Transl. Med.* **11**, eaay2574 (2019).
37. Llovet, J. M. et al. Hepatocellular carcinoma. *Nat. Rev. Dis. Primers* **7**, 6 (2021).
38. Qiu, Z. et al. A pharmacogenomic landscape in human liver cancers. *Cancer Cell* **36**, 179–193.e11 (2019).
39. Ji, S. et al. Pharmaco-proteogenomic characterization of liver cancer organoids for precision oncology. *Sci. Transl. Med.* **15**, eadg3358 (2023).
40. Ke, G. et al. LightGBM: a highly efficient gradient boosting decision tree. *Adv. Neural Inf. Process. Syst.* **30**, 3146–3154 (2017).
41. Burges, C. J. C. From RankNet to LambdaRank to LambdaMART: an overview. Microsoft Research Technical Report MSR-TR-2010-82 (2010).
42. Perez, E. et al. FiLM: visual reasoning with a general conditioning layer. *Proc. AAAI Conf. Artif. Intell.* **32** (2018).
43. Tosh, C. et al. A Bayesian active learning platform for scalable combination drug screens. *Nat. Commun.* **16**, 156 (2025).
44. Saunders, C., Gammerman, A. & Vovk, V. Ridge regression learning algorithm in dual variables. *Proc. 15th Int. Conf. Mach. Learn. (ICML)*, 515–521 (1998).
45. Williams, C. K. I. & Seeger, M. Using the Nyström method to speed up kernel machines. *Adv. Neural Inf. Process. Syst.* **13**, 682–688 (2001).
46. Zhang, J.-H., Chung, T. D. Y. & Oldenburg, K. R. A simple statistical parameter for use in evaluation and validation of high throughput screening assays. *J. Biomol. Screen.* **4**, 67–73 (1999).
47. Järvelin, K. & Kekäläinen, J. Cumulated gain-based evaluation of IR techniques. *ACM Trans. Inf. Syst.* **20**, 422–446 (2002).

---

# Supplementary Information

## Supplementary Methods: Model Formulations, Controls, and Implementation Notes

The analysis started with released expression matrices. Source laboratories performed the sequencing and their own QC. Our matrix checks were performed before within-profile ranking and fold-specific model fitting.

| Cohort | Deposited expression matrix | Matrix checks, exclusions, and aligned axis | Evaluation unit |
| --- | --- | --- | --- |
| CTRPv2, GDSC2, PRISM20Q2 | DepMap Public 25Q3 `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`, $\log_2(\mathrm{TPM}+1)$ | Default entry per model (`IsDefaultEntryForModel == "Yes"`), unique HGNC symbols parsed from `SYMBOL (ENTREZ)` headers (ambiguous symbols dropped), intersected with LIMORE protein-coding genes (17,871 unique genes, lexically ordered in `RNA_Gene_Axis_17871_PanCancer_LIMORE.tsv`). Zero non-finite values; zero imputed values. | Cell lineage |
| LIMORE | GEO GSE97098 `GSE97098_HCC81.genes.fpkm_table.log2.txt.gz`, $\log_2(\mathrm{FPKM}+1)$ | Filtered to `geneType == "protein_coding"` with non-missing unique `gene_symbol` and `ensembl_gene_id`; matched sample IDs, finite nonnegative values (0 non-finite, 0 imputed). Aligned to the same 17,871-gene axis. | 50 cell lineages |
| LICOB | DrugDis `omics_mrna_raw/LICOB.parquet` at `fc66d2991e499a03b92778347a8a251d0bd9eb7c` | 65 profiles × 23,121 genes in the release; unique sample/gene IDs and complete finiteness asserted (0 non-finite, 0 imputed). Exact HGNC gene-symbol intersection with the 17,871-gene DepMap/LIMORE reference axis yielded 14,421 genes (8,700 non-overlapping symbols excluded; zero alias remapping; lexically ordered in `COLD/rna.parquet` and `RNA_Gene_Axis_14421_LICOB.tsv`). All 14,421 symbols matched the author matrix (min rank correlation $\ge 0.90$; 7,123-gene prefix check in 43 models gave median Spearman 0.9986, fifth percentile 0.9972). Original expression unit is unspecified in the source schema. | 43 organoid models aggregated to 38 adult donors |

All retained expression matrices were finite, and no expression values were imputed. Across all cohorts, we applied within-profile ranking and training-fold-fitted transformations without fitting an across-cohort batch correction; within-profile ranking standardizes marginal profile scale and is not claimed to remove cross-cohort batch effects. Within profile $i$, $u_{ig}=(R_{ig}-0.5)/G-0.5$ uses the average tied rank $R_{ig}$ among $G$ aligned genes. Rank vectors were averaged within each lineage or donor. Observed responses were averaged separately for each lineage–compound or donor–compound pair before ordering by the drug panel. Training-only drug summaries were mean $\bar y_d$ and scale $\sigma_d=\max[\operatorname{SD}_{\mathrm{train}}(y_{\cdot d}),0.10\,\operatorname{median}_d\operatorname{SD}_{\mathrm{train}}(y_{\cdot d}),10^{-8}]$.

For the RNA kernel, $x_{ig}=\operatorname{clip}[(u_{ig}-\mu_g)/\max(s_g,0.05),-8,8]$ uses the training gene means $\mu_g$ and training standard deviations $s_g$. For PCA, let $C=U_{\mathrm{train}}-\mathbf{1}\mu^\top$ be the centered matrix of rank profiles. With $CC^\top=V\operatorname{diag}(\ell)V^\top$, retain the largest $r=\min(16,n_{\mathrm{train}}-1)$ eigenpairs and set $d_j=\sqrt{\max(\ell_j,10^{-5})}$. The training scores are $V_r\operatorname{diag}(d)$ and held-out scores are $(U_{\mathrm{held}}-\mathbf{1}\mu^\top)C^\top V_r\operatorname{diag}(1/d)$. Both are divided component-wise by the training score SD (floor $10^{-5}$) and zero-padded to 16. PCA takes centered ranks directly. Dual models in Families B, C and D receive the 16 component scores.

For a sample $i$ and query drug $d$, let $A=(a_1,\ldots,a_K)$ denote the measured anchor subset, $y_{iA}$ its responses and $b_{id}$ the anchor-free base. Dual starts with the B1 RNA prediction and Anchor-only starts with the training drug mean. B2 and B3 use the base selected by inner validation.

### S1. Locked Baseline Controls (B0–B4)

* **B0 (Drug mean):** $\hat{y}_{id}^{(0)} = \overline{y}_d$ for all samples $i$ and query drugs $d$.
* **B1 (Baseline gene expression $\times$ chemical structure kernel ridge):** Uses baseline gene expression as the sole sample input alongside fixed chemical structure features for the reference compounds, with no functional anchor measurements. Let $\nu = \frac{1}{n_{\text{train}}}\sum_{j=1}^{n_{\text{train}}} \|x_j\|_2^2$. The RNA cell kernel combines linear and Gaussian RBF terms,
  $$K_{\text{RNA}}(x, x') = \frac{1}{2}\left(\frac{x^\top x'}{\nu} + \exp\left(-\frac{\|x - x'\|_2^2}{2\nu}\right)\right).$$
  The drug structure kernel combines 2,048-bit Morgan fingerprint Tanimoto similarity $S_{\text{Tanimoto}}$ and cosine similarity of tokenized source target annotations $S_{\text{target}}$ (extracting uppercase gene-target tokens matching regex `[A-Z][A-Z0-9-]{1,12}` from source target labels via `nextgen_h1_anchor/models.py`, assigning zero pairwise similarity when annotations are empty),
  $$K_{\text{chem}} = 0.65\,I + 0.15\,S_{\text{Tanimoto}} + 0.10\,S_{\text{target}} + 0.10\,\mathbf{1}\mathbf{1}^\top,$$
  where $I$ is the identity matrix and $\mathbf{1}\mathbf{1}^\top$ is the all-ones matrix. We fit masked conjugate-gradient ridge regression to the observed entries of the training residuals $Y - \overline{y}$ with regularization penalty $\lambda_{\text{B1}} = 4.0$, solving for the bilinear coefficient matrix $C$ to obtain $\hat{y}_{i}^{\text{B1}} = \overline{y} + K_{\text{RNA}}(x_i, X_{\text{train}})\,C\,K_{\text{chem}}$. Out-of-fold RNA predictions $b^{\text{oof}}$ used as training residuals for Dual models are computed via an internal three-fold split (`fold_order`, salt `rna-oof`).
* **B2 (Scalar anchor shift) and B3 (Shrinkage affine anchor shift):**
  *Base-model selection:* When baseline gene expression was available, inner cross-validation (`nextgen_h1_anchor/tune.py`, `nextgen_h1_v2/baselines.py`) evaluated both anchor-free bases $b_{id} \in \{\hat{y}_{id}^{\text{B1}}, \overline{y}_d\}$ inside each outer training fold and selected the base achieving higher inner-CV NDCG@5, breaking ties by lower MAE; when target RNA was unavailable, $b_{id} = \overline{y}_d$.
  *Shift and affine corrections:* For anchor residuals $\delta_{ia} = y_{ia} - b_{ia}$ and sample mean shift $\overline{\delta}_i = \frac{1}{K}\sum_{a \in A}\delta_{ia}$, B2 applies $\hat{y}_{id}^{(2)} = b_{id} + \overline{\delta}_i$. B3 regularizes both sample intercept shift ($\tau = 5.0$) and positive slope around the sample's anchor mean $\overline{b}_{iA} = \frac{1}{K}\sum_{a\in A} b_{ia}$, letting $u_{ia} = b_{ia} - \overline{b}_{iA}$ and $\tilde{\sigma}_A^2 = \operatorname{median}_{a \in A}(\sigma_a^2)$:
  $$\hat{y}_{id}^{(3)} = b_{id} + \frac{K}{K + 5.0}\,\overline{\delta}_i + (\hat{\gamma}_i - 1)\,(b_{id} - \overline{b}_{iA}),$$
  $$\hat{\gamma}_i = \operatorname{clip}\left(1 + \frac{\sum_{a \in A} u_{ia}\delta_{ia}}{\sum_{a \in A} u_{ia}^2 + K\,\tilde{\sigma}_A^2},\, 0.25,\, 4.0\right).$$
  *Rank preservation and fold-level selections:* Because $\overline{\delta}_i$ is constant across drugs and $\hat{\gamma}_i \ge 0.25 > 0$, both controls share the same selected base within any single outer fold and preserve its within-sample drug ranks. Their NDCG@5 and Precision@5 therefore match B1 when B1 is selected in every fold, and differ slightly in HCC cohorts where B0 was selected in one fold. B2 also leaves the base's doubly centered interaction score unchanged, whereas B3's sample-specific slope can change that score:

| Cohort (Outer Folds) | Inner-CV Base Selection per Outer Fold | B2 / B3 Pooled Ranking Metrics | Comparison to Pure B1 / Dual (*K* = 5) |
| :------------------ | :------------------------------------- | :----------------------------- | :-------------------------------------- |
| Pan-cancer (9 folds across 3 screens) | B1 in 9/9 folds | NDCG@5 = 0.9519; Precision@5 = 0.6498 | Exact match to B1 |
| LIMORE 2D (3 folds) | B1 in folds 0–1 (*n* = 34; inner NDCG@5 0.8722 vs. 0.8488 and 0.8632 vs. 0.8544); B0 in fold 2 (*n* = 16; 0.8933 vs. 0.8910) | NDCG@5 = 0.8832; Precision@5 = 0.4640 | Distinct from pure B1 (0.8880 / 0.4680); Dual minus B2/B3 ΔNDCG@5 = +0.0102, ΔPrecision@5 = +0.0120 (**Supplementary Table S8**) |
| LICOB 3D (3 folds) | B0 in fold 0 (*n* = 13); B1 in folds 1–2 (*n* = 25) | NDCG@5 = 0.8722; Precision@5 = 0.4211 | Distinct from pure B1 (0.8697 / 0.4158) |
| LIMORE → LICOB transfer (1 fold, no RNA) | B0 (anchor-free drug mean only) | Identical base ordering under B2 and B3 | Reference base B0 |

* **B4 (Anchor-space *k*-nearest neighbors):** First computes squared Euclidean distances in standardized anchor space $z_{ia} = (y_{ia} - \overline{y}_a)/\sigma_a$ between sample $i$ and training samples with complete anchor observations. It then predicts the mean observed query response of the $k$ nearest training neighbors (falling back to $b_{id}$ when none of the $k$ neighbors are observed for drug $d$), with $k \in \{3, 5, 10\}$ selected by inner cross-validation.

### S2. Model Families A–D: Formulations, Inner Search Grids, and Prior Selections

The fixed-family comparison used the same measured anchors and queried responses within each panel and outer fold.

| Family | Inputs and RNA use | Fitting and loss | Search parameters |
| --- | --- | --- | --- |
| A | Anchor levels or residuals and a covariance or kernel. Dual uses the RNA base and may use the RNA kernel. | Empirical Bayes shrinkage, masked kernel ridge, or separable product ridge | Ridge penalty, prior weight, kernel width |
| B | Anchors and masks, compound features, base scores and RNA PCs for Dual | LightGBM regression, LambdaRank or a blend | Objective, learning rate, tree size, blend |
| C | Anchors as a set, compound embeddings and RNA PCs for Dual | AdamW with Smooth L1, per-drug correlation and ranking terms | Hidden width, attention heads, loss weights |
| D | Out-of-fold empirical Bayes scores with B-type features and RNA PCs for Dual | LambdaRank adjusts the top $M$ candidates from the first stage | $M$, blend, first-stage prior |

Across the four families, the inner selection score was $\mathrm{NDCG@5}+\lambda_{\mathrm{sel}}\rho$. The weight was 0.06 except for the primary LICOB run (0.12). LICOB at 0.06 is reported separately in Supplementary Table S10. The search bounds below refer to the original benchmark.

Any hyperparameter winning at an initial grid edge underwent up to three rounds of iterative $2\times$ expansion within predefined admissible parameter ranges (`nextgen_h1_v2/search.py`), followed by a single refinement guided by the training-versus-validation gap and up to three boundary checks for unevaluated parameter settings at the expanded search boundary. Complete candidate grids and admissible expansion ranges for Families A–D are summarized below.

* **Family A (Empirical Bayes and Separable Kernel Ridge):** Evaluates three kernel estimators:
  1. *Empirical Bayes shrinkage covariance (`eb`):* Updates anchor-free base predictions $b_i \in \mathbb{R}^Q$ using learned residual covariances across the fixed panel (a warm-start additive update from $b_i$ rather than an optimization initializer), equivalently corresponding to a regularized Gaussian linear matrix-completion estimator. Observed training residual covariance $\Sigma_{\text{local}}$ (projected onto the positive-semidefinite cone) is blended with a pan-cancer empirical correlation prior or $K_{\text{chem}}$ via $\Sigma_\alpha = (1 - \alpha)\Sigma_{\text{local}} + \alpha \Sigma_{\text{prior}}$, giving $\hat{y}_i = b_i + (r_{iA} M^{-1}\Sigma_{\alpha, A\cdot}) \odot \sigma$ with $M = \Sigma_{\alpha, AA} + \lambda I_K$, where $r_{iA} \in \mathbb{R}^K$ denotes the standardized anchor residual vector, $\sigma \in \mathbb{R}^Q$ denotes training drug SDs, and $\odot$ denotes the element-wise product.
  2. *Masked Gaussian RBF kernel ridge (`rbf`):* Uses anchor-space kernel $K_C(z_i, z_j) = \exp(-\|z_i - z_j\|_2^2 / (w \cdot \max(1, K)))$ (where $z_i, z_j \in \mathbb{R}^K$ denote standardized anchor vectors, kept distinct from RNA expression vectors $x_i$) blended linearly with the RNA kernel $K_{\text{mix}} = (1 - w_{\text{RNA}})K_C + w_{\text{RNA}} K_{\text{RNA}}$ ($w_{\text{RNA}} = 0$ for Anchor-only), solved per distinct observed drug mask.
  3. *Separable Nyström product ridge (`product`):* Forms rank-16 eigendecompositions of $K_{\text{mix}}$ and $K_{\text{chem}}$ and solves joint Kronecker ridge regression across observed sample and drug pairs.

  *Pan-cancer prior.* Within each reference screen, eligible drugs ($\ge5$ finite responses) were standardized with the training mean and scale. For drugs $d,e$ and paired observed rows $I_{de}$ with size $n_{de}>1$, the covariance is
  $$C_{de}=\frac{\sum_{i\in I_{de}}z_{id}z_{ie}-(\sum_{i\in I_{de}}z_{id})(\sum_{i\in I_{de}}z_{ie})/n_{de}}{n_{de}-1}.$$
  Entries with $n_{de}\le1$ are set to zero before projecting onto the positive semidefinite cone by setting negative eigenvalues to zero. Each screen must have at least five filtered rows, the same panel axis, and at least two eligible drugs. The eligible block is inserted into an identity matrix and diagonal-normalized by $D^{-1/2} C D^{-1/2}$, with diagonal entries floored at $10^{-8}$. The prior is the equal-weight mean across eligible screens. When none is eligible the implementation uses the identity matrix. In pan-cancer fits the filter keeps training identities from each other screen. In HCC it excludes the evaluation IDs. Among the 12 primary HCC modality fits, the selected positive pan-cancer prior was used in four, and the fixed Family B/D feature supplied a pan-cancer prior in two additional fits. The transfer fit used the selected and fixed pathways. Supplementary Table S10 distinguishes both pathways, and the prior pathway and split audit TSVs give actual support and alias resolution.

* **Family B (LightGBM Regression, LambdaRank, and Regression–Ranking Blends):**
  * *Input features:* Constructs sample–drug vectors concatenating anchor observations (standardized levels and residuals zero-padded to 12 fixed input slots to accommodate budgets up to the exploratory *K* = 12 run, binary observation masks, plus sample mean, SD, min, max, and *K*), the RNA profile (training-fit RNA PCA with retained rank $r = \min(16, n_{\text{train}}-1)$, zero-padded to 16 dimensions when $r < 16$ and zeroed for Anchor-only), query-drug descriptors (compound embeddings plus anchor-weighted Tanimoto, target, correlation, and covariance aggregates), and baseline estimates (base prior $b_{id}$, drug mean and SD, and a baseline EB anchor score with ridge penalty $\lambda = 0.3$ and $\alpha = 0.25$).
  * *Training objective:* Trains LightGBM regression (`l2` or `huber`), LambdaRank (`rank`; truncation level 5, ordinal 0–30 linear relevance gains), or a regression–ranking blend (`dual`) combining regression with per-sample scale-matched LambdaRank scores (`blend` $\in \{0.15, 0.35, 0.65\}$).
* **Family C (Set-Attention and FiLM Neural Process):**
  * *Anchor encoder:* Projects compound embeddings to width *H* (`hidden`), adds a two-layer GELU MLP over standardized anchor levels and residuals (`2 -> H -> H`), prepends a learnable null token, applies masked multi-head self-attention (`nn.MultiheadAttention(H, heads)`) with residual LayerNorm (requiring *H* divisible by `heads` with $1 \le \text{heads} \le H$, enforced in `nextgen_h1_v2/search.py`), and mean-pools observed tokens into functional state $h_{\text{func}}$.
  * *RNA fusion and decoder:* For Dual models, a two-layer GELU MLP maps 16-dimensional training-fit RNA PCA to $h_{\text{expr}}$, fused via logistic sigmoid gating $h_{\text{fused}} = h_{\text{func}} + \sigma(W_g[h_{\text{func}}, h_{\text{expr}}]) \odot h_{\text{expr}}$, where $\sigma(\cdot)$ denotes the element-wise sigmoid gate. Query drug embeddings attend over anchor tokens via multi-head cross-attention, undergo feature-wise linear modulation (FiLM) $(q + q_{\text{cross}}) \odot (1 + \tanh(\gamma_{\text{FiLM}})) + \beta_{\text{FiLM}}$, and pass to a three-layer GELU decoder plus a scaled bilinear skip connection from $h_{\text{fused}}$.
  * *Loss and optimization:* Trained with AdamW, cosine annealing (`eta_min = 0.05 lr`), gradient norm clipping at 5.0, batch size 64, and joint loss $\mathcal{L}_{\text{SmoothL1}}(\beta_{\text{L1}} = 0.5) - w_\rho \overline{\rho}_{\text{per-drug}} + w_{\text{rank}}\mathcal{L}_{\text{rank}}$ (`rank_objective` $\in \{\text{listnet}, \text{pairwise}\}$, ListNet softmax at temperature 6 or pairwise top-five softplus), where $\beta_{\text{L1}} = 0.5$ is the SmoothL1 transition threshold (distinct from the FiLM shift $\beta_{\text{FiLM}}$).
* **Family D (Out-of-Fold Kernel + LambdaRank Shortlist Reranker):**
  * *Family D stage 1 (base predictor):* Generates out-of-fold Family A EB predictions $\hat{y}^{(1)}$ (`ridge` $\in \{0.03, 0.3, 3.0\}$, `alpha` $\in \{0.25, 0.65\}$, `prior` $\in \{\text{pan}, \text{chem}\}$, `clip = 3.0`), keeping pipeline Stage 1 (anchor policy selection) and Stage 2 (model family tuning) distinct from Family D's internal two stages.
  * *Family D stage 2 (reranker):* Appends $\hat{y}^{(1)}_{id}$ and its normalized per-sample rank to the Family B feature vector and fits a LightGBM LambdaRank reranker. At inference, standardized reranker adjustments $z_{id}$ are gated strictly to the top-*M* base-predictor candidates per sample (`top` $M \in \{6, 12, 20\}$):
    $$\hat{y}_{id} = \hat{y}^{(1)}_{id} + \Delta_{id}^{\text{rerank}},$$
    $$\Delta_{id}^{\text{rerank}} = \mathbb{I}[\operatorname{rank}(\hat{y}^{(1)}_{id}) \ge Q - M + 1]\cdot z_{id} \cdot \text{blend} \cdot \max(0.05, \text{SD}(\hat{y}^{(1)}_i)),$$
    where $\mathbb{I}[\cdot]$ is the indicator function and $\operatorname{rank}(\hat{y}^{(1)}_{id}) \in \{1, \dots, Q\}$ orders predicted sensitivity ascending from lowest to highest across the $Q$ query drugs. The reranker adjusts the top $M$ drugs. The remaining drugs retain their first-stage scores.

| Family | Parameter (Code Key) | Initial Candidates | Admissible Expansion Range | Role / Constraint |
| :------- | :------------------- | :----------------- | :------------------------- | :-------------------------------- |
| Family A | `ridge` ($\lambda$) | $\{0.003, 0.03, 0.3, 3.0, 100.0\}$ | $[3\times 10^{-5}, 1000]$ | Kernel / EB ridge penalty (distinct from $\lambda_{\text{sel}}$) |
| Family A | `alpha` ($\alpha$) | $\{0, 0.25, 0.5, 0.75, 0.95\}$ | $[0, 1]$ | Prior covariance shrinkage weight |
| Family A | `width` ($w$) | $\{0.05, 0.25, 1.0, 4.0, 16.0\}$ | $[0.003, 256]$ | Masked Gaussian RBF / product anchor bandwidth |
| Family A | `rna_weight` ($w_{\text{RNA}}$) | $\{0, 0.25, 0.5, 0.75, 0.95\}$ | $[0, 1]$ | RNA kernel mixing weight (0 in Anchor-only) |
| Family A | `prior` | $\{\text{pan}, \text{chem}\}$ | Fixed categorical | Prior covariance source (pan-cancer or $K_{\text{chem}}$) |
| Family B | `lr` | $\{0.02, 0.05, 0.12\}$ | $[4\times 10^{-5}, 0.5]$ | Boosting learning rate |
| Family B | `leaves` (`num_leaves`) / `depth` (`max_depth`) | $\{7, 15, 31\}$ / $\{3, 5, 8\}$ | $[2, 127]$ / $[1, 32]$ | Tree leaf count and depth limits |
| Family B | `children` (`min_data_in_leaf`) | $\{5, 12, 25\}$ | $[2, 128]$ | Minimum samples per tree leaf |
| Family B | `subsample` / `cols` (`feature_fraction`) | $\{0.55, 0.8, 1.0\}$ | $[0.12, 1.0]$ | Row and feature subsampling fractions |
| Family B | `l2` (`lambda_l2`) / `rounds` | $\{0.05, 1.0, 8.0\}$ / $\{35, 80, 150\}$ | $[10^{-4}, 100]$ / $[12, 360]$ | L2 leaf penalty / boosting iterations (patience 12) |
| Family B | `objective` / `blend` | `l2`, `huber`, `rank`, `dual` (`blend` $\in \{0.15, 0.35, 0.65\}$) | Fixed / $[0, 1]$ | Loss type (`rank` = LambdaRank; `dual` = regression–ranking blend) |
| Family C | `hidden` ($H$) / `heads` | $\{24, 48, 96\}$ / $\{2, 4, 8\}$ | $[1, 2048]$ / $[1, 64]$ | Model width and heads ($H \bmod \text{heads} = 0$, $1 \le \text{heads} \le H$) |
| Family C | `dropout` / `decay` (`weight_decay`) | $\{0.1, 0.25, 0.4\}$ / $\{10^{-5}, 10^{-3}, 10^{-2}\}$ | $[0, 1]$ / $[0, 16]$ | Regularization in attention and MLPs |
| Family C | `lr` / `epochs` | $\{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\}$ / $\{50, 100, 150\}$ | $[10^{-7}, 2]$ / $[1, 1600]$ | AdamW peak rate (cosine min $0.05\,\text{lr}$) / max epochs |
| Family C | `rank_weight` ($w_{\text{rank}}$) / `rho_weight` ($w_\rho$) | $\{0, 0.35, 0.9\}$ / $\{0, 0.2, 0.5\}$ | $[0, 32]$ / $[0, 16]$ | Ranking loss and per-drug $\rho$ loss weights |
| Family C | `rank_objective` | $\{\text{listnet}, \text{pairwise}\}$ | Fixed categorical | Top-five listwise or pairwise ranking loss |
| Family D | `top` ($M$) / `blend` | $\{6, 12, 20\}$ / $\{0.10, 0.30, 0.55\}$ | $[5, 60]$ / $[0, 1]$ | Top-*M* reranked shortlist size and score blend |
| Family D | `stage` (Stage 1 EB) + shared tree grid | `ridge` $\in \{0.03, 0.3, 3.0\}$, `alpha` $\in \{0.25, 0.65\}$, `prior` $\in \{\text{pan}, \text{chem}\}$, `clip = 3.0` | Fixed candidates + Family B ranges | Base predictor in Stage 1; LambdaRank tree parameters match Family B |

### S3. Supplementary Sensitivity Analyses, Provenance, and Replay Implementation Details

* **Outer candidate pools and complementary query panel definition ($Q8$):** Outer splits, fold-specific eight-compound candidate anchor pools ($A8$), and complementary query panels ($Q8$, denoting all remaining query library drugs complementary to each fold's 8-drug anchor pool rather than an 8-drug query set; size 45–68 before per-sample eligibility masking) were reused from the preceding exploratory anchor benchmark (`nextgen_h1_anchor`, commit `6f6d843`). Across all 16 H1-v2 outer tasks, those training-only $A8$ pools were selected by `chemistry` in 9/16 folds (GDSC2-1/2, CTRPv2-0/1, PRISM20Q2-2, LIMORE-1/2, LICOB-2, LIMORE → LICOB-0), `logdet` in 5/16 folds (GDSC2-0, PRISM20Q2-1, LIMORE-0, LICOB-0/1), and `leverage` in 2/16 folds (CTRPv2-2, PRISM20Q2-0).
* **Inner-split pool isolation:** Inside each H1-v2 inner training split, a new eight-compound reserve was constructed exclusively from that inner split via `chemistry` ($\ge 80\%$ inner-training coverage, nonzero variance, coverage within two percentage points of the eighth highest) prior to Stage 1 policy evaluation so no outer-fold pool entered inner fitting; the winning nonrandom policy was then applied within the fixed outer $A8$ pool.
* **LIMORE 50-cell-line cohort provenance:** Although the original LIMORE publication reported 81 cell models (50 newly established lines from 49 donors, with CLC19 and CLC20 from the same tumor), the *n* = 50 cohort analyzed here is not that newly established subset. Instead, filtering the registered LIMORE resource yielded 77 adult-HCC models across 74 lineage families; excluding lineages overlapping the registered GDSC1/2, CTRPv2, and PRISM20Q2 rosters left 55 models across 54 families; retaining one model per family and taking the first 50 eligible families in lexical ID order produced the 50-line holdout cohort (49 CLC lines excluding CLC20 plus MHCC97H; module paths in the Reproducibility Index below).
* **Matched *K* = 5 versus *K* = 0 contrasts:** From the pan-cancer three-screen macro evaluation (**Main Table 1** and **Supplementary Table S2**), supplying five anchor responses to the same fitted Dual model improved per-drug $\rho$ by +0.1638 [+0.1478, +0.1798] (versus +0.1687 [+0.1516, +0.1857] over B1) and interaction $\rho$ by +0.0757 [+0.0677, +0.0834] (versus +0.0773 [+0.0687, +0.0859]). On within-sample ranking, the same matched contrast improved Precision@5 by +0.0128 [+0.0083, +0.0173] (versus +0.0135 [+0.0084, +0.0183]) and NDCG@5 by +0.0032 [+0.0021, +0.0044] (versus +0.0052 [+0.0039, +0.0066]), with 95% CIs above zero across all four metrics in every individual pan-cancer screen. The matched comparison measures the change obtained by supplying anchor responses to the same fitted predictor. B2 and B3 separately assess the gains achievable through sample-wide sensitivity adjustments.
* **Exploratory *K* = 12 anchor budget (*Q* = 56 query panel):** Evaluated on a separate 56-drug query panel (*n* = 917 distinct pan-cancer lines) and excluded from the primary *K* = 0–8 curve (*Q* = 60 fixed). Dual (*K* = 12) achieved per-drug $\rho = 0.5565$, NDCG@5 = 0.9561, and Precision@5 = 0.6761 versus B1 $\rho = 0.3534$, NDCG@5 = 0.9492, and Precision@5 = 0.6529.
* **LICOB nested selection versus fixed-family evaluation:** For LICOB Anchor-only, nested selection chose Family D in folds 0–1 and Family A in fold 2 (overall NDCG@5 = 0.8771, per-drug $\rho = 0.3938$). Under fixed-family evaluation across all three folds (**Supplementary Fig. S2**), Family D achieved NDCG@5 = 0.8784 and $\rho = 0.3966$.
* **Varying inner-fold donor sample sizes inside LICOB:** As an exploratory sensitivity analysis (**Supplementary Fig. S4**), training donor subsampling inside inner cross-validation (50%, 75%, and 100%; mean 8.8 → 12.9 → 16.9 inner-loop fitting donors across 18 dependent evaluations per fraction: 3 outer folds × 3 inner folds × 2 finalist families) was evaluated without changing outer test folds; mean inner-validation NDCG@5 rose from 0.8432 to 0.8710 (+0.0278) for Anchor-only and from 0.8178 to 0.8667 (+0.0489) for Dual, while mean inner-validation per-drug $\rho$ rose from 0.3153 to 0.3720 (+0.0567) for Anchor-only and from 0.3009 to 0.3612 (+0.0602) for Dual (`H1V2_LICOB_SAMPLE_SIZE.tsv`). These internal comparisons do not establish how performance would change in independent larger cohorts.
* **Sample-count weighting sensitivity:** Under equal-fold weighting in the raw-curve module (`followup_h1_e2/score.py`), CTRPv2 Dual Full-curve fold NDCG@5 values (0.9474, 0.9544, 0.9619) averaged to 0.9546 versus 0.9536 under sample-count weighting; recomputing all CTRPv2 and GDSC2 contrasts under sample-count weighting shifted deltas by $\le 0.0017$ without changing any schedule design-criteria or $\Delta\rho$ CI classification.
* **Reproducibility audit, replicate precision, and LICOB boundary checks:** Across CTRPv2 raw well-level records, duplicate replicate curve fits agreed with replicate AUC MAE = 0.0191 across 2,527 paired replicate curves. Deterministic replay matched stored held-out predictions within $1.96 \times 10^{-13}$ (main CLI), $4.88 \times 10^{-12}$ (raw-curve post-hoc audit), and $5.00 \times 10^{-10}$ (individual-drug HCC TKI replay and primary LICOB `score-a` replay). In the post-hoc LICOB sensitivity run ($\lambda_{\text{sel}} = 0.06$, initialized from the archived Stage 1 states; **Supplementary Table S10**), all 12 expanded hyperparameter boundaries passed verification with zero unevaluated boundary settings.
* **Direct prior-method comparison feasibility and scope (post-hoc roadmap):** This study focuses on quantifying the incremental predictive information of *K* = 5 measured anchor responses and 2D assay-design trade-offs under fixed splits, query panels, and controls rather than claiming empirical superiority over untested external sparse-panel predictors. Any future head-to-head comparison requires fixing identical outer lineage/donor splits, fixed query-drug masks excluding anchors, matched *K* = 5 incremental drug budgets, explicit separation of fixed-anchor versus native panel-selection variants, and separation of response-only methods (compared first with Anchor-only) from RNA-plus-response methods (compared with Dual). Candidate feasibility under the archived inputs is: (i) **MinDrug** (`Main_MinDrug`, response-only [15]): feasible as a matched-budget adaptation (distinguishing native subset selection from fixed-anchor evaluation, and noting that original anchor-exclusion conventions across metrics must be aligned to the fixed query mask); (ii) **Abdel-Rehim et al. (2025/2026)** [16,17]: feasible as matched-budget adaptations, keeping the two methods distinct and preserving the 2025 per-sample random-forest orientation (anchor drugs as training rows, reference cell-line responses as features, target anchor responses as outcome) rather than substituting a generic feature-RF baseline; (iii) **ScreenDL/ScreenAhead** (RNA + responses [18]): conditionally feasible pending compatibility of architecture/weights, gene axis, and drug overlap on the current splits; and (iv) **PPC** [19] and **ScreenShot** [20]: currently deferred for head-to-head execution because both operate on sparse drug–dose viability observations (rather than whole-drug summary panels) and require pretrained-weight provenance and pretraining-cohort overlap audits against CTRPv2, GDSC2, and PRISM20Q2. None of these external methods were executed in this revision, and no empirical superiority over them is claimed.
* **Shortlist tie-breaking and descriptive case selection:** Descriptive shortlist hit counts (**Supplementary Table S3**) used stable descending sorting (`mergesort`) per observed sample mask; illustrative CTRPv2 cases were chosen descriptively where $|\Delta\text{hits}(\text{Dual } K=5 - K=0)| = 2$ and $|\Delta\text{hits}(\text{Dual } K=5 - \text{B1})| = 2$.

| Manuscript Item | Primary Code / Pin | Generated Data / Archive Artifact (SHA-256 in `PAPER_A_V28_ARTIFACT_PROVENANCE.tsv`) |
| :------------------------ | :--------------------------- | :------------------------------------------------------------------------- |
| Outer splits, $A8/Q8$ pools, B0–B4 | `nextgen_h1_anchor` (`PLAN_LOCK.md`, commit `6f6d843`) | `H1_ANCHOR_POLICIES.tsv` |
| RNA gene axes (17,871 & 14,421 genes) | `vc_build/cross_source_data.py`, `function_data.py`, `licob_full_axis.py`, `build_v20_source_data.py` | `tables/source_data/RNA_Gene_Axis_17871_PanCancer_LIMORE.tsv`, `RNA_Gene_Axis_14421_LICOB.tsv`, `v20_licob_expression_source_receipt.json` |
| LIMORE *n* = 50 holdout roster | `src/vc_build/cross_source_data.py` (commit `fa64b59`) | `data_manifests/vc_build_v1/function/cross_holdout_roster.tsv`; `reports/vc_build_v1/data_function/cross_receipt.json` |
| Main benchmark & Table 1, S2, S8 | `src/nextgen_h1_v2/score.py` (`fa64b59`, also `37d4f29`; G1 `code-31a23ce`), `scripts/run_h1v2_posthoc_tables.py` | `tables/H1V2_PANCANCER_TABLE_S2_PAIRED.tsv`, `tables/source_data/Table_1_*.tsv`, `Table_S8_*.tsv` |
| Raw-curve subsampling & Table 2, S6, S7, Fig. S3 | `src/followup_h1_e2/score.py` (`37d4f29`; G1 `code-10e5824`, identical to `code-286fd79`), `scripts/run_e2_posthoc_audit.py` | `tables/E2_POSTHOC_PAIRED_CONTRASTS.tsv`, `E2_CTRPV2_INCLUDED_VS_EXCLUDED_*.tsv`, `E2_RAW_VS_K0_PAIRED_95CI.tsv` |
| Shortlist hit counts & TKI contrasts (Table S3, S9) | `scripts/run_h1v2_posthoc_tables.py` | `tables/H1V2_A1_PRACTICAL_TOP5.tsv`, `H1V2_A1_CASE_EXAMPLES.tsv`, `H1V2_HCC_TKI_PAIRED_95CI.tsv` |
| Stage 1 inner diagnostics & anchors (Table S4, S5) | `src/nextgen_h1_v2/freeze.py`, `scripts/run_h1v2_posthoc_tables.py` | `tables/H1V2_INNER_ANCHORS.tsv`, `H1V2_STAGE1_INNER_DIAGNOSTICS_COHORT.tsv`, `H1V2_SELECTED_ANCHORS_MOA.tsv` |
| LICOB $\lambda_{\text{sel}} = 0.06$ & Fig. S4 scaling | `scripts/run_exact_r1a_pipeline.py`, `scripts/score_fast.py` | `tables/H1V2_LICOB_RHO006_*.tsv` (`licob_rho006_exact_r1a/`), `H1V2_LICOB_SAMPLE_SIZE.tsv` |
| Fixed-prediction, prior, matched B2/B3 & LIMORE nested–fixed audits (S6, S8, S10, S14) | `scripts/run_v20_priority1_audits.py`, `scripts/v20_prior_aliases.py` | `v20_priority1_receipt.json`, `H1V2_LICOB_DUAL_COMPLETE_S8.tsv`, `H1V2_B2_MATCHED_ORDER_AUDIT.tsv`, `H1V2_LIMORE_NESTED_VS_FIXED_PAIRED.tsv`, `H1V2_HCC_PRIOR_PATHWAY_AUDIT.tsv`, `H1V2_PRIOR_OVERLAP_AUDIT.tsv`, `tables/source_data/Supplementary_Table_S14_part1.tsv`, `Supplementary_Table_S14_part2.tsv` |
| Same-pool Random-5 & tuned B1 (S11, S12) | `scripts/run_v20_priority2_outer_random5.py`, `scripts/run_v20_priority3_tuned_b1.py` | `v20_priority2_receipt.json`, `v20_priority3_receipt.json`, `H1V2_OUTER_RANDOM5_*.tsv`, `H1V2_TUNED_B1_*.tsv` |
| Selective ranking, targets, & covariates (S13) | `scripts/run_v20_priority45_selective_moa.py` | `v20_priority45_receipt.json`, `H1V2_POSTHOC_*.tsv`, `H1V2_DOUBLING_TIME_AVAILABILITY.tsv`, `H1V2_LIMORE_DOUBLING_TIME_SUPPORT.tsv` |
| Figs. 1–4, Figs. S5–S6, & package verification | `scripts/make_paper_a_v25_figures.py`, `scripts/make_paper_a_v27_figures.py`, `scripts/build_v20_source_data.py`, `scripts/verify_paper_a_v20.py`, `scripts/sync_paper_a_v20_typeset.py` | `figures/fig1_study_design.{pdf,svg,png}`, `figures/fig3_e2_well_budget_compression.{pdf,png}`, `figures/figS6_per_drug_b1_vs_dual.{pdf,png}`, `Figure_4_Source_Data.tsv`, `Figure_S5_Source_Data.tsv`, `Figure_S6_Per_Drug_B1_vs_Dual.tsv`, `tables/source_data/*`, `PAPER_A_V26_NUMERIC_VERIFICATION_AUDIT.tsv`, `v28_format_verification.json` |

---

Execution identifiers include `core_drugs` for the initial compound registry, `fold_order` for the lineage hash ordering, `bsub_value_log2` for the CTRPv2 log ratio, and `DURATION=4` for the retained GDSC2 archive metadata field. H1-v2 used the original eight-drug candidate packets held in `study-v1`. The frozen model and forecast manifests precede label opening.

The execution copies of the H1-v2 (`fa64b59`) and E2 (`37d4f29`) scorers have SHA-256 `7bab5b619eaee89a6d8fa870d0e1d5975d7912d2b277b8165431dc5c80c8252b` and `f1fa54057f3aeb031d4a4af7674302de48d276e35b59d9087bf5f0a2d0713934`, respectively; H1-v1 input/model code is pinned at `6f6d843`, and the separate historical HCC efficacy replay is pinned at `1912b5d` (all branches in [honbul/vcell_liver](https://github.com/honbul/vcell_liver)). The reproducibility package (`PaperA_v28_Reproducibility_Package.zip`, mirrored under `paper_a_h1_anchor/` on `main`) records inputs, scripts (`run_v20_priority*.py`, `v20_common.py`, `v20_prior_aliases.py`, `make_paper_a_v25_figures.py`, `make_paper_a_v27_figures.py`, `build_v20_source_data.py`, `verify_paper_a_v20.py`, `sync_paper_a_v20_typeset.py`), and output hashes in the four priority receipts (`v20_priority{1,2,3,45}_receipt.json`) and `tables/PAPER_A_V28_ARTIFACT_PROVENANCE.tsv`. In the tuned B1 audit (`scripts/run_v20_priority3_tuned_b1.py`), inner cross-validation refitted gene-wise standardization and the RNA kernel strictly inside each inner-training subset; only the final outer fits reused the signed outer-fold serialized kernel matrices from the preceding anchor benchmark (`nextgen_h1_anchor`, matching archived $\lambda = 4.0$ within $1.41 \times 10^{-7}$). The exact retained query counts before applying observation masks are 45 in transfer, 60 in pan-cancer and LIMORE, and 68 in LICOB.

The prior audit covered 16 outer tasks and 48 three-fold inner validation splits, with 156 peer-screen records. We checked contributing IDs after the actual filter and resolved relationships using DepMap model, patient and RRID fields, the cross-holdout and LIMORE registries, and Cellosaurus 57.0 accessions, unambiguous names and same-origin records. Single-parent derivations were included, and multi-parent hybrid relationships did not establish donor identity. There were zero exact or verified biological overlaps. LICOB donor IDs (38 distinct, also used in transfer) lack cross-database identifiers, so exact-ID checking was possible and biological alias resolution was unavailable for these donors. Prior eligibility counts and minimum paired observations are tabulated per peer in the split audit. No prior refit was triggered.

## Supplementary Figures

![](../figures/figS1_plate_and_dose_schematic.png)

**Supplementary Fig. S1 | Hypothetical 2D 96-well plate layouts per screen and schematic 2D dose-grid subsampling.** **a**, Hypothetical 2D 96-well plate occupancy assuming *K* = 5 anchor drugs plus 12 unshared control wells per sample (8 vehicle control and 4 blank or positive killing controls), shown separately against each screen's full-curve baseline. CTRPv2 compresses from a 172-well two-plate 16 × 2 baseline to single-plate 92-well (8 × 2 or 16 × 1, −46.5%) and 72-well (6 × 2, −58.1%) candidate designs. GDSC2 compresses from a 47-well single-plate 7 × 1 baseline to 27 wells (3 × 1, −42.6%, 28% of one plate). **b**, Schematic 2D dose-grid subsampling overlaid on an illustrative four-parameter logistic (4PL) curve showing full 16-point, 8-point, 3-point, and single-dose (two-thirds log interval) positions. Actual raw-curve summarization across multi-dose schedules used normalized trapezoidal $-\text{AUC}$ over log concentration to keep endpoint construction consistent across full and sparse grids and avoid nonlinear 4PL convergence failures (Methods). These are retrospective candidate layouts; they have not been prospectively validated, and reduced-well designs for 3D organoids were not evaluated.

![](../figures/figS2_model_families_benchmark.png)

**Supplementary Fig. S2 | Fixed model-family benchmark across Families A–D at *K* = 5.** Each facet holds the candidate model family fixed across outer folds (with hyperparameters tuned within inner cross-validation) to compare Kernel / Empirical Bayes, LightGBM, Set-Attention / FiLM neural process, and two-stage kernel + LambdaRank reranker on **a**, NDCG@5 and **b**, per-drug Spearman $\rho$ (marginal 95% CIs from 2,000 cluster bootstraps; overlapping marginal CIs do not test pairwise significance). Axis scales differ by cohort because sample sizes, query panels, and input modalities vary across Pan-cancer 2D Dual (*n* = 938, *Q* = 60), LIMORE 2D HCC Dual (*n* = 50, *Q* = 60), and LICOB 3D HCC Anchor-only (*n* = 38, *Q* = 68). In Pan-cancer 2D Dual, Family A ranked first on both metrics (NDCG@5 = 0.9570; per-drug $\rho = 0.5219$), with Family B second on per-drug $\rho$ (0.5161 vs. Family D 0.5148) and Family D second on NDCG@5 (0.9563 vs. Family B 0.9560); Family D ranked first in LICOB (0.8784; $\rho = 0.3966$), and Family C ranked lowest across cohorts (pan-cancer 0.9551; $\rho = 0.4987$). Within each panel and outer fold, all four model families used the same five anchor drugs and were evaluated on the same observed query responses. Pan-cancer and LIMORE panels use Dual. The LICOB panel uses Anchor-only.

![](../figures/figS3_ctrpv2_eligibility_audit.png)

**Supplementary Fig. S3 | CTRPv2 raw-curve eligibility and measured cohort composition (*n* = 271 included vs. *n* = 351 excluded).** **a**, Mutually exclusive eligibility breakdown across all 622 held-out CTRPv2 cell lines. **b**, Measured distributions of the ten most represented tissues alongside baseline gene-expression PC1–PC5 and stored response means. Tissue composition showed no statistically significant difference between included and excluded lines ($\chi^2 = 13.35$, d.f. = 16, *p* = 0.647; tissues with fewer than 10 lines were grouped into a single category). Comparisons of baseline PC1–PC5 (|SMD| ≤ 0.164, all *p* ≥ 0.076) and stored response mean (*p* = 0.782) also found no clear measured imbalance. These comparisons address measured characteristics; selection bias from unmeasured differences remains possible. **c**, Archived Dual (*K* = 5) minus B1 $\Delta$NDCG@5 (top) and $\Delta$ per-drug $\rho$ (bottom) across All (622), Included (271), and Excluded (351) subsets (All is the union of Included and Excluded rather than an independent third group); reduced-well performance was not evaluated in excluded lines.

![](../figures/figS4_licob_inner_fit_scaling.png)

**Supplementary Fig. S4 | Exploratory LICOB inner-validation performance across training-set sizes.** **a, b**, Inner-validation NDCG@5 (**a**) and per-drug Spearman $\rho$ (**b**) under Dual (*K* = 5, navy) and Anchor-only (*K* = 5, coral) for nested 50%, 75%, and 100% donor subsampling within inner cross-validation. These fractions corresponded to mean fitting-set sizes of 8.8, 12.9, and 16.9 donors, respectively; outer test folds remained unchanged. Points and error bars show mean ± SD across 18 dependent inner-fit evaluations per fraction (3 outer folds × 3 inner folds × 2 finalist families; `H1V2_LICOB_SAMPLE_SIZE.tsv`), with labels reporting net mean shifts from 50% to 100%. These internal comparisons do not establish how performance would change in a larger independent cohort or whether Dual would gain an advantage over Anchor-only.

---

![](../figures/figS5_hcc_tki_exploratory.png)

**Supplementary Fig. S5 | Exploratory in vitro TKI sensitivity contrasts, unadjusted for multiple testing.** Paired 95% CIs compare Dual ($K=5$) with RNA-only B1 and Anchor-only ($K=5$) for three drugs in each HCC cohort. LIMORE used 33 lines for lenvatinib, 50 for sorafenib and 33 for regorafenib, and LICOB used 38 donors for each drug. Filled markers indicate intervals excluding zero. The 2,000 bootstrap draws resampled lineages or donors within fold. For LICOB lenvatinib the paired differences were +0.348 [+0.035, +0.657] versus B1 and −0.002 [−0.252, +0.215] versus Anchor-only. Clinical outcomes were outside the evaluation (Supplementary Table S9).

---

![](../figures/figS6_per_drug_b1_vs_dual.png)

**Supplementary Fig. S6 | Per-drug held-out Spearman $\rho$ comparison between RNA-only B1 and Dual (*K* = 5) across pan-cancer 2D screens.** **a–c**, Each point represents one eligible query compound in CTRPv2 (**a**, 66 evaluated query drugs of 68 panel compounds), GDSC2 (**b**, 67 of 68), and PRISM20Q2 (**c**, 67 of 68), computed from the archived held-out query predictions shared by B1 and Dual (*K* = 5) using the primary scoring rules (`nextgen_h1_v2/score.py`; exact fold-mean match within $10^{-9}$ of `H1V2_METRICS.tsv`). Within each outer fold, the eight candidate anchor compounds are excluded from the 60-drug query panel; each drug's value averages its Spearman $\rho$ across only the outer folds in which it was evaluated as a query drug (filled navy circles: all 3 outer folds; open blue circles: 1–2 outer folds; compounds assigned to the anchor pool in all 3 folds are omitted). Dashed diagonal: $y = x$. Dual exceeded B1 for 66/66 CTRPv2, 66/67 GDSC2 (only YM155 fell below $y = x$, $\Delta = -0.049$), and 67/67 PRISM20Q2 query drugs (199/200 overall). These panels display descriptive per-drug heterogeneity without treating drugs as independent samples; paired 95% lineage-cluster bootstrap CIs are reported in **Main Table 1** and **Supplementary Table S2**, and complete per-drug values, observation counts, and contributing folds are archived in `Figure_S6_Per_Drug_B1_vs_Dual.tsv`.

## Supplementary Tables

**Supplementary Table S1 | Summary of task definitions, inputs, measurement budget units, and adaptation procedures across direct response-panel precursors, adjacent methods, and evaluation frameworks.**

| Study (Status) | Target-Sample Inputs | Measurement Budget & Unit | Prediction Target & Held-Out Unit | Use of Target Measurements | Relationship to Present Evaluation |
| :---------------------- | :------------------------ | :------------------- | :-------------------- | :------------------------ | :---------------------------- |
| **Direct response-panel and few-shot response prediction** | | | | | |
| MinDrug (*Bioinformatics*, 2021; journal) [15] | Measured responses to selected drug subset (Main_MinDrug; Sim_MinDrug estimates anchors from RNA) | Distinct selected drugs (5 in CCLE, 22 in GDSC reported panels) | Unmeasured drug responses across held-out cell lines | Subset-selected predictor conditioned on target responses | Direct response-only panel precursor; metric-level anchor-exclusion details were not assumed identical without code alignment |
| Abdel-Rehim et al. (*npj Precis. Oncol.*, 2025; journal) [16] | Probing drug-panel responses in target culture or cell line | Distinct probing drugs (e.g., 30-drug main panel; separate from top-5 output lists) | Unmeasured library responses in held-out patient-derived or cell-line samples | Per-sample random forest fit (probing drugs as rows, reference lines as features) | Direct response-panel precursor; top-5 output recommendations differ from *K* = 5 input anchors, and full panel-size sweeps were not re-evaluated |
| Abdel-Rehim et al. (*Bioinformatics*, 2026; journal) [17] | Measured drug-response profiles (compared against baseline mRNA) | Drug-response profile sets across reference/query panels | Unmeasured drug responses; distinguishes pooled/global vs. per-drug evaluation | Response-profile descriptors within predictive ML models | Follow-up study explicitly comparing response-profile vs. mRNA predictors and separating pooled from per-drug correlation |
| ScreenDL/ScreenAhead (*bioRxiv*, 2024; preprint) [18] | Baseline RNA plus measured drug responses from target sample | Distinct drugs (includes a 5-drug condition among evaluated budgets) | Unmeasured drug responses across cell lines and patient-derived models (includes per-drug and sensitivity-control checks) | Deep-learning adaptation using target RNA and measured responses | Closest RNA-plus-response precursor; shares 5-drug and sensitivity-control questions while differing in architecture, adaptation procedure, and splits |
| PPC (*bioRxiv*, 2026; preprint) [19] | Multi-study ex vivo dose–response data; Fig. 6 uses sparse drug–dose–viability observations from a new sample | Sparse drug–dose viability observations (distinct from distinct-drug count) | Cross-study harmonized viability and few-shot unmeasured drug–dose responses (includes study-held-out evaluation) | Contrastive Bayesian harmonization plus fixed and adapted foundation-model prediction | Combines multi-study harmonization with few-shot drug–dose prediction; observation-level splits differ from whole-drug query exclusion |
| ScreenShot (*arXiv*, 2026; accepted NeurIPS 2026) [20] | Sparse viability response observations from target screen | Drug–dose or combination response observations | Unmeasured single-agent and combination viability responses; experimental selection | Fixed foundation model conditioned on few-shot response observations | Recent few-shot response foundation model spanning monotherapy and combinations; differs in budget unit and pretraining scope |
| **Present Retrospective Study** | **Baseline bulk RNA + *K* = 5 selected drug responses (Dual) or *K* = 5 responses alone (Anchor-only)** | **5 distinct anchor drugs (27–92 candidate 2D wells incl. 12 controls)** | **Unmeasured fixed-panel query drugs (*Q* = 45–68) in held-out lines or donors; within-sample ranking & per-drug Spearman ρ** | **Fixed training-fold predictors conditioned on target *K* = 5 responses (no target fine-tuning)** | **Quantifies gains over matched *K* = 0 and B2/B3 controls, compares ranking vs. per-drug ρ, evaluates 2D well subsampling, and reports exploratory HCC cohorts** |
| **Adjacent tasks, background methods, and evaluation frameworks** | | | | | |
| MCRR (*Mol. Ther. Nucleic Acids*, 2020; journal) [26] | Known response-matrix entries combined with baseline RNA | Observed sample–drug response entries | Unobserved entries in pharmacogenomic response matrices | Ensemble combining matrix completion and RNA ridge regression | Earlier RNA-plus-response integration; random entry splitting differs from cold-sample evaluation with a fixed *K*-drug panel |
| TCRP (*Nat. Cancer*, 2021; journal) [21] | Baseline omics plus labeled response samples from target tissue | *K* labeled target-tissue samples (multi-sample adaptation) | Drug sensitivity in target-tissue or patient contexts | Meta-learning few-shot adaptation across samples | Adapts using multiple target-tissue samples rather than drug responses measured in a single unseen sample |
| scTherapy (*Nat. Commun.*, 2024; journal) [23] | Single-cell RNA-seq for prediction (ex vivo profiling used for validation) | scRNA-seq profiling (no test-time drug inputs for prediction) | Monotherapy and combination therapy prioritization | Transcriptomic subclone-based scoring | Prioritizes therapies from single-cell transcriptomics without test-time anchor viability inputs |
| AnchorDrug (*SDM*, 2025; proceedings) [22] | Selected anchor-drug perturbation measurements | *K* anchor drugs | Drug-induced transcriptional changes (not cell viability) | Active-learning anchor selection and perturbation prediction | Shares anchor-selection framing for a transcriptional perturbation endpoint rather than viability |
| CellHit (*Nat. Commun.*, 2025 method [24]; *NAR*, 2025 web server [25]) | Baseline transcriptomics aligned to large reference screens | 0 incremental test-time drug wells (profiling & reference costs separate) | Drug sensitivity and clinical translation signatures | Reference-screen alignment and transcriptomic inference | Baseline-RNA-only reference alignment without test-time functional measurements |
| BATCHIE (*Nat. Commun.*, 2025; journal) [43] | Sequential experimental measurements from combination screens | Active-learning batch measurement budget | Multi-drug combination viability landscapes | Bayesian active experimental selection | Addresses sequential experimental design for combination screens rather than fixed single-agent *K* = 5 panels |
| DrEval (*Nat. Commun.*, 2026) [27] & IMPROVE (*Brief. Bioinform.*, 2026) [28] | Standardized multi-omics and benchmark splits | 0 incremental test-time drug wells | Cross-study drug-response benchmarking and baseline rigor | Standardized evaluation protocols | Benchmark methodology motivating lineage-blocked splits, matched controls, and well-tuned baseline comparisons |

*Note: This table summarizes task definitions rather than head-to-head empirical benchmarks; unverified implementation details from external papers are not marked as absent. Four distinctions apply across columns: (1) distinct anchor drugs (K = 5) differ from drug–dose observations when one drug is measured at multiple concentrations or replicates; (2) top-five recommended outputs differ from five-anchor inputs; (3) excluding individual drug–dose observations differs from excluding an entire query drug from input; and (4) within-sample ranking, per-drug Spearman ρ, and pooled/global Pearson or Spearman correlation evaluate distinct prediction tasks. "0 incremental test-time drug wells" refers only to assay-plate drug measurements beyond baseline sample profiling, cell culture, controls, and reference-atlas construction. All well counts in this retrospective study reflect candidate 2D layouts; 3D organoid well compression was not evaluated.*

**Supplementary Table S2 | Pan-cancer 2D held-out evaluation across pre-defined macro controls, paired contrasts, and per-screen results (*n* = 938 distinct cell lines; *Q* = 60 query drugs per screen; 2,000 joint lineage-cluster bootstraps). Upper section reports three-screen macro results across pre-defined controls fixed throughout evaluation and direct paired contrasts against B1, Dual (*K* = 0), B2, B3, Anchor-only, N1-Dual, and N2; lower section reports individual-screen B1, Dual (*K* = 5), and primary paired contrasts. Bold values denote paired 95% CIs excluding zero.**

| Scope & Model Arm / Paired Contrast | NDCG@5 [95% CI] | Per-Drug ρ [95% CI] | Interaction ρ [95% CI] | Precision@5 [95% CI] |
| :------------------------- | :-----------: | :-----------: | :-----------: | :-----------: |
| **Pan-cancer three-screen macro (*n* = 938 distinct cell lines)** | | | | |
| B0 (Drug mean, *K* = 0) | 0.9438 [0.9410, 0.9464] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.6257 [0.6170, 0.6344] |
| B1 (RNA-only kernel, *K* = 0) | 0.9519 [0.9495, 0.9541] | 0.3544 [0.3330, 0.3721] | 0.4033 [0.3882, 0.4170] | 0.6498 [0.6410, 0.6582] |
| Dual (*K* = 0, same fitted model) | 0.9539 [0.9516, 0.9560] | 0.3593 [0.3395, 0.3756] | 0.4049 [0.3906, 0.4181] | 0.6505 [0.6420, 0.6590] |
| B2 (RNA + scalar anchor shift, *K* = 5) | 0.9519 [0.9495, 0.9541] | 0.4729 [0.4546, 0.4854] | 0.4033 [0.3882, 0.4170] | 0.6498 [0.6410, 0.6582] |
| B3 (RNA + shrinkage affine shift, *K* = 5) | 0.9519 [0.9495, 0.9541] | 0.4572 [0.4398, 0.4694] | 0.3940 [0.3787, 0.4072] | 0.6498 [0.6410, 0.6582] |
| Anchor-only (*K* = 5, no RNA) | 0.9517 [0.9493, 0.9539] | 0.4514 [0.4327, 0.4647] | 0.3480 [0.3339, 0.3607] | 0.6327 [0.6242, 0.6410] |
| Dual (RNA + *K* = 5 anchors) | 0.9571 [0.9550, 0.9591] | 0.5231 [0.5072, 0.5327] | 0.4806 [0.4686, 0.4906] | 0.6633 [0.6548, 0.6717] |
| N1-Dual (Permuted anchor, *K* = 5) | 0.9475 [0.9449, 0.9500] | 0.2083 [0.1878, 0.2269] | 0.3017 [0.2875, 0.3160] | 0.6347 [0.6259, 0.6434] |
| N2 (Permuted RNA, *K* = 5) | 0.9366 [0.9338, 0.9394] | 0.3265 [0.3074, 0.3418] | 0.1904 [0.1758, 0.2039] | 0.6084 [0.6000, 0.6171] |
| Paired Δ: Dual (*K* = 5) minus B1 | **+0.0052 [+0.0039, +0.0066]** | **+0.1687 [+0.1516, +0.1857]** | **+0.0773 [+0.0687, +0.0859]** | **+0.0135 [+0.0084, +0.0183]** |
| Paired Δ: Dual (*K* = 5) minus Dual (*K* = 0) | **+0.0032 [+0.0021, +0.0044]** | **+0.1638 [+0.1478, +0.1798]** | **+0.0757 [+0.0677, +0.0834]** | **+0.0128 [+0.0083, +0.0173]** |
| Paired Δ: Dual (*K* = 5) minus B2 (scalar) | **+0.0052 [+0.0039, +0.0066]** | **+0.0503 [+0.0411, +0.0596]** | **+0.0773 [+0.0687, +0.0859]** | **+0.0135 [+0.0084, +0.0183]** |
| Paired Δ: Dual (*K* = 5) minus B3 (affine) | **+0.0052 [+0.0039, +0.0066]** | **+0.0660 [+0.0567, +0.0747]** | **+0.0866 [+0.0780, +0.0958]** | **+0.0135 [+0.0084, +0.0183]** |
| Paired Δ: Dual (*K* = 5) minus Anchor-only (*K* = 5) | **+0.0054 [+0.0038, +0.0070]** | **+0.0717 [+0.0618, +0.0814]** | **+0.1325 [+0.1215, +0.1433]** | **+0.0306 [+0.0249, +0.0362]** |
| Paired Δ: Dual (*K* = 5) minus N1-Dual | **+0.0096 [+0.0081, +0.0111]** | **+0.3148 [+0.2922, +0.3343]** | **+0.1789 [+0.1673, +0.1908]** | **+0.0286 [+0.0226, +0.0343]** |
| Paired Δ: Dual (*K* = 5) minus N2 | **+0.0205 [+0.0181, +0.0227]** | **+0.1966 [+0.1833, +0.2081]** | **+0.2902 [+0.2751, +0.3056]** | **+0.0549 [+0.0480, +0.0614]** |
| Paired Δ: Anchor-only (*K* = 5) minus B1 | −0.0001 [−0.0016, +0.0014] | **+0.0969 [+0.0744, +0.1194]** | **−0.0553 [−0.0714, −0.0385]** | **−0.0171 [−0.0229, −0.0114]** |
| **Individual pan-cancer screens (absolute marginal CIs and paired Dual *K* = 5 contrasts)** | | | | |
| CTRPv2 (*n* = 622): B1 | 0.9503 [0.9454, 0.9546] | 0.4663 [0.4296, 0.4968] | 0.4420 [0.4179, 0.4654] | 0.6479 [0.6337, 0.6624] |
| CTRPv2: Dual (*K* = 5) | 0.9555 [0.9513, 0.9591] | 0.6213 [0.5993, 0.6382] | 0.5250 [0.5073, 0.5416] | 0.6605 [0.6465, 0.6740] |
| CTRPv2: Paired Δ (Dual minus B1) | **+0.0052 [+0.0028, +0.0078]** | **+0.1550 [+0.1321, +0.1812]** | **+0.0830 [+0.0692, +0.0982]** | **+0.0125 [+0.0033, +0.0225]** |
| CTRPv2: Paired Δ (Dual minus *K* = 0) | **+0.0023 [+0.0005, +0.0042]** | **+0.1469 [+0.1262, +0.1700]** | **+0.0698 [+0.0582, +0.0830]** | **+0.0138 [+0.0057, +0.0222]** |
| GDSC2 (*n* = 680): B1 | 0.9458 [0.9424, 0.9494] | 0.3014 [0.2760, 0.3240] | 0.4343 [0.4125, 0.4551] | 0.5935 [0.5800, 0.6072] |
| GDSC2: Dual (*K* = 5) | 0.9502 [0.9470, 0.9533] | 0.4530 [0.4320, 0.4689] | 0.5094 [0.4917, 0.5251] | 0.6038 [0.5903, 0.6170] |
| GDSC2: Paired Δ (Dual minus B1) | **+0.0044 [+0.0027, +0.0062]** | **+0.1515 [+0.1312, +0.1708]** | **+0.0751 [+0.0623, +0.0882]** | **+0.0103 [+0.0043, +0.0166]** |
| GDSC2: Paired Δ (Dual minus *K* = 0) | **+0.0023 [+0.0009, +0.0037]** | **+0.1449 [+0.1246, +0.1634]** | **+0.0780 [+0.0656, +0.0907]** | **+0.0068 [+0.0015, +0.0120]** |
| PRISM20Q2 (*n* = 430): B1 | 0.9595 [0.9554, 0.9633] | 0.2956 [0.2537, 0.3309] | 0.3335 [0.3078, 0.3599] | 0.7079 [0.6926, 0.7237] |
| PRISM20Q2: Dual (*K* = 5) | 0.9656 [0.9621, 0.9687] | 0.4951 [0.4676, 0.5163] | 0.4072 [0.3860, 0.4284] | 0.7256 [0.7099, 0.7410] |
| PRISM20Q2: Paired Δ (Dual minus B1) | **+0.0061 [+0.0035, +0.0086]** | **+0.1995 [+0.1621, +0.2385]** | **+0.0737 [+0.0585, +0.0894]** | **+0.0177 [+0.0082, +0.0271]** |
| PRISM20Q2: Paired Δ (Dual minus *K* = 0) | **+0.0052 [+0.0027, +0.0077]** | **+0.1997 [+0.1620, +0.2371]** | **+0.0791 [+0.0646, +0.0939]** | **+0.0177 [+0.0086, +0.0270]** |

*Per-screen consistency & provenance: All seven Dual (K = 5) paired contrasts (minus B1, Dual K = 0, B2, B3, Anchor-only, N1-Dual, and N2) also had 95% CIs entirely above zero across all four metrics within every individual pan-cancer screen (CTRPv2, GDSC2, and PRISM20Q2). All 128 contrast rows were computed without refitting from stored held-out predictions and are packaged alongside the manuscript in `tables/H1V2_PANCANCER_TABLE_S2_PAIRED.tsv` (`scripts/run_h1v2_posthoc_tables.py`).*

**Supplementary Table S3 | Descriptive top-five shortlist impact of Dual (*K* = 5) versus B1 and Dual (*K* = 0) across held-out samples. Counts are descriptive sample summaries without separate hypothesis tests; paired Precision@5 95% CIs are reported in Main Table 1 and Supplementary Table S8. Under the primary LICOB selection weight ($\lambda_{\text{sel}} = 0.12$), Dual altered ≥1 top-five compound in 71.1% of donors relative to B1. Across LICOB donors, Dual (*K* = 5) yielded lower observed mean hits (1.95 vs. 2.08 for B1 and 2.13 for *K* = 0) and lower true #1 drug inclusion (52.6% vs. 57.9%). It also produced more worsened than improved shortlists (28.9% vs. 15.8% against B1; 34.2% vs. 15.8% against *K* = 0; sensitivity at $\lambda_{\text{sel}} = 0.06$ in Supplementary Table S10).**

*Part A: Mean true in vitro top-five hits per shortlist (out of 5) and true #1 active drug inclusion*

| Cohort (*n*; obs. *Q*) | B0 Hits | B1 Hits | Dual *K* = 0 | Dual *K* = 5 | True #1 (B1) | True #1 (*K* = 5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pan-cancer macro (938; 35–60) | 3.13 | 3.25 | 3.25 | 3.32 | 86.1% | 87.1% |
| CTRPv2 (622; 39–60) | 3.10 | 3.24 | 3.23 | 3.30 | 84.6% | 86.3% |
| GDSC2 (680; 36–60) | 2.85 | 2.97 | 2.99 | 3.02 | 84.6% | 85.0% |
| PRISM20Q2 (430; 35–60) | 3.44 | 3.54 | 3.54 | 3.63 | 89.3% | 90.0% |
| LIMORE 2D (50; 60) | 2.18 | 2.34 | 2.26 | 2.38 | 44.0% | 52.0% |
| LICOB 3D (38; 68; $\lambda_{\text{sel}} = 0.12$) | 2.11 | 2.08 | 2.13 | 1.95 | 57.9% | 52.6% |

*Part B: Shortlist turnover, direction of hit-count change, and overlap with static B0 shortlists*

| Cohort (*n*; obs. *Q*) | Changed ≥1 vs. B1 | Impr. vs. B1 | Tied vs. B1 | Wors. vs. B1 | Impr. / Wors. vs. *K* = 0 | Overlap w/ B0 (B1 → *K* = 5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pan-cancer macro (938; 35–60) | 47.0% | 16.1% | 74.4% | 9.5% | 13.7% / 7.4% | 4.44 → 4.17 |
| CTRPv2 (622; 39–60) | 60.5% | 19.9% | 66.4% | 13.7% | 16.9% / 9.8% | 4.39 → 3.90 |
| GDSC2 (680; 36–60) | 34.9% | 11.8% | 81.5% | 6.8% | 8.4% / 5.0% | 4.59 → 4.40 |
| PRISM20Q2 (430; 35–60) | 45.6% | 16.5% | 75.3% | 8.1% | 15.8% / 7.4% | 4.35 → 4.20 |
| LIMORE 2D (50; 60) | 84.0% | 24.0% | 56.0% | 20.0% | 30.0% / 20.0% | 4.18 → 3.44 |
| LICOB 3D (38; 68; $\lambda_{\text{sel}} = 0.12$) | 71.1% | 15.8% | 55.3% | 28.9% | 15.8% / 34.2% | 4.21 → 3.39 |

*Metric definitions and illustrative CTRPv2 cases: In Part A, **Hits** counts true in vitro top-five compounds inside the predicted top-five shortlist (out of 5), whereas **True #1** records whether the single most sensitive true compound appeared in the top-five shortlist. In Part B, **Changed ≥1** denotes shortlist turnover (percentage of samples with at least one altered compound in the predicted top-five shortlist relative to B1), **Impr.** and **Wors.** denote Improved and Worsened samples (strictly more or strictly fewer hits than B1 or matched K = 0), and **Overlap w/ B0** counts predicted top-five compounds shared with the static drug-mean B0 shortlist (4.44 → 4.17 out of 5). The following cases illustrate possible shortlist changes and were not sampled to estimate their frequency (B1 and matched K = 0 tied on hit count): Dual (K = 5) added 1S,3R-RSL-3 and doxorubicin on lymphoid line REC-1 (0 → 0 → 2/5 hits) and pluripotin and AZD7762 on CNS line KG-1-C (2 → 2 → 4/5), whereas on lymphoid line P3HR1 it displaced active mitotic drugs (3 → 3 → 1/5). Provenance: Computed from stored held-out predictions without refitting (`scripts/run_h1v2_posthoc_tables.py`).*

**Supplementary Table S4 | Stage 1 inner-validation policy-selection diagnostics within fixed eight-compound reserves. Each row compares the policy selected by inner cross-validation against the mean of three fixed-seed random orderings (`random-971`, `random-972`, `random-973`) evaluated in the same inner-training reserve, averaged equally across inner folds and tasks (`Tasks` sums to 31 task–modality folds: 3 pan-cancer screens × 2 modalities × 3 folds + 2 HCC cohorts × 2 modalities × 3 folds + 1 transfer fold). These diagnostics summarize the inner-validation results used for policy selection; they do not report CIs or *p*-values and are not independent outer-test estimates of policy benefit (values are shown to four decimal places; full precision is archived in Supplementary Methods S3 and `H1V2_STAGE1_INNER_DIAGNOSTICS_COHORT.tsv`).**

| Cohort | Modality | Tasks | ΔNDCG@5 | ΔPrecision@5 | ΔPer-Drug ρ | ΔSelection Utility |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CTRPv2 | Anchor-only | 3 | +0.0013 | +0.0045 | +0.0138 | +0.0021 |
| CTRPv2 | Dual | 3 | +0.0006 | +0.0012 | +0.0089 | +0.0012 |
| GDSC2 | Anchor-only | 3 | +0.0009 | +0.0017 | +0.0379 | +0.0032 |
| GDSC2 | Dual | 3 | +0.0001 | −0.0013 | +0.0187 | +0.0012 |
| PRISM20Q2 | Anchor-only | 3 | +0.0035 | +0.0061 | +0.0306 | +0.0053 |
| PRISM20Q2 | Dual | 3 | +0.0023 | +0.0044 | +0.0211 | +0.0035 |
| **Pan-cancer macro (3 screens)** | **Anchor-only** | **9** | **+0.0019** | **+0.0041** | **+0.0274** | **+0.0035** |
| **Pan-cancer macro (3 screens)** | **Dual** | **9** | **+0.0010** | **+0.0014** | **+0.0163** | **+0.0020** |
| LIMORE | Anchor-only | 3 | +0.0111 | +0.0166 | +0.0104 | +0.0117 |
| LIMORE | Dual | 3 | +0.0139 | +0.0269 | +0.0333 | +0.0159 |
| LICOB ($\lambda_{\text{sel}} = 0.12$) | Anchor-only | 3 | +0.0154 | +0.0175 | +0.0031 | +0.0158 |
| LICOB ($\lambda_{\text{sel}} = 0.12$) | Dual | 3 | +0.0114 | +0.0163 | +0.0051 | +0.0120 |
| LIMORE → LICOB (source inner) | Anchor-only | 1 | +0.0120 | +0.0006 | +0.0216 | +0.0133 |

*Selection summary & note: Selection utility equals NDCG@5 + 0.06 ρ on pan-cancer, LIMORE, and LIMORE → LICOB source-inner tasks, and NDCG@5 + 0.12 ρ on LICOB (re-selecting LICOB at $\lambda_{\text{sel}} = 0.06$ shifts LICOB-0 Dual from Supervised-Greedy-Dual to chemistry; Supplementary Table S10). Random orderings served as diagnostic controls and were excluded from deployable policy selection. Inner CV chose supervised greedy policies in 25/31 task–modality folds (15 Supervised-Greedy-Dual, 6 Supervised-Greedy-NDCG, 4 RNA-Residual-Greedy) and unsupervised diversity in 6/31 folds (3 chemistry, 3 log-determinant; 5/6 LICOB folds). The utility of the selected policy exceeded the three-seed random mean in 29/31 folds (exceptions: LICOB-2 Dual chemistry, −0.0015; LIMORE-2 Anchor-only log-determinant, −0.0016) and matched or exceeded the best individual random seed in 24 of 31 task–modality folds (22 strict improvements, 2 exact ties with identical five-drug sets in LICOB-0 and LICOB-2 Anchor-only, and 7 below best random). The LIMORE → LICOB row reflects source-side inner diagnostics rather than held-out LICOB transfer; provenance paths are indexed in Supplementary Methods S3.*

**Supplementary Table S5 | Summary of recurring and representative *K* = 5 anchor compounds selected and held fixed per outer fold (fold-locked) alongside source-reported target annotations. Full per-fold anchor rankings and compound identifiers are archived in `H1V2_SELECTED_ANCHORS_MOA.tsv`; anchor identities vary across folds with high chemical diversity (mean pairwise Tanimoto diversity, 0.916–0.925) and do not define a single universal five-drug panel.**

| Cohort (Arm) | Recurring Anchors (Folds) | Representative Fold-Specific Anchors | Source-Reported Target Classes |
| :--- | :--- | :--- | :--- |
| CTRPv2 (Dual) | rapamycin (3/3, mTOR); ceranib-2 (2/3, ceramidase); topotecan (2/3, Topo I); leptomycin B (2/3, XPO1) | MLN2238 (PSMB5), 17-AAG (HSP90), GDC-0941 (PI3K), 1S,3R-RSL-3 (GPX4), PD318088 (MEK1/2) | PI3K/mTOR, HSP90/proteasome, XPO1, Topo I, ferroptosis |
| GDSC2 (Dual) | 17-AAG (2/3, HSP90); buparlisib (2/3, PI3K); cediranib (2/3, VEGFR/PDGFR); SGC0946 (2/3, DOT1L); JNJ-26854165 (2/3, MDM2) | YM155 (Survivin), VE821 (ATR), motesanib (VEGFR/RET), GDC0810 (ESR1/2), P22077 (USP7/47) | PI3K, HSP90, multi-RTK, DOT1L epigenetics, MDM2, ATR |
| PRISM20Q2 (Dual) | everolimus (2/3, mTOR); copanlisib (2/3, PI3K); batimastat (2/3, MMP/ADAM) | AZD2014 (mTOR), porfimer, panobinostat (HDAC), kinase and cytotoxic agents | PI3K/mTOR, metalloprotease, epigenetic and cytotoxic |
| LIMORE 2D (Dual) | docetaxel (2/3, Microtubule); NU-7441 (2/3, DNA-PK) | regorafenib (multi-RTK), ganetespib (HSP90), panobinostat, bosutinib, doxorubicin, ABT-199/ABT-263 (BCL2) | Microtubule, DNA-PK/Topo II, HSP90, RTK/Src, BCL2 |
| LICOB 3D (Anchor) | barasertib (2/3, Aurora B) | 17-AAG/ganetespib (HSP90), OSI-906 (IGF1R), tivantinib (putative MET\*), BI2536 (PLK1), ARV-771 (BET), vinblastine, NU-7441 (Dual f0: ponatinib) | Mitosis, RTK, HSP90, DDR, BET epigenetics |
| LIMORE → LICOB | docetaxel, bosutinib, ganetespib, NU-7441, etoposide (1/1) | None | Microtubule, Abl/Src, HSP90, DNA-PK, Topo II |

*\*Target labels derive from source annotations; compounds such as tivantinib have documented target-independent cytotoxic and microtubule activity, so annotation diversity reflects source-reported pharmacological labels rather than established causal pathway mechanisms.*

**Supplementary Table S6 | Complete 2D raw-curve subsampling schedule metrics, paired contrasts, and design-criteria evidence (Dual *K* = 5; 2,000 lineage-cluster bootstraps; equal-fold weighting). Analyses included 271 CTRPv2 and 679 GDSC2 cell lines evaluated without model refitting relative to reconstructed Full-curve references; design criteria are defined in Main Table 2. Design-criteria outcomes and paired Δρ 95% CI status relative to reconstructed Full-curve are reported in separate columns; a CI spanning zero does not establish equivalence. Bold values denote paired 95% CIs excluding zero.**

*Part A: Absolute NDCG@5 and paired contrasts relative to reconstructed Full-curve*

| Screen & Schedule | Wells (Saved) | NDCG@5 | ΔNDCG@5 vs. Reconst. Full [95% CI] | ΔPrecision@5 vs. Reconst. Full [95% CI] | ΔPer-Drug ρ vs. Reconst. Full [95% CI] |
| :------------------- | :-----------: | :---: | :-----------: | :-----------: | :-----------: |
| CTRPv2 B1 (RNA-only) | 0 (NA) | 0.9488 | NA | NA | NA |
| CTRPv2 Full (16 × 2) | 172 (0.0%) | 0.9546 | Ref | Ref | Ref |
| CTRPv2 Full 1rep (16 × 1) | 92 (46.5%) | 0.9546 | +0.0000 [−0.0011, +0.0011] | −0.0001 [−0.0045, +0.0043] | +0.0004 [−0.0021, +0.0028] |
| CTRPv2 Reduced-8pt (8 × 2) | 92 (46.5%) | 0.9542 | −0.0004 [−0.0013, +0.0004] | −0.0007 [−0.0054, +0.0040] | −0.0020 [−0.0045, +0.0006] |
| CTRPv2 Reduced-6pt (6 × 2) | 72 (58.1%) | 0.9538 | −0.0007 [−0.0020, +0.0006] | **−0.0066 [−0.0127, −0.0006]** | **−0.0056 [−0.0097, −0.0021]** |
| CTRPv2 Reduced-3pt (3 × 2) | 42 (75.6%) | 0.9521 | **−0.0025 [−0.0045, −0.0004]** | **−0.0107 [−0.0210, −0.0005]** | **−0.0193 [−0.0284, −0.0105]** |
| CTRPv2 Single-dose (1 × 2) | 22 (87.2%) | 0.9546 | +0.0000 [−0.0017, +0.0019] | +0.0011 [−0.0083, +0.0109] | **−0.0258 [−0.0335, −0.0179]** |
| GDSC2 B1 (RNA-only) | 0 (NA) | 0.9455 | NA | NA | NA |
| GDSC2 Full (7 × 1) | 47 (0.0%) | 0.9491 | Ref | Ref | Ref |
| GDSC2 Reduced-6pt (6 × 1) | 42 (10.6%) | 0.9494 | +0.0002 [−0.0006, +0.0011] | +0.0006 [−0.0023, +0.0039] | +0.0005 [−0.0040, +0.0046] |
| GDSC2 Reduced-3pt (3 × 1) | 27 (42.6%) | 0.9487 | −0.0005 [−0.0017, +0.0007] | +0.0000 [−0.0047, +0.0048] | **−0.0199 [−0.0302, −0.0092]** |
| GDSC2 Single-dose (1 × 1) | 17 (63.8%) | 0.9485 | −0.0006 [−0.0018, +0.0005] | **−0.0059 [−0.0107, −0.0014]** | **−0.0142 [−0.0268, −0.0022]** |

*Part B: Paired performance contrasts against B0 (drug mean) and B1 (RNA-only), design criteria, and Δρ CI status vs. reconstructed Full-curve*

| Screen & Schedule | ΔNDCG@5 vs. B0 [95% CI] | ΔNDCG@5 vs. B1 [95% CI] | ΔPrecision@5 vs. B1 [95% CI] | Δρ vs. B1 [95% CI] | Design criteria | Δρ CI vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CTRPv2 Full (172w) | **+0.0169 [+0.0114, +0.0228]** | **+0.0058 [+0.0021, +0.0096]** | **+0.0157 [+0.0007, +0.0303]** | **+0.1383 [+0.0993, +0.1849]** | Reference | – |
| CTRPv2 Full 1rep (92w) | **+0.0169 [+0.0113, +0.0230]** | **+0.0058 [+0.0020, +0.0097]** | **+0.0156 [+0.0013, +0.0306]** | **+0.1386 [+0.1000, +0.1848]** | Criteria met | CI spans 0 |
| CTRPv2 Reduced-8pt (92w) | **+0.0165 [+0.0110, +0.0223]** | **+0.0054 [+0.0018, +0.0090]** | **+0.0150 [+0.0001, +0.0301]** | **+0.1363 [+0.0970, +0.1824]** | Criteria met | CI spans 0 |
| CTRPv2 Reduced-6pt (72w) | **+0.0162 [+0.0106, +0.0224]** | **+0.0051 [+0.0014, +0.0089]** | +0.0091 [−0.0050, +0.0234] | **+0.1326 [+0.0935, +0.1786]** | Criteria met | CI below 0 |
| CTRPv2 Reduced-3pt (42w) | **+0.0144 [+0.0091, +0.0202]** | +0.0033 [−0.0002, +0.0071] | +0.0050 [−0.0099, +0.0201] | **+0.1189 [+0.0805, +0.1637]** | Criteria not met: P@5 / B1 | CI below 0 |
| CTRPv2 Single-dose (22w) | **+0.0169 [+0.0118, +0.0225]** | **+0.0058 [+0.0026, +0.0093]** | **+0.0168 [+0.0020, +0.0319]** | **+0.1125 [+0.0727, +0.1578]** | Criteria met | CI below 0 |
| GDSC2 Full (47w) | **+0.0078 [+0.0049, +0.0109]** | **+0.0036 [+0.0020, +0.0055]** | **+0.0071 [+0.0012, +0.0134]** | **+0.0882 [+0.0683, +0.1066]** | Reference | – |
| GDSC2 Reduced-6pt (42w) | **+0.0081 [+0.0053, +0.0109]** | **+0.0039 [+0.0021, +0.0058]** | **+0.0078 [+0.0019, +0.0137]** | **+0.0887 [+0.0679, +0.1074]** | Criteria not met: <20% well savings | CI spans 0 |
| GDSC2 Reduced-3pt (27w) | **+0.0074 [+0.0046, +0.0101]** | **+0.0032 [+0.0014, +0.0051]** | **+0.0072 [+0.0007, +0.0137]** | **+0.0683 [+0.0486, +0.0871]** | Criteria met | CI below 0 |
| GDSC2 Single-dose (17w) | **+0.0072 [+0.0045, +0.0100]** | **+0.0030 [+0.0014, +0.0046]** | +0.0013 [−0.0043, +0.0066] | **+0.0740 [+0.0547, +0.0928]** | Criteria met | CI below 0 |

*Note: Design criteria match Main Table 2 (≥20% incremental anchor-well savings relative to reconstructed Full-curve, paired 95% CI lower bounds ≥ −0.010 for ΔNDCG@5 and ≥ −0.020 for ΔPrecision@5 vs. reconstructed Full-curve, and ΔNDCG@5 95% CI lower bounds > 0 vs. both B0 and B1). The rightmost column summarizes the paired Δρ 95% CI relative to reconstructed Full-curve from Part A (per-drug ρ is not a design criterion).*

**Supplementary Table S6 (continued) | Post-hoc contrasts on matched raw-curve samples.** *K* = 0 uses zero additional anchor wells. For B2, the frozen base received the identical five measurements and order used by Dual at that schedule. Published-anchor is the archived input reference. All metrics used original observed queries ($Q=60$), 2,000 lineage resamples and equal weighting of the three folds. The source TSV also gives B2 shortlist contrasts, Anchor-only versus its matched $K=0$, fold-specific estimates and infeasible schedules. These post-hoc comparisons assess incremental predictive value separately from the original shortlist gate.

| Screen (*n*), schedule | ΔNDCG@5 vs K = 0 | ΔPrecision@5 vs K = 0 | Δ per-drug ρ vs K = 0 | Δ per-drug ρ vs B2 |
| --- | --- | --- | --- | --- |
| CTRPv2 (271), Published-anchor | +0.0020 [−0.0010, +0.0051] | +0.0075 [−0.0054, +0.0198] | +0.1314 [+0.0964, +0.1728] | +0.0533 [+0.0366, +0.0704] |
| CTRPv2 (271), Full-curve (172w) | +0.0017 [−0.0010, +0.0046] | +0.0110 [−0.0026, +0.0238] | +0.1297 [+0.0950, +0.1707] | +0.0522 [+0.0359, +0.0697] |
| CTRPv2 (271), Full-curve-1rep (92w) | +0.0018 [−0.0012, +0.0049] | +0.0110 [−0.0021, +0.0239] | +0.1300 [+0.0953, +0.1707] | +0.0509 [+0.0344, +0.0683] |
| CTRPv2 (271), Reduced-8pt (92w) | +0.0013 [−0.0014, +0.0042] | +0.0103 [−0.0021, +0.0226] | +0.1277 [+0.0927, +0.1685] | +0.0516 [+0.0345, +0.0697] |
| CTRPv2 (271), Reduced-6pt (72w) | +0.0010 [−0.0020, +0.0043] | +0.0044 [−0.0082, +0.0170] | +0.1241 [+0.0891, +0.1652] | +0.0511 [+0.0337, +0.0696] |
| CTRPv2 (271), Reduced-3pt (42w) | −0.0007 [−0.0036, +0.0025] | +0.0004 [−0.0124, +0.0137] | +0.1103 [+0.0767, +0.1501] | +0.0460 [+0.0255, +0.0679] |
| CTRPv2 (271), Single-dose (22w) | +0.0018 [−0.0007, +0.0044] | +0.0122 [+0.0004, +0.0242] | +0.1039 [+0.0691, +0.1443] | +0.0535 [+0.0320, +0.0758] |
| GDSC2 (679), Published-anchor | +0.0023 [+0.0008, +0.0037] | +0.0065 [+0.0011, +0.0121] | +0.1453 [+0.1254, +0.1637] | +0.0741 [+0.0548, +0.0927] |
| GDSC2 (679), Full-curve (47w) | +0.0014 [+0.0001, +0.0029] | +0.0035 [−0.0020, +0.0092] | +0.0816 [+0.0620, +0.1002] | +0.0431 [+0.0222, +0.0626] |
| GDSC2 (679), Reduced-6pt (42w) | +0.0017 [+0.0003, +0.0031] | +0.0041 [−0.0009, +0.0097] | +0.0821 [+0.0619, +0.1010] | +0.0461 [+0.0256, +0.0651] |
| GDSC2 (679), Reduced-3pt (27w) | +0.0010 [−0.0004, +0.0024] | +0.0035 [−0.0023, +0.0092] | +0.0617 [+0.0429, +0.0798] | +0.0365 [+0.0155, +0.0575] |
| GDSC2 (679), Single-dose (17w) | +0.0008 [−0.0005, +0.0021] | −0.0024 [−0.0071, +0.0023] | +0.0674 [+0.0485, +0.0856] | +0.0299 [+0.0092, +0.0496] |

**Supplementary Table S7 | Post-hoc 2D raw-curve paired contrasts: equal 92-well budget allocation and subsampled schedules versus published anchor-response summaries (`Published-anchor`; 2,000 lineage-cluster bootstraps; frozen prediction models without refitting; plotted in Main Fig. 3c,d). Bold values denote paired 95% CIs excluding zero.**

| Post-Hoc Paired Contrast | Screen (*n*) | ΔNDCG@5 [95% CI] | ΔPrecision@5 [95% CI] | ΔPer-Drug ρ [95% CI] |
| :------------------------- | :---: | :-----------: | :-----------: | :-----------: |
| **Equal 92-well budget allocation (16pt × 1rep minus 8pt × 2rep)** | | | | |
| Dual: 16pt × 1rep minus 8pt × 2rep | CTRPv2 (271) | +0.0004 [−0.0008, +0.0016] | +0.0006 [−0.0045, +0.0061] | +0.0023 [−0.0012, +0.0060] |
| Anchor-only: 16pt × 1rep minus 8pt × 2rep | CTRPv2 (271) | +0.0009 [−0.0003, +0.0023] | −0.0012 [−0.0069, +0.0050] | **+0.0073 [+0.0011, +0.0140]** |
| **Subsampled schedules versus Published-anchor Dual predictions** | | | | |
| Dual: Reconstructed Full (172w) minus Published-anchor | CTRPv2 (271) | −0.0002 [−0.0014, +0.0010] | +0.0036 [−0.0014, +0.0088] | −0.0017 [−0.0057, +0.0021] |
| Dual: Reduced-8pt (92w) minus Published-anchor | CTRPv2 (271) | −0.0006 [−0.0020, +0.0007] | +0.0029 [−0.0026, +0.0083] | −0.0037 [−0.0081, +0.0007] |
| Dual: Single-dose (22w) minus Published-anchor | CTRPv2 (271) | −0.0002 [−0.0022, +0.0018] | +0.0047 [−0.0052, +0.0142] | **−0.0275 [−0.0364, −0.0182]** |
| Dual: Reconstructed Full (47w) minus Published-anchor | GDSC2 (679) | −0.0008 [−0.0019, +0.0002] | −0.0030 [−0.0075, +0.0015] | **−0.0637 [−0.0754, −0.0520]** |
| Dual: Reduced-3pt (27w) minus Published-anchor | GDSC2 (679) | −0.0013 [−0.0025, +0.0000] | −0.0030 [−0.0080, +0.0020] | **−0.0836 [−0.0965, −0.0709]** |
| Dual: Single-dose (17w) minus Published-anchor | GDSC2 (679) | **−0.0014 [−0.0026, −0.0004]** | **−0.0089 [−0.0143, −0.0039]** | **−0.0779 [−0.0939, −0.0622]** |

**Supplementary Table S8 | Complete exploratory HCC 2D (LIMORE), 3D PDO (LICOB; primary selection weight $\lambda_{\text{sel}} = 0.12$), and source-only transfer evaluation at *K* = 5. Values summarize 2,000 cluster bootstraps over cell lines in LIMORE (*Q* = 60) or donors in LICOB (*Q* = 68) and LIMORE → LICOB transfer (*Q* = 45), using stored held-out predictions without refitting (sensitivity at $\lambda_{\text{sel}} = 0.06$ in Supplementary Table S10). Part A reports absolute metrics with marginal 95% CIs (unbolded to stay distinct from paired inference). Part B reports 27 paired contrasts (`H1V2_LICOB_DUAL_COMPLETE_S8.tsv`), answering whether anchors improve over no-anchor baselines (B1, *K* = 0), how combined models compare with separately selected Anchor-only models, and whether fitted models outperform pre-defined anchor controls (Bsimple, B2, B3); bold values denote paired 95% CIs excluding zero.**

*Part A: Absolute metrics and marginal 95% CIs (columns ordered to match Main Table 1 and Supplementary Table S2)*

| Cohort & Model Arm | NDCG@5 [95% CI] | Per-Drug ρ [95% CI] | Interaction ρ [95% CI] | Precision@5 [95% CI] |
| :------------------------- | :-----------: | :-----------: | :-----------: | :-----------: |
| **LIMORE 2D HCC cell lines (*n* = 50 lines, *Q* = 60 query drugs)** | | | | |
| Bsimple (B4/B4/B0) | 0.8892 [0.8698, 0.9085] | 0.2775 [0.1845, 0.3322] | 0.2219 [0.1561, 0.2758] | 0.4600 [0.4160, 0.5080] |
| B1 (RNA-only) | 0.8880 [0.8677, 0.9073] | 0.4218 [0.3037, 0.4931] | 0.3764 [0.2883, 0.4444] | 0.4680 [0.4120, 0.5240] |
| Dual (*K* = 0, same fitted model) | 0.8843 [0.8635, 0.9041] | 0.4151 [0.2912, 0.4897] | 0.3646 [0.2760, 0.4371] | 0.4520 [0.3960, 0.5040] |
| Anchor-only (*K* = 5) | 0.8856 [0.8641, 0.9055] | 0.5075 [0.3887, 0.5724] | 0.4035 [0.3151, 0.4747] | 0.4280 [0.3760, 0.4800] |
| Dual (*K* = 5) | 0.8934 [0.8744, 0.9115] | 0.4869 [0.3659, 0.5542] | 0.4182 [0.3226, 0.4873] | 0.4760 [0.4320, 0.5200] |
| **LICOB 3D adult HCC PDOs (*n* = 38 donors, *Q* = 68 query drugs; $\lambda_{\text{sel}} = 0.12$)** | | | | |
| Bsimple (B4, 3/3 folds) | 0.8558 [0.8266, 0.8806] | 0.3301 [0.2356, 0.3920] | 0.2314 [0.1495, 0.3058] | 0.3947 [0.3316, 0.4632] |
| B1 (RNA-only) | 0.8697 [0.8461, 0.8929] | 0.1170 [−0.0160, +0.2247] | 0.1852 [0.0840, 0.2793] | 0.4158 [0.3578, 0.4842] |
| Dual (*K* = 0, same fitted model) | 0.8739 [0.8515, 0.8960] | 0.1170 [−0.0137, +0.2247] | 0.1844 [0.0838, 0.2771] | 0.4263 [0.3684, 0.4895] |
| Anchor-only (*K* = 5) | 0.8771 [0.8537, 0.8977] | 0.3938 [0.3099, 0.4347] | 0.2651 [0.1848, 0.3279] | 0.4053 [0.3421, 0.4684] |
| Dual (*K* = 5) | 0.8728 [0.8433, 0.8991] | 0.3974 [0.2967, 0.4557] | 0.2485 [0.1759, 0.3143] | 0.3895 [0.3263, 0.4579] |
| **LIMORE → LICOB source-only transfer (*n* = 38 test donors, *Q* = 45 query drugs, 0 target training donors, 0 target RNA, *K* = 5 test anchors)** | | | | |
| Bsimple (B4) | 0.7315 [0.6917, 0.7677] | 0.2727 [0.1577, 0.3746] | 0.0240 [−0.0379, +0.0819] | 0.3053 [0.2579, 0.3474] |
| Anchor-only (*K* = 5) | 0.7812 [0.7378, 0.8216] | 0.3361 [0.2287, 0.4208] | 0.1415 [0.0836, 0.2026] | 0.3316 [0.2737, 0.3947] |

*Part B: Complete paired 95% CI contrasts across LIMORE, LICOB, and source-only transfer (K = 5)*

| Cohort & Paired Contrast (*K* = 5) | ΔNDCG@5 [95% CI] | ΔPer-Drug ρ [95% CI] | ΔInteraction ρ [95% CI] | ΔPrecision@5 [95% CI] |
| :------------------------- | :-----------: | :-----------: | :-----------: | :-----------: |
| **LIMORE 2D HCC cell lines (*n* = 50 lines, *Q* = 60 query drugs)** | | | | |
| Dual minus B1 (RNA-only) | +0.0054 [−0.0091, +0.0191] | **+0.0650 [+0.0142, +0.1176]** | +0.0418 [−0.0170, +0.1033] | +0.0080 [−0.0360, +0.0520] |
| Dual minus Dual (*K* = 0) | +0.0090 [−0.0072, +0.0246] | **+0.0718 [+0.0226, +0.1230]** | +0.0535 [−0.0066, +0.1123] | +0.0240 [−0.0240, +0.0720] |
| Dual minus Anchor-only | +0.0078 [−0.0092, +0.0245] | −0.0206 [−0.0774, +0.0297] | +0.0147 [−0.0428, +0.0680] | **+0.0480 [+0.0080, +0.0880]** |
| Dual minus B2 (scalar shift) | +0.0102 [−0.0051, +0.0256] | −0.0043 [−0.0731, +0.0569] | **+0.1791 [+0.1027, +0.2482]** | +0.0120 [−0.0320, +0.0600] |
| Dual minus B3 (affine shift) | +0.0102 [−0.0051, +0.0256] | +0.0157 [−0.0506, +0.0732] | **+0.1188 [+0.0400, +0.2113]** | +0.0120 [−0.0320, +0.0600] |
| Dual minus N1-Dual (anchor perm.) | **+0.0276 [+0.0088, +0.0481]** | **+0.3422 [+0.1990, +0.4590]** | **+0.3701 [+0.2399, +0.4916]** | **+0.0640 [+0.0200, +0.1081]** |
| Dual minus N2 (RNA perm.) | **+0.0237 [+0.0108, +0.0371]** | **+0.1913 [+0.0595, +0.3090]** | **+0.1402 [+0.0629, +0.2155]** | +0.0200 [−0.0160, +0.0560] |
| Anchor-only minus B1 (RNA-only) | −0.0024 [−0.0188, +0.0152] | **+0.0856 [+0.0169, +0.1550]** | +0.0272 [−0.0468, +0.1035] | −0.0400 [−0.0840, +0.0040] |
| **LICOB 3D adult HCC PDOs (*n* = 38 donors, *Q* = 68 query drugs; $\lambda_{\text{sel}} = 0.12$)** | | | | |
| Anchor-only minus B1 (RNA-only) | +0.0075 [−0.0104, +0.0252] | **+0.2769 [+0.1473, +0.3918]** | +0.0800 [−0.0299, +0.1896] | −0.0105 [−0.0579, +0.0368] |
| Anchor-only minus Anchor-only (*K* = 0) | +0.0044 [−0.0154, +0.0231] | **+0.3938 [+0.3099, +0.4347]** | **+0.2651 [+0.1848, +0.3279]** | −0.0053 [−0.0526, +0.0421] |
| Anchor-only minus Bsimple (B4) | **+0.0214 [+0.0047, +0.0396]** | **+0.0637 [+0.0085, +0.1095]** | +0.0337 [−0.0182, +0.0831] | +0.0105 [−0.0316, +0.0579] |
| Anchor-only minus B2 (scalar shift) | +0.0049 [−0.0119, +0.0208] | +0.0744 [−0.0093, +0.1649] | **+0.1488 [+0.0527, +0.2453]** | −0.0158 [−0.0632, +0.0316] |
| Anchor-only minus B3 (affine shift) | +0.0049 [−0.0119, +0.0208] | +0.0551 [−0.0106, +0.1194] | +0.0556 [−0.0180, +0.1324] | −0.0158 [−0.0632, +0.0316] |
| Anchor-only minus N1 (anchor perm.) | +0.0193 [−0.0092, +0.0503] | **+0.4617 [+0.3155, +0.5598]** | **+0.2505 [+0.1363, +0.3507]** | +0.0421 [−0.0053, +0.0895] |
| Dual minus B1 (RNA-only) | +0.0032 [−0.0200, +0.0231] | **+0.2805 [+0.1550, +0.4037]** | +0.0634 [−0.0105, +0.1420] | −0.0263 [−0.0684, +0.0158] |
| Dual minus Dual (*K* = 0) | −0.0010 [−0.0243, +0.0179] | **+0.2804 [+0.1570, +0.4009]** | +0.0641 [−0.0103, +0.1420] | −0.0368 [−0.0789, +0.0105] |
| Dual minus Anchor-only | −0.0043 [−0.0246, +0.0145] | +0.0036 [−0.0505, +0.0542] | −0.0166 [−0.0814, +0.0582] | −0.0158 [−0.0526, +0.0211] |
| Dual minus N1-Dual (anchor perm.) | +0.0271 [−0.0048, +0.0578] | **+0.4065 [+0.2341, +0.5421]** | **+0.1538 [+0.0581, +0.2456]** | +0.0368 [−0.0105, +0.0842] |
| Dual minus B2 (scalar shift) | +0.0006 [−0.0231, +0.0203] | +0.0780 [−0.0037, +0.1686] | **+0.1322 [+0.0548, +0.2143]** | −0.0316 [−0.0789, +0.0105] |
| Dual minus B3 (affine shift) | +0.0006 [−0.0231, +0.0203] | +0.0587 [−0.0184, +0.1387] | +0.0390 [−0.0468, +0.1299] | −0.0316 [−0.0789, +0.0105] |
| Dual minus Bsimple (B4) | +0.0171 [−0.0063, +0.0419] | +0.0673 [−0.0042, +0.1255] | +0.0171 [−0.0585, +0.1036] | −0.0053 [−0.0526, +0.0474] |
| Dual minus N2 (RNA perm.) | +0.0099 [−0.0027, +0.0215] | **+0.0402 [+0.0001, +0.0779]** | **+0.0908 [+0.0382, +0.1418]** | −0.0211 [−0.0526, +0.0105] |
| **LIMORE → LICOB source-only transfer (*n* = 38 test donors, *Q* = 45 query drugs, 0 target training donors, 0 target RNA, *K* = 5 test anchors)** | | | | |
| Anchor-only minus Bsimple (B4) | **+0.0497 [+0.0152, +0.0822]** | **+0.0634 [+0.0172, +0.1125]** | **+0.1175 [+0.0507, +0.1793]** | +0.0263 [−0.0263, +0.0842] |
| Anchor-only minus Anchor-only (*K* = 0) | +0.0323 [−0.0037, +0.0654] | **+0.3361 [+0.2287, +0.4208]** | **+0.1415 [+0.0836, +0.2026]** | +0.0158 [−0.0316, +0.0632] |
| Anchor-only minus B2 (scalar shift) | +0.0323 [−0.0037, +0.0654] | −0.0251 [−0.0749, +0.0287] | **+0.1415 [+0.0836, +0.2026]** | +0.0158 [−0.0316, +0.0632] |
| Anchor-only minus B3 (affine shift) | +0.0323 [−0.0037, +0.0654] | −0.0084 [−0.0555, +0.0457] | +0.0539 [−0.0453, +0.1484] | +0.0158 [−0.0316, +0.0632] |
| Anchor-only minus N1 (anchor perm.) | +0.0500 [−0.0028, +0.1026] | **+0.3250 [+0.1787, +0.4714]** | **+0.1227 [+0.0339, +0.2152]** | +0.0263 [−0.0316, +0.0842] |

*Note on Bsimple, B2, and B3 base selection and anchor order: Bsimple selected anchor-space kNN (B4) in 2/3 LIMORE folds (B4/B4/B0), 3/3 LICOB folds, and LIMORE → LICOB transfer. B2, B3, and B4 used the Anchor-only five-anchor order; thus comparisons with Anchor-only shared the exact same five anchors, whereas comparisons with Dual matched anchor budget (K = 5) and observed queries (fold-level Dual ∩ Anchor-only overlaps and matched Dual-order B2/B3 contrasts are reported in Supplementary Table S14). In LIMORE, inner CV selected B1 in folds 0–1 and B0 in fold 2 for B2 and B3. Because B2 and B3 preserve the selected base's within-sample ranking, B2 and B3 yielded identical LIMORE ranking scores (NDCG@5 = 0.8832, Precision@5 = 0.4640). Similarly, LICOB inner CV selected B0 in fold 0 and B1 in folds 1–2 for B2 and B3, giving identical LICOB ranking scores (NDCG@5 = 0.8722, Precision@5 = 0.4211; Supplementary Methods S1).*

**Supplementary Table S9 | Drug-specific Spearman correlations and paired model contrasts for in vitro HCC TKIs (2,000 main-benchmark fold-cluster bootstraps; drug and cohort order matches Supplementary Fig. S5. Exploratory contrasts are unadjusted for multiple testing). Bold values denote paired 95% CIs excluding zero (absolute columns show marginal 95% CIs without bolding). Values reflect in vitro viability stratification rather than clinical treatment outcomes; on LICOB lenvatinib, Anchor-only (+0.673) and Dual (+0.671) yielded similar estimates whose direct paired contrast included zero ($\Delta\rho = -0.002$ [−0.252, +0.215]), not establishing an added RNA benefit.**

| Cohort & TKI (*n*, folds) | B1 (RNA-only) | Dual (*K* = 0) | Dual (*K* = 5) | Anchor (*K* = 5) | Paired Δ (Dual vs. B1) [95% CI] | Paired Δ (Dual vs. *K* = 0) [95% CI] | Paired Δ (Dual vs. Anchor-only) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LICOB Lenvatinib (38, 3) | +0.322 [−0.048, +0.622] | +0.322 [−0.048, +0.622] | +0.671 [+0.348, +0.830] | +0.673 [+0.400, +0.819] | **+0.348 [+0.035, +0.657]** | **+0.348 [+0.035, +0.657]** | −0.002 [−0.252, +0.215] |
| LICOB Sorafenib (38, 3) | +0.413 [+0.019, +0.654] | +0.422 [+0.020, +0.666] | +0.555 [+0.190, +0.776] | +0.500 [+0.136, +0.730] | +0.142 [−0.179, +0.477] | +0.133 [−0.194, +0.476] | +0.054 [−0.102, +0.221] |
| LICOB Regorafenib (38, 3) | +0.379 [+0.034, +0.624] | +0.366 [+0.022, +0.612] | +0.436 [+0.061, +0.701] | +0.412 [+0.065, +0.667] | +0.057 [−0.326, +0.429] | +0.070 [−0.315, +0.441] | +0.024 [−0.143, +0.196] |
| LIMORE Lenvatinib (33, 2)\* | +0.414 [+0.042, +0.694] | +0.414 [+0.042, +0.694] | +0.311 [−0.103, +0.661] | +0.322 [−0.066, +0.651] | −0.102 [−0.309, +0.089] | −0.102 [−0.309, +0.089] | −0.011 [−0.269, +0.226] |
| LIMORE Sorafenib (50, 3) | −0.203 [−0.504, +0.129] | −0.199 [−0.484, +0.119] | −0.042 [−0.295, +0.213] | −0.058 [−0.326, +0.194] | +0.161 [−0.106, +0.420] | +0.157 [−0.103, +0.415] | +0.015 [−0.156, +0.210] |
| LIMORE Regorafenib (33, 2)\* | −0.407 [−0.712, +0.018] | −0.407 [−0.712, +0.018] | −0.197 [−0.516, +0.158] | −0.252 [−0.575, +0.090] | +0.211 [−0.111, +0.505] | +0.211 [−0.111, +0.505] | +0.055 [−0.197, +0.335] |

*\*In LIMORE, lenvatinib and regorafenib were scored in folds 1 and 2 (n = 33). Both belonged to the candidate anchor pool (A8) in fold 0 (n = 17), so that fold did not contribute query scores for these drugs, whereas sorafenib remained in the query panel across all three folds (n = 50). Provenance: Computed without refitting from stored held-out predictions (`scripts/run_h1v2_posthoc_tables.py`; archived file `tables/H1V2_HCC_TKI_PAIRED_95CI.tsv`).*

**Supplementary Table S10 | Post-hoc LICOB selection-weight sensitivity ($\lambda_{\text{sel}} = 0.06$ vs. primary $\lambda_{\text{sel}} = 0.12$; full Stage 1 + Stage 2 pipeline). All LICOB donor splits, outer $A8/Q8$ panels, search domains, seeds, and 2,000 paired donor cluster-bootstrap draws were held fixed while varying only $\lambda_{\text{sel}}$ across Stage 1 policy selection, Stage 2 hyperparameter tuning, and Family C early stopping (replay tolerance and boundary-audit details in Supplementary Methods S3). This change left Anchor-only unchanged across all three folds while shifting Dual selections in folds 0 and 1; bold values denote paired 95% CIs excluding zero.**

*Part A: Fold-by-fold Stage 1 policy, Stage 2 model family, and pan-cancer prior selections ($\lambda_{\text{sel}} = 0.12 \rightarrow \lambda_{\text{sel}} = 0.06$)*

| Fold | Modality | Policy (0.12 → 0.06) | Family | Changed? | Selected prior (α) at 0.12 → 0.06 | Fixed pan-EB feature at 0.12 → 0.06 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| LICOB-0 | Anchor-only | chemistry → chemistry | D → D | No | chem (0.25) → chem (0.25) | yes → yes |
| LICOB-0 | Dual | Sup.-Gr.-Dual → chemistry | C → B | **Yes** | none → none | no → yes |
| LICOB-1 | Anchor-only | logdet → logdet | D → D | No | pan (0.25) → pan (0.25) | yes → yes |
| LICOB-1 | Dual | logdet → logdet | A → D | **Yes** | pan (0) → pan (0.25) | no → yes |
| LICOB-2 | Anchor-only | chemistry → chemistry | A → A | No | none → none | no → no |
| LICOB-2 | Dual | chemistry → chemistry | A → A | No | none → none | no → no |

*Abbreviations: `Sup.-Gr.-Dual`, Supervised-Greedy-Dual policy; `stage:chem` and `stage:pan`, chemical-similarity and pan-cancer empirical-correlation priors selected at Family D stage 1 with mixing weight $\alpha = 0.25$; `pan (0.0)`, pan-cancer prior selected with $\alpha = 0.0$ (zero prior contribution); Bsimple selected B4 across all three LICOB folds.*

*Part B: Held-out LICOB performance (n = 38, Q = 68) and paired 95% CIs under $\lambda_{\text{sel}} = 0.12$ (primary) vs. $\lambda_{\text{sel}} = 0.06$ (sensitivity; columns ordered to match Main Table 1, Supplementary Table S2, and Supplementary Table S8)*

| Arm / Paired Contrast (*K* = 5 unless noted) | NDCG@5 [95% CI] | Per-Drug ρ [95% CI] | Interaction ρ [95% CI] | Precision@5 [95% CI] |
| :------------------------- | :-----------: | :-----------: | :-----------: | :-----------: |
| **Absolute metrics (marginal 95% CIs; B1 and Anchor-only identical across $\lambda_{\text{sel}} = 0.12$ and 0.06)** | | | | |
| B1 (RNA-only) | 0.8697 [0.8461, 0.8929] | 0.1170 [−0.0160, +0.2247] | 0.1852 [0.0840, 0.2793] | 0.4158 [0.3578, 0.4842] |
| Anchor-only *K* = 5 ($\lambda_{\text{sel}} = 0.12$ & 0.06) | 0.8771 [0.8537, 0.8977] | 0.3938 [0.3099, 0.4347] | 0.2651 [0.1848, 0.3279] | 0.4053 [0.3421, 0.4684] |
| Dual *K* = 0 ($\lambda_{\text{sel}} = 0.12$ primary) | 0.8739 [0.8515, 0.8960] | 0.1170 [−0.0137, +0.2247] | 0.1844 [0.0838, 0.2771] | 0.4263 [0.3684, 0.4895] |
| Dual *K* = 0 ($\lambda_{\text{sel}} = 0.06$ sensitivity) | 0.8760 [0.8514, 0.8991] | 0.0822 [−0.0487, +0.1963] | 0.1766 [0.0774, 0.2640] | 0.4368 [0.3737, 0.5105] |
| Dual *K* = 5 ($\lambda_{\text{sel}} = 0.12$ primary; 1.95 hits) | 0.8728 [0.8433, 0.8991] | 0.3974 [0.2967, 0.4557] | 0.2485 [0.1759, 0.3143] | 0.3895 [0.3263, 0.4579] |
| Dual *K* = 5 ($\lambda_{\text{sel}} = 0.06$ sensitivity; 2.13 hits) | 0.8747 [0.8492, 0.8974] | 0.3451 [0.2393, 0.4090] | 0.2640 [0.1797, 0.3359] | 0.4263 [0.3632, 0.4947] |
| **Paired contrasts within $\lambda_{\text{sel}} = 0.06$ sensitivity (Anchor-only contrasts identical to Table S8: vs. B1 Δρ = +0.2769 [+0.1473, +0.3918])** | | | | |
| Dual *K* = 5 minus B1 ($\lambda_{\text{sel}} = 0.06$) | +0.0051 [−0.0102, +0.0178] | **+0.2282 [+0.1282, +0.3218]** | **+0.0789 [+0.0061, +0.1480]** | +0.0105 [−0.0263, +0.0474] |
| Dual *K* = 5 minus matched Dual *K* = 0 ($\lambda_{\text{sel}} = 0.06$) | −0.0012 [−0.0136, +0.0094] | **+0.2630 [+0.1477, +0.3668]** | **+0.0874 [+0.0190, +0.1546]** | −0.0105 [−0.0474, +0.0263] |
| Dual *K* = 5 minus Anchor-only *K* = 5 ($\lambda_{\text{sel}} = 0.06$) | −0.0024 [−0.0164, +0.0114] | −0.0487 [−0.1034, +0.0103] | −0.0011 [−0.0548, +0.0561] | +0.0211 [−0.0158, +0.0579] |
| Dual *K* = 5 minus Bsimple B4 ($\lambda_{\text{sel}} = 0.06$) | **+0.0190 [+0.0019, +0.0390]** | +0.0150 [−0.0611, +0.0862] | +0.0326 [−0.0342, +0.0980] | +0.0316 [−0.0211, +0.0895] |
| Dual *K* = 5 minus N1-Dual ($\lambda_{\text{sel}} = 0.06$) | +0.0181 [−0.0007, +0.0384] | **+0.3742 [+0.2247, +0.4942]** | **+0.1626 [+0.0588, +0.2527]** | +0.0316 [−0.0053, +0.0684] |
| **Direct cross-$\lambda_{\text{sel}}$ paired differences ($\lambda_{\text{sel}} = 0.06$ minus primary $\lambda_{\text{sel}} = 0.12$; Anchor-only difference = 0.0000 on all metrics)** | | | | |
| Dual *K* = 5: $\lambda_{\text{sel}} = 0.06$ minus $0.12$ | +0.0019 [−0.0124, +0.0161] | −0.0523 [−0.1147, +0.0026] | +0.0155 [−0.0397, +0.0684] | **+0.0368 [+0.0053, +0.0684]** |
| Dual *K* = 0: $\lambda_{\text{sel}} = 0.06$ minus $0.12$ | +0.0021 [−0.0076, +0.0112] | −0.0349 [−0.0756, +0.0046] | −0.0078 [−0.0332, +0.0141] | +0.0105 [−0.0159, +0.0421] |
| (Dual *K* = 5 − *K* = 0): 0.06 − 0.12 | −0.0002 [−0.0166, +0.0188] | −0.0175 [−0.0840, +0.0356] | +0.0233 [−0.0330, +0.0737] | +0.0263 [−0.0053, +0.0579] |

*TKI stability check: For LICOB lenvatinib, the paired Dual (K = 5) minus B1 contrast was Δρ = +0.358 [+0.071, +0.620] (ρ = +0.680 [+0.358, +0.830]) under $\lambda_{\text{sel}} = 0.06$, compared with +0.348 [+0.035, +0.657] under primary $\lambda_{\text{sel}} = 0.12$. Under both selection weights, Anchor-only lenvatinib estimates were identical (ρ = +0.673). Provenance: `scripts/run_exact_r1a_pipeline.py` and `scripts/score_fast.py` (archived in `licob_rho006_exact_r1a/` and `tables/H1V2_LICOB_RHO006_*.tsv`; primary archived `h1_v2` outputs unchanged).*


**Supplementary Table S11 | Post-hoc comparison of Selected-5 with 20 fixed-seed Random-5 policies in the same outer candidate pool.** Sample counts are distinct lineages, including those shared across pan-cancer screens. Each of nine outer folds kept the eight candidate drugs, 60 complementary queries and original observation masks. Each policy fit Family A under the same grid, up to three boundary expansions, three inner splits and common eligibility (measured all eight candidates and at least 15 queries). The inner objective was NDCG@5 + 0.06 × per-drug ρ. Every seed from 2001 to 2020 drew five candidates without replacement. The reported Random-5 mean averages 20 policy scores. The seed SD, range and win counts describe policy-to-policy variation. The paired 95% CI averages seed metrics within each of 2,000 joint lineage bootstrap draws. Pan-cancer is the equal-weight mean of three screens. The inference applies to selection within the original eight-drug pool.

| Cohort (*n*), modality | Metric | Selected-5 | Random mean ± SD | Random range | Selected > seed | Selected − mean [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| Pan-cancer (938), Dual | Per-drug ρ | 0.5204 | 0.5142 ± 0.0040 | 0.5067–0.5198 | 20/20 | +0.0062 [+0.0022, +0.0100] |
| Pan-cancer (938), Dual | NDCG@5 | 0.9569 | 0.9558 ± 0.0006 | 0.9548–0.9566 | 20/20 | +0.0011 [+0.0004, +0.0018] |
| Pan-cancer (938), Anchor-only | Per-drug ρ | 0.4545 | 0.4305 ± 0.0046 | 0.4242–0.4392 | 20/20 | +0.0240 [+0.0189, +0.0295] |
| Pan-cancer (938), Anchor-only | NDCG@5 | 0.9514 | 0.9502 ± 0.0008 | 0.9489–0.9511 | 20/20 | +0.0011 [+0.0003, +0.0019] |
| CTRPv2 (622), Dual | Per-drug ρ | 0.6207 | 0.6085 ± 0.0071 | 0.5912–0.6187 | 20/20 | +0.0122 [+0.0081, +0.0160] |
| CTRPv2 (622), Dual | NDCG@5 | 0.9556 | 0.9547 ± 0.0007 | 0.9536–0.9557 | 19/20 | +0.0010 [−0.0000, +0.0020] |
| CTRPv2 (622), Anchor-only | Per-drug ρ | 0.5530 | 0.5344 ± 0.0115 | 0.5120–0.5547 | 19/20 | +0.0186 [+0.0118, +0.0255] |
| CTRPv2 (622), Anchor-only | NDCG@5 | 0.9492 | 0.9473 ± 0.0010 | 0.9453–0.9485 | 20/20 | +0.0019 [+0.0008, +0.0030] |
| GDSC2 (680), Dual | Per-drug ρ | 0.4522 | 0.4449 ± 0.0060 | 0.4364–0.4560 | 16/20 | +0.0073 [+0.0007, +0.0137] |
| GDSC2 (680), Dual | NDCG@5 | 0.9480 | 0.9472 ± 0.0010 | 0.9455–0.9491 | 17/20 | +0.0007 [−0.0005, +0.0019] |
| GDSC2 (680), Anchor-only | Per-drug ρ | 0.3703 | 0.3463 ± 0.0160 | 0.3137–0.3765 | 19/20 | +0.0239 [+0.0154, +0.0327] |
| GDSC2 (680), Anchor-only | NDCG@5 | 0.9431 | 0.9439 ± 0.0009 | 0.9427–0.9460 | 6/20 | −0.0008 [−0.0024, +0.0008] |
| PRISM20Q2 (430), Dual | Per-drug ρ | 0.4883 | 0.4892 ± 0.0062 | 0.4802–0.4996 | 10/20 | −0.0009 [−0.0102, +0.0077] |
| PRISM20Q2 (430), Dual | NDCG@5 | 0.9671 | 0.9654 ± 0.0013 | 0.9633–0.9672 | 19/20 | +0.0016 [+0.0000, +0.0032] |
| PRISM20Q2 (430), Anchor-only | Per-drug ρ | 0.4403 | 0.4107 ± 0.0085 | 0.3974–0.4251 | 20/20 | +0.0296 [+0.0187, +0.0404] |
| PRISM20Q2 (430), Anchor-only | NDCG@5 | 0.9619 | 0.9595 ± 0.0025 | 0.9556–0.9617 | 20/20 | +0.0024 [+0.0010, +0.0038] |

**Supplementary Table S12 | Post-hoc tuning of the RNA-only B1 ridge penalty.** The separable RNA × chemical structure kernel and conjugate-gradient solver were held fixed. During inner cross-validation, gene-wise RNA standardization and kernel normalization were refitted strictly inside each inner-training split (`scripts/run_v20_priority3_tuned_b1.py`); only final outer fits reused the signed outer-training serialized RNA kernel matrices (matching archived $\lambda = 4$ within $1.41 \times 10^{-7}$). The training-only grid was $\{0.25,0.5,1,2,4,8,16,32,64\}$. Inner selection used NDCG@5 + $\lambda_{\mathrm{sel}}$ × per-drug ρ on the original 60- or 68-query panel, using 0.12 in primary LICOB, 0.06 in the LICOB sensitivity, and 0.06 elsewhere. The tuned and fixed B1 used zero anchors. Forecasts for the matched Dual $K=0$, Dual $K=5$ and Anchor-only $K=5$ were drawn from the corresponding archived run. The companion TSV (`H1V2_TUNED_B1_PAIRED_95CI.tsv`) also reports these paired comparisons and interaction ρ. The calculation used 2,000 paired lineage/donor resamples and the primary aggregation rule. Selected penalties are shown in fold order.

| Cohort (*n*) | Ridge by fold | Tuned − fixed B1 Δρ | Dual − tuned Δρ | Dual − tuned ΔNDCG@5 | Dual − tuned ΔPrecision@5 |
| --- | --- | --- | --- | --- | --- |
| Pan-cancer (938) | See screens | +0.0118 [+0.0070, +0.0164] | +0.1569 [+0.1413, +0.1730] | +0.0035 [+0.0023, +0.0047] | +0.0057 [+0.0005, +0.0104] |
| CTRPv2 (622) | 0.5 / 0.5 / 1 | +0.0108 [+0.0044, +0.0171] | +0.1442 [+0.1228, +0.1685] | +0.0022 [+0.0003, +0.0044] | +0.0084 [+0.0003, +0.0161] |
| GDSC2 (680) | 1 / 1 / 1 | +0.0258 [+0.0184, +0.0330] | +0.1257 [+0.1059, +0.1438] | +0.0041 [+0.0022, +0.0062] | −0.0044 [−0.0120, +0.0034] |
| PRISM20Q2 (430) | 0.25 / 0.5 / 0.5 | −0.0013 [−0.0118, +0.0087] | +0.2009 [+0.1642, +0.2376] | +0.0042 [+0.0018, +0.0066] | +0.0130 [+0.0020, +0.0234] |
| LIMORE (50) | 0.25 / 2 / 16 | −0.0068 [−0.0387, +0.0233] | +0.0719 [+0.0190, +0.1257] | +0.0055 [−0.0109, +0.0222] | +0.0040 [−0.0440, +0.0520] |
| LICOB (38) | 16 / 1 / 4 | −0.0125 [−0.0379, +0.0145] | +0.2930 [+0.1647, +0.4146] | +0.0038 [−0.0172, +0.0238] | −0.0316 [−0.0789, +0.0158] |
| LICOB (38), 0.06 sensitivity | 16 / 4 / 4 | −0.0195 [−0.0368, −0.0013] | +0.2477 [+0.1413, +0.3438] | +0.0040 [−0.0115, +0.0169] | +0.0053 [−0.0368, +0.0474] |

**Supplementary Table S13 | Exploratory selective ranking and covariate audits.** All tables below use the archived $K=5$ Dual and zero-anchor B1 forecasts. These post-hoc analyses supplement the primary benchmarks; the original raw-curve shortlist criteria remain unchanged. The paired 95% CIs use the benchmark's 2,000 lineage/donor draws. The displayed exploratory comparisons are unadjusted for multiple testing.

*Part A. Relative in vitro response ranking (Dual minus B1).* We standardized held-out outcomes and predictions with each drug's outer-training mean and SD, with the same scale floor as in the main pipeline. The original retrieval function uses nonnegative linear rank relevance, average ranks for ties, the observed-query mask and resampled-sample weighting. Top-20% classification labels held-out observations at or above the drug-specific training 80th percentile. AUROC and tie-aware average precision (AUPRC) average drug-folds with both classes. The table gives positive/negative pairs and prevalence among those evaluable drug-folds. The source table also includes all observed counts.

| Cohort (*n*) | Evaluable drug-folds | Positive/negative pairs | Positive % | Δz-NDCG@5 | Δz-Precision@5 | ΔAUROC | ΔAUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pan-cancer (938) | 540/540 | 20097/78963 | 20.3% | +0.0165 [+0.0091, +0.0239] | −0.0033 [−0.0123, +0.0063] | +0.0676 [+0.0601, +0.0756] | +0.0885 [+0.0760, +0.0972] |
| CTRPv2 (622) | 180/180 | 7179/29265 | 19.7% | +0.0432 [+0.0340, +0.0519] | +0.0315 [+0.0179, +0.0449] | +0.0540 [+0.0444, +0.0644] | +0.0922 [+0.0699, +0.1094] |
| GDSC2 (680) | 180/180 | 7767/31200 | 19.9% | −0.0038 [−0.0152, +0.0077] | −0.0144 [−0.0287, −0.0006] | +0.0607 [+0.0505, +0.0709] | +0.0702 [+0.0566, +0.0814] |
| PRISM20Q2 (430) | 180/180 | 5151/18498 | 21.8% | +0.0101 [−0.0057, +0.0257] | −0.0270 [−0.0463, −0.0074] | +0.0882 [+0.0707, +0.1072] | +0.1032 [+0.0781, +0.1231] |
| LIMORE (50) | 166/180 | 639/2135 | 23.0% | +0.0457 [+0.0019, +0.0901] | +0.0160 [−0.0200, +0.0560] | +0.0087 [−0.0306, +0.0478] | +0.0314 [−0.0257, +0.0920] |
| LICOB (38) | 189/204 | 601/1794 | 25.1% | +0.0490 [−0.0094, +0.1104] | +0.0526 [−0.0105, +0.1158] | +0.1295 [+0.0595, +0.2097] | +0.1663 [+0.0589, +0.2224] |

*Part B. Shared source target annotations of each query relative to the actual five Dual anchors per outer fold.* Shared requires at least one common target token. Disjoint annotated indicates tokens on the query and zero overlap with anchor tokens. Unannotated queries lack target tokens. Multiple target tokens per drug-fold are counted in parentheses. The counts describe source annotations. Correlations use the original five-observation minimum per drug-fold. B2 uses the locked order. Empty strata are N/E.

| Cohort | Target stratum | Drug-folds (multi-target) | Independent groups | Dual − B1 Δρ | Dual − B2 Δρ |
| --- | --- | --- | --- | --- | --- |
| Pan-cancer | Shared target | 57 (41) | 833 | +0.2413 [+0.2132, +0.2677] | +0.0606 [+0.0433, +0.0778] |
| Pan-cancer | Disjoint annotated | 425 (189) | 938 | +0.1639 [+0.1465, +0.1814] | +0.0482 [+0.0383, +0.0579] |
| Pan-cancer | Unannotated | 58 (0) | 876 | +0.1179 [+0.1010, +0.1351] | +0.0607 [+0.0496, +0.0716] |
| CTRPv2 | Shared target | 0 (0) | 0 | N/E | N/E |
| CTRPv2 | Disjoint annotated | 149 (59) | 622 | +0.1532 [+0.1295, +0.1800] | +0.0491 [+0.0375, +0.0600] |
| CTRPv2 | Unannotated | 31 (0) | 622 | +0.1630 [+0.1375, +0.1899] | +0.0779 [+0.0621, +0.0931] |
| GDSC2 | Shared target | 19 (8) | 680 | +0.2260 [+0.1898, +0.2620] | +0.0623 [+0.0361, +0.0886] |
| GDSC2 | Disjoint annotated | 134 (51) | 680 | +0.1532 [+0.1316, +0.1731] | +0.0814 [+0.0602, +0.1021] |
| GDSC2 | Unannotated | 27 (0) | 680 | +0.0728 [+0.0530, +0.0932] | +0.0436 [+0.0270, +0.0603] |
| PRISM20Q2 | Shared target | 38 (33) | 430 | +0.2566 [+0.2164, +0.2959] | +0.0589 [+0.0373, +0.0811] |
| PRISM20Q2 | Disjoint annotated | 142 (79) | 430 | +0.1852 [+0.1455, +0.2252] | +0.0142 [−0.0025, +0.0314] |
| PRISM20Q2 | Unannotated | 0 (0) | 0 | N/E | N/E |
| LIMORE | Shared target | 12 (4) | 50 | +0.0765 [−0.0705, +0.2134] | +0.0059 [−0.1171, +0.1260] |
| LIMORE | Disjoint annotated | 123 (22) | 50 | +0.0486 [−0.0054, +0.1049] | −0.0170 [−0.0939, +0.0531] |
| LIMORE | Unannotated | 45 (0) | 50 | +0.1010 [+0.0365, +0.1649] | +0.0272 [−0.0453, +0.1030] |
| LICOB | Shared target | 64 (48) | 38 | +0.2843 [+0.1140, +0.4382] | +0.1358 [+0.0033, +0.2738] |
| LICOB | Disjoint annotated | 117 (37) | 38 | +0.2656 [+0.1356, +0.3895] | +0.0604 [−0.0197, +0.1523] |
| LICOB | Unannotated | 23 (0) | 38 | +0.3486 [+0.1155, +0.5667] | +0.0587 [−0.0840, +0.2101] |

*Part C. Growth and expression covariates (Dual minus B1, per-drug ρ).* DepMap 25Q3 and the CTRPv2, GDSC2, PRISM20Q2, and LICOB metadata lacked a common doubling-time field (`H1V2_DOUBLING_TIME_AVAILABILITY.tsv`). LIMORE's descriptive source table (`LIMORE-CancerCell-2019-TableS1.xlsx`) supplied measured doubling time for 57 of 81 models, matching 27 of the 50 held-out lineages (`H1V2_LIMORE_DOUBLING_TIME_SUPPORT.tsv`; source lists line-specific culture conditions not harmonized to the response assay). Covariates were $\log_2(\text{doubling time in hours})$, *ABCB1* within-profile rank expression, and an author-defined 20-gene RNA proliferation proxy implemented in `scripts/run_v20_priority45_selective_moa.py` using canonical cell-cycle/proliferation markers (*MKI67, TOP2A, PCNA, CDK1, CCNB1, CCNB2, BUB1, BUB1B, AURKA, AURKB, BIRC5, MCM2, MCM6, TYMS, RRM2, UBE2C, CDC20, NUSAP1, TPX2*, and *KIF11*). Within each outer fold, each of the 20 rank-normalized genes was standardized using its outer-training mean and SD (floored at 0.05) and averaged equally across the 20 genes. For each outer fold and query drug $d$, ordinary least-squares slope $\hat{\beta}_d$ of outer-training response $y_{\text{train},\cdot d}$ on outer-training covariate $c_{\text{train}}$ was fitted across finite pairs whenever $\ge 5$ finite pairs were present and $\sum_j (c_j - \bar{c}_{\text{train}})^2 > 10^{-12}$, setting $\hat{\beta}_d = 0$ otherwise (insufficient training support or constant covariate). Held-out adjustment subtracted the same common training-fitted linear shift $\Delta_{id} = (c_i - \bar{c}_{\text{train}})\,\hat{\beta}_d$ from both held-out observations ($y^{\text{adj}}_{id} = y_{id} - \Delta_{id}$) and held-out predictions ($\hat{y}^{\text{adj}}_{id} = \hat{y}_{id} - \Delta_{id}$), rather than fitting separate residual regressions. Held-out samples lacking the covariate were excluded before scoring so unadjusted and adjusted $\Delta\rho$ were paired on the exact same held-out subset and restricted 2,000 bootstrap draws (*n* matched in column 1). Per-drug Spearman correlations used the primary valid-drug rules (`vc_build/v0plus_score.py` and `nextgen_h1_anchor/metrics.py`): drug-folds with fewer than 5 finite pairs or constant observed responses ($\sum (r_{\text{obs}} - \bar{r}_{\text{obs}})^2 \le 10^{-16}$) were omitted, whereas nonconstant observed drugs with constant predictions ($\sqrt{s_{\text{obs}} s_{\text{pred}}} \le 10^{-16}$) received correlation 0. The RNA score is an indirect proliferation proxy rather than a measured growth rate, and all covariate adjustments remain exploratory rather than mechanistic confirmation.

| Cohort (*n* matched) | Covariate | Unadjusted Δρ | Adjusted Δρ | Change in Δρ |
| --- | --- | --- | --- | --- |
| Pan-cancer (938) | RNA proliferation | +0.1687 [+0.1516, +0.1857] | +0.1679 [+0.1514, +0.1844] | −0.0007 [−0.0034, +0.0017] |
| Pan-cancer (938) | ABCB1 | +0.1687 [+0.1516, +0.1857] | +0.1678 [+0.1513, +0.1845] | −0.0009 [−0.0028, +0.0011] |
| CTRPv2 (622) | RNA proliferation | +0.1550 [+0.1321, +0.1812] | +0.1562 [+0.1321, +0.1829] | +0.0011 [−0.0041, +0.0062] |
| CTRPv2 (622) | ABCB1 | +0.1550 [+0.1321, +0.1812] | +0.1524 [+0.1296, +0.1777] | −0.0027 [−0.0049, −0.0005] |
| GDSC2 (680) | RNA proliferation | +0.1515 [+0.1312, +0.1708] | +0.1503 [+0.1299, +0.1696] | −0.0012 [−0.0040, +0.0017] |
| GDSC2 (680) | ABCB1 | +0.1515 [+0.1312, +0.1708] | +0.1498 [+0.1302, +0.1687] | −0.0018 [−0.0039, +0.0006] |
| PRISM20Q2 (430) | RNA proliferation | +0.1995 [+0.1621, +0.2385] | +0.1973 [+0.1601, +0.2358] | −0.0022 [−0.0060, +0.0012] |
| PRISM20Q2 (430) | ABCB1 | +0.1995 [+0.1621, +0.2385] | +0.2013 [+0.1639, +0.2396] | +0.0017 [−0.0025, +0.0062] |
| LIMORE (50) | RNA proliferation | +0.0650 [+0.0142, +0.1176] | +0.0762 [+0.0250, +0.1286] | +0.0111 [−0.0213, +0.0395] |
| LIMORE (50) | ABCB1 | +0.0650 [+0.0142, +0.1176] | +0.0733 [+0.0279, +0.1218] | +0.0083 [−0.0237, +0.0385] |
| LIMORE (27) | LIMORE doubling time | +0.0668 [−0.0007, +0.1447] | +0.1220 [+0.0354, +0.2094] | +0.0551 [−0.0320, +0.1347] |
| LICOB (38) | RNA proliferation | +0.2805 [+0.1550, +0.4037] | +0.2742 [+0.1575, +0.3836] | −0.0062 [−0.0634, +0.0509] |
| LICOB (38) | ABCB1 | +0.2805 [+0.1550, +0.4037] | +0.2391 [+0.1311, +0.3450] | −0.0414 [−0.1066, +0.0191] |

**Supplementary Table S14 | Post-hoc paired sensitivity contrasts: matched-anchor global shift controls (B2/B3) and LIMORE nested versus fixed model families.** All contrasts evaluate stored held-out predictions at *K* = 5 on identical observed-query masks (*Q* = 60 in pan-cancer and LIMORE; *Q* = 68 in LICOB) using the primary fold aggregation and 2,000 paired lineage or donor cluster-bootstrap draws (full nine-metric outputs archived in `tables/H1V2_B2_MATCHED_ORDER_AUDIT.tsv` and `tables/H1V2_LIMORE_NESTED_VS_FIXED_PAIRED.tsv`; display Source Data in `tables/source_data/Supplementary_Table_S14_part1.tsv` and `Supplementary_Table_S14_part2.tsv`). Bold values denote paired 95% CIs excluding zero.

*Part A. Locked (Anchor-only five-anchor order) versus matched (Dual five-anchor order) B2 and B3 paired contrasts (Dual K = 5 minus control).* In locked runs, B2 and B3 used the Anchor-only five-anchor order (`overlap_k5` reports how many of five anchors matched Dual in folds 0, 1, and 2: mismatches occurred in 3/9 pan-cancer folds [GDSC2-0, PRISM20Q2-1, PRISM20Q2-2] and 2/6 HCC folds [LIMORE-2, LICOB-0]). Matched controls evaluated the frozen B2/B3 anchor-free base on Dual's exact five anchors per fold. Because B2 and B3 preserve their selected base's within-sample drug ranking, ΔNDCG@5 and ΔPrecision@5 are identical between locked and matched orders (ΔPrecision@5 matches Main Table 1 and Supplementary Tables S2 and S8).

| Cohort (*n*; *Q*) | Dual ∩ Anchor (by fold) | Comparator (*K* = 5) | ΔNDCG@5 [95% CI] | ΔPer-Drug ρ [95% CI] | ΔInteraction ρ [95% CI] |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Pan-cancer (938; 60) | 6/9 folds 5/5 | B2 (locked Anchor) | **+0.0052 [+0.0039, +0.0066]** | **+0.0503 [+0.0411, +0.0596]** | **+0.0773 [+0.0687, +0.0859]** |
| Pan-cancer (938; 60) | 6/9 folds 5/5 | B2 (matched Dual) | **+0.0052 [+0.0039, +0.0066]** | **+0.0540 [+0.0452, +0.0631]** | **+0.0773 [+0.0687, +0.0859]** |
| Pan-cancer (938; 60) | 6/9 folds 5/5 | B3 (locked Anchor) | **+0.0052 [+0.0039, +0.0066]** | **+0.0660 [+0.0567, +0.0747]** | **+0.0866 [+0.0780, +0.0958]** |
| Pan-cancer (938; 60) | 6/9 folds 5/5 | B3 (matched Dual) | **+0.0052 [+0.0039, +0.0066]** | **+0.0634 [+0.0547, +0.0709]** | **+0.0839 [+0.0754, +0.0928]** |
| CTRPv2 (622; 60) | 5/5, 5/5, 5/5 | B2 (locked = matched) | **+0.0052 [+0.0028, +0.0078]** | **+0.0541 [+0.0425, +0.0648]** | **+0.0830 [+0.0692, +0.0982]** |
| CTRPv2 (622; 60) | 5/5, 5/5, 5/5 | B3 (locked = matched) | **+0.0052 [+0.0028, +0.0078]** | **+0.0630 [+0.0536, +0.0722]** | **+0.1287 [+0.1131, +0.1451]** |
| GDSC2 (680; 60) | 4/5, 5/5, 5/5 | B2 (locked Anchor) | **+0.0044 [+0.0027, +0.0062]** | **+0.0738 [+0.0547, +0.0922]** | **+0.0751 [+0.0623, +0.0882]** |
| GDSC2 (680; 60) | 4/5, 5/5, 5/5 | B2 (matched Dual) | **+0.0044 [+0.0027, +0.0062]** | **+0.0742 [+0.0544, +0.0935]** | **+0.0751 [+0.0623, +0.0882]** |
| GDSC2 (680; 60) | 4/5, 5/5, 5/5 | B3 (locked Anchor) | **+0.0044 [+0.0027, +0.0062]** | **+0.0425 [+0.0283, +0.0571]** | **+0.0497 [+0.0381, +0.0617]** |
| GDSC2 (680; 60) | 4/5, 5/5, 5/5 | B3 (matched Dual) | **+0.0044 [+0.0027, +0.0062]** | **+0.0411 [+0.0271, +0.0549]** | **+0.0490 [+0.0377, +0.0609]** |
| PRISM20Q2 (430; 60) | 5/5, 4/5, 3/5 | B2 (locked Anchor) | **+0.0061 [+0.0035, +0.0086]** | **+0.0229 [+0.0075, +0.0387]** | **+0.0737 [+0.0585, +0.0894]** |
| PRISM20Q2 (430; 60) | 5/5, 4/5, 3/5 | B2 (matched Dual) | **+0.0061 [+0.0035, +0.0086]** | **+0.0338 [+0.0197, +0.0482]** | **+0.0737 [+0.0585, +0.0894]** |
| PRISM20Q2 (430; 60) | 5/5, 4/5, 3/5 | B3 (locked Anchor) | **+0.0061 [+0.0035, +0.0086]** | **+0.0924 [+0.0717, +0.1122]** | **+0.0814 [+0.0646, +0.0989]** |
| PRISM20Q2 (430; 60) | 5/5, 4/5, 3/5 | B3 (matched Dual) | **+0.0061 [+0.0035, +0.0086]** | **+0.0861 [+0.0679, +0.1033]** | **+0.0741 [+0.0574, +0.0914]** |
| LIMORE (50; 60) | 5/5, 5/5, 3/5 | B2 (locked Anchor) | +0.0102 [−0.0051, +0.0256] | −0.0043 [−0.0731, +0.0569] | **+0.1791 [+0.1027, +0.2482]** |
| LIMORE (50; 60) | 5/5, 5/5, 3/5 | B2 (matched Dual) | +0.0102 [−0.0051, +0.0256] | −0.0080 [−0.0757, +0.0535] | **+0.1791 [+0.1027, +0.2482]** |
| LIMORE (50; 60) | 5/5, 5/5, 3/5 | B3 (locked Anchor) | +0.0102 [−0.0051, +0.0256] | +0.0157 [−0.0506, +0.0732] | **+0.1188 [+0.0400, +0.2113]** |
| LIMORE (50; 60) | 5/5, 5/5, 3/5 | B3 (matched Dual) | +0.0102 [−0.0051, +0.0256] | +0.0221 [−0.0426, +0.0806] | **+0.1173 [+0.0290, +0.2149]** |
| LICOB (38; 68) | 3/5, 5/5, 5/5 | B2 (locked Anchor) | +0.0006 [−0.0231, +0.0203] | +0.0780 [−0.0037, +0.1686] | **+0.1322 [+0.0548, +0.2143]** |
| LICOB (38; 68) | 3/5, 5/5, 5/5 | B2 (matched Dual) | +0.0006 [−0.0231, +0.0203] | +0.0694 [−0.0113, +0.1618] | **+0.1322 [+0.0548, +0.2143]** |
| LICOB (38; 68) | 3/5, 5/5, 5/5 | B3 (locked Anchor) | +0.0006 [−0.0231, +0.0203] | +0.0587 [−0.0184, +0.1387] | +0.0390 [−0.0468, +0.1299] |
| LICOB (38; 68) | 3/5, 5/5, 5/5 | B3 (matched Dual) | +0.0006 [−0.0231, +0.0203] | +0.0408 [−0.0347, +0.1227] | +0.0392 [−0.0451, +0.1303] |

*Part B. LIMORE nested Dual versus fixed model families on the same 50 held-out lines (Q = 60, K = 5; identical Dual five-anchor set per fold).* Nested Dual selected Family C in fold 0 (*n* = 17), Family D in fold 1 (*n* = 17), and Family A in fold 2 (*n* = 16). For reference across HCC folds 0 / 1 / 2, selected model families were LIMORE Anchor-only B / D / C, LIMORE Dual C / D / A, LICOB Anchor-only D / D / A, LICOB primary Dual ($\lambda_{\text{sel}} = 0.12$) C / A / A, and LICOB sensitivity Dual ($\lambda_{\text{sel}} = 0.06$) B / D / A (`H1V2_HCC_PRIOR_PATHWAY_AUDIT.tsv`).

| Paired Contrast (LIMORE, *n* = 50, *Q* = 60, *K* = 5) | ΔNDCG@5 [95% CI] | ΔPer-Drug ρ [95% CI] | ΔInteraction ρ [95% CI] | ΔPrecision@5 [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Nested Dual minus Fixed Family A | **−0.0062 [−0.0125, −0.0011]** | **−0.0395 [−0.0847, −0.0071]** | −0.0159 [−0.0657, +0.0182] | −0.0160 [−0.0400, +0.0080] |
| Nested Dual minus Fixed Family B | −0.0012 [−0.0128, +0.0108] | −0.0280 [−0.0850, +0.0222] | −0.0219 [−0.0766, +0.0247] | −0.0120 [−0.0480, +0.0240] |
| Nested Dual minus Fixed Family C | +0.0045 [−0.0079, +0.0175] | +0.0079 [−0.0161, +0.0351] | +0.0359 [−0.0020, +0.0704] | +0.0040 [−0.0280, +0.0360] |
| Nested Dual minus Fixed Family D | +0.0017 [−0.0067, +0.0105] | **−0.0394 [−0.0849, −0.0057]** | −0.0185 [−0.0646, +0.0137] | +0.0040 [−0.0200, +0.0280] |
