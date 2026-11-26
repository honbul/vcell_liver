# Paper B v6 additional experiments

Both archived replay gates passed at a maximum absolute error of **0.0**. All new policy selections and forecast fits were completed before their outer outcomes were opened. All reported intervals use 2,000 paired draws conditional on the fixed evaluation panels. H3-v2 intervals also condition on the three fitted seeds.

## EXP-01 · Double-cold Hier-MTK

The REF-EXCLUDED reference support contains 139,353 rows and 699 LINCS-observed drugs. The three outer folds jointly cover 980 Cellosaurus families with zero fitting–query overlap on families, scaffold blocks, parent drugs and exact cell IDs.

| Policy | Inference | Δρ vs ChemTarget [95% CI] | Δρ vs Pooled-Tuned [95% CI] | E3 gate |
|---|---|---:|---:|---|
| E3-Fixed-HierMTK | Hier-MTK (Known) | +0.0275 [+0.0137, +0.0424] | +0.0188 [+0.0056, +0.0328] | GO-DOUBLE-COLD |
| E3-Fixed-HierMTK | Hier-MTK (Shared) | +0.0221 [+0.0121, +0.0312] | +0.0134 [+0.0049, +0.0216] | GO-DOUBLE-COLD |
| E3-Nested-HierMTK | Hier-MTK (Known) | +0.0286 [+0.0148, +0.0433] | +0.0180 [+0.0048, +0.0315] | GO-DOUBLE-COLD |
| E3-Nested-HierMTK | Hier-MTK (Shared) | +0.0217 [+0.0115, +0.0312] | +0.0111 [+0.0026, +0.0193] | GO-DOUBLE-COLD |

Nested Known minus Shared was +0.0069 [-0.0045, +0.0187]. Nested Known REF-EXCLUDED minus REF-INCLUDED was -0.0019 [-0.0041, -0.0000] on the same observed support. The fixed policy used the sealed full-source E5 geometry and intercept. Nested policies compared the archived v1 and v2 chemical bases on E3 inner splits. Mask and permutation controls shared each policy's locked operating point and anchor rule. Unobserved rows reuse the verified frozen ChemTarget forecasts exactly.

## EXP-02 · Held/core68 evaluator sensitivity

The comparison used all nine frozen splits, 45,428 rows and 36 observed parents. Native metrics used min–max NDCG@5 and within-drug interaction ranks. Core68 used rank-gain NDCG@5 and pooled orthogonal-residual ranks.

| Selected Nonlinear − Split Kernel | Core68 [95% CI] | Native [95% CI] | Native excluding crossing rows [95% CI] |
|---|---:|---:|---:|
| spearman | -0.0140 [-0.0224, -0.0059] | -0.0143 [-0.0213, -0.0077] | -0.0140 [-0.0208, -0.0076] |
| interaction_spearman | -0.0186 [-0.0251, -0.0123] | -0.0141 [-0.0216, -0.0069] | -0.0138 [-0.0214, -0.0066] |
| ndcg_at_5 | -0.0068 [-0.0091, -0.0046] | -0.0051 [-0.0077, -0.0025] | -0.0048 [-0.0072, -0.0022] |

The 980-family exclusion retained 44,760 rows after removing 668 (1.47%). The 980-family/991-lineage Native macro NDCG@5 CI width ratio was 1.028. Across 144 paired retrieval comparisons, 141 retained their interval sign category. The corresponding clamp results use a 1e-9 residual threshold.

## EXP-03 · CrossScreen symmetry and unexposed base

| Matched held-out macro contrast | Observed Δρ [95% CI] | Observed Δinteraction ρ [95% CI] | All ΔNDCG@5 [95% CI] |
|---|---:|---:|---:|
| ChemTarget+Int − ChemTarget | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0092 [+0.0063, +0.0121] |
| ChemTarget+Int − Hier-MTK | -0.0376 [-0.0446, -0.0303] | -0.0803 [-0.0979, -0.0628] | -0.0158 [-0.0206, -0.0111] |
| Hier-MTK (unexposed v1 base) − Hier-MTK | -0.0013 [-0.0026, +0.0000] | -0.0036 [-0.0059, -0.0014] | +0.0060 [+0.0040, +0.0079] |
| Hier-MTK (unexposed v1 base) − ChemTarget+Int | +0.0363 [+0.0292, +0.0434] | +0.0767 [+0.0598, +0.0939] | +0.0218 [+0.0176, +0.0262] |
| Hier-MTK (unexposed v1 base) − LOSO-Pooled | +0.0123 [+0.0088, +0.0160] | -0.0030 [-0.0086, +0.0026] | -0.0078 [-0.0104, -0.0052] |
| Minimax-Base (unexposed v1 base, pooled anchor) − Minimax-Base | -0.0006 [-0.0021, +0.0009] | -0.0022 [-0.0049, +0.0005] | -0.0058 [-0.0086, -0.0030] |
| Minimax-Base (unexposed v1 base, LOSO anchor) − Minimax-Base | -0.0006 [-0.0021, +0.0009] | -0.0022 [-0.0049, +0.0005] | +0.0056 [+0.0029, +0.0084] |

The two training screens alone supplied the chemistry and unexposed-kernel inner selections. The pooled-anchor Minimax sensitivity preserves the original 16-candidate anchor contract. The LOSO Minimax sensitivity uses the requested 18-candidate grid. Held-screen results stratify LINCS support. The original numeric dependencies reproduced all three C1 forwards exactly under the commissioned interpreter. The archived E5 discovery and GO decision remain recorded under their original contract.

## EXP-04 · H3-v2 drug component repair

The repair reduced the synthetic reconstruction error from 1.228571 to 1.19e-07. The worst error on eight real training masks was 9.61e-07. Non-parts model initialization, predictions, objective and gradients matched bit for bit.
All 132 Tier 1 and 81 Tier 2 trials were rerun. Winners changed in 3/4 Tier 1 arms and 0/27 Tier 2 arms. Split champion changes were 0/15.

| Held/core68 Selected Nonlinear − Split Kernel | Archived [95% CI] | Repaired [95% CI] | Paired Repaired − Archived [95% CI] |
|---|---:|---:|---:|
| Core68 spearman | -0.0140 [-0.0224, -0.0059] | -0.0140 [-0.0224, -0.0059] | +0.0000 [+0.0000, +0.0000] |
| Core68 interaction_spearman | -0.0186 [-0.0251, -0.0123] | -0.0186 [-0.0251, -0.0123] | +0.0000 [+0.0000, +0.0000] |
| Core68 ndcg_at_5 | -0.0068 [-0.0091, -0.0046] | -0.0068 [-0.0091, -0.0046] | +0.0000 [+0.0000, +0.0000] |
| Native spearman | -0.0143 [-0.0213, -0.0077] | -0.0143 [-0.0213, -0.0077] | +0.0000 [+0.0000, +0.0000] |
| Native interaction_spearman | -0.0141 [-0.0216, -0.0069] | -0.0141 [-0.0216, -0.0069] | +0.0000 [+0.0000, +0.0000] |
| Native ndcg_at_5 | -0.0051 [-0.0077, -0.0025] | -0.0051 [-0.0077, -0.0025] | +0.0000 [+0.0000, +0.0000] |

| Held/core68 macro | Core68 repaired − archived Δρ [95% CI] | Native repaired − archived Δρ [95% CI] | Core68 repaired − archived ΔNDCG [95% CI] | Native repaired − archived ΔNDCG [95% CI] |
|---|---:|---:|---:|---:|
| FiLM | +0.0007 [-0.0020, +0.0035] | +0.0010 [-0.0011, +0.0028] | +0.0004 [-0.0004, +0.0012] | +0.0012 [+0.0001, +0.0023] |
| GNN | +0.0021 [-0.0004, +0.0046] | +0.0022 [+0.0002, +0.0045] | -0.0000 [-0.0010, +0.0009] | -0.0012 [-0.0023, +0.0001] |

Tier 2 preserved every Drug-Cold and Cell-Cold operating point.

## Paper B v5 claim updates

- Replace the Hier-MTK untested statement with the E3 finding. E3-Fixed-HierMTK Hier-MTK (Known), E3-Fixed-HierMTK Hier-MTK (Shared), E3-Nested-HierMTK Hier-MTK (Known), E3-Nested-HierMTK Hier-MTK (Shared) met all E3 advancement criteria.
- Fill the two CrossScreen ChemTarget+Int cells. The CrossScreen personalization–retrieval trade-off against LOSO-Pooled is supported under the screen-unexposed base.
- Keep the Held/core68 macro conclusion. Selected Nonlinear remained below Split Kernel on all three metrics under both evaluators after repair. Update the methods and search-budget language to reflect the completed counterfactual retraining.
- Retain the factorial E1 potency attribution and the retrospective external transfer findings. These experiments address the double-cold, CrossScreen and Held/core68 boundaries.

The original archives and registered decisions were preserved. The TSVs contain per-screen and per-fold outcomes, both Native clustering schemes, model seed dispersion, and the full before–after selection ledger.
