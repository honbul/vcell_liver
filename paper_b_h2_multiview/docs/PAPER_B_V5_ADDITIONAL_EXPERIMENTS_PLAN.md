# Paper B (v5 → v6) Additional Validation Experiments Specification & Execution Plan

- **Target Manuscript:** *Separating potency from personalization in perturbation-assisted cancer drug response prediction* (Paper B v5, *Nature Communications* submission preparation)
- **Repository:** `https://github.com/honbul/vcell_liver`
- **Created:** 2026-11-26 (KST)
- **Archived Experiment Snapshots (READ-ONLY — NEVER OVERWRITE):**
  - `followup_h2_e1e3`: branch `research/followup-h2-e1e3` @ `9d66366` → G1 `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/`
  - `followup_h2_e4_loso`: branch `research/followup-h2-e4-loso` @ `7c4ddc2` → G1 `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e4_loso/`
  - `followup_h2_e5_upgrade`: branch `research/followup-h2-e5-upgrade` @ `1287c0b` → G1 `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e5_upgrade/`
  - `nextgen_h3_v2`: branch `research/nextgen-h3-v2` @ `c442821` → G1 `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h3_v2/`
  - `paper_b_h2_posthoc` (closing audits & manuscript): G1 `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/` (local mirror `/home/gsun/work/vc_liver/paper_b_h2_multiview/`)
- **Runtime Environment (G1):** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_5track/runtime/bin/python`
- **Dedicated Isolated Output Root (NEW):** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261126/paper_b_v5_rebuttal/`
- **Dedicated New Git Branch / Worktree (NEW):** Create a clean branch `research/paper-b-v5-rebuttal-experiments` (do **NOT** dirty or rewrite commits on any existing frozen experiment worktree!).

---

## 0. Executive Summary & Hard Guardrails

Peer-review critique of Paper B v4/v5 identified **four concrete experimental gaps** that could trigger Major Revision if left open. All four can be closed cleanly in **~2–3 hours total wall-clock** using existing G1 CPU nodes (`cpu`, `cpu-c3`) and idle A40 GPUs (`gpu` partition: `gpu:a40:8` idle, `gpu:a100:8` mix):

| ID | Priority | Experiment | Compute | Est. Wall-Clock | Paper B v6 Target |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **EXP-01** | **P0** | Evaluate `Hier-MTK` (`H2-v3-Combined` / `P3B-HierarchicalMTK`) under **E3 Double-Cold (`REF-EXCLUDED`)** | CPU SLURM | ~30–60 min | Main Table 4, Fig. 4a, Results 2.5 |
| **EXP-02** | **P0** | Re-score frozen **`Held/core68`** forecasts under the **Native evaluator** (zero retraining) | CPU Python | < 2 min | Supplementary Table S8, Methods 4.5 |
| **EXP-03** | **P1** | **CrossScreen `ChemTarget+Int`** symmetry + **End-to-End Nested LOSO (`v1_base` / unexposed)** sensitivity | CPU SLURM | ~10–15 min | Main Table 2, Fig. S1c, SI Table S7 |
| **EXP-04** | **P1** | Fix **`parts=True` (`component_targets`)** drug-effect omission bug & retrain affected **`H3-v2`** arms | GPU (`a40`) | ~1–1.5 hr (Tier 1) / ~2 hr (Tier 2) | Results 2.4, Table 3 footnote, SI Table S4 |

### Mandatory Non-Destructive & Scientific Integrity Guardrails

1. **Zero Overwrite of Frozen Archives:** Never modify, delete, or overwrite files in `h2_e1e3/`, `h2_e4_loso/`, `h2_e5_upgrade/`, `nextgen_v2/h3_v2/`, or `paper_b_h2_posthoc/tables/`. Write all new intermediates, forecasts, logs, and receipts strictly under `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261126/paper_b_v5_rebuttal/`.
2. **Zero Outer-Split Leakage:** Every new inner selection (`EXP-01`, `EXP-03`, `EXP-04`) must enforce `outer_query_outcomes_loaded == 0` / `external_cohort_access == 0` with JSON receipts and SHA-256 locks matching the original study contracts.
3. **Zero Cherry-Picking / Zero Post-Hoc Gate Alteration:** Preserve all prespecified thresholds (e.g., E3 `+0.020` advancement gate; native evaluator rules; 2,000 cluster-bootstrap draws; 3 seeds `11711, 11729, 11743`). Report negative, null, or mixed findings verbatim without altering grids after seeing outer scores.
4. **SLURM Etiquette:** Check `squeue` before submitting, never cancel or touch other users' jobs, throttle job arrays cleanly (`%4` on GPU, `%8` on CPU), and record every SLURM Job ID, exit state, node, and elapsed time in `SLURM_REBUTTAL_JOBS.tsv`.
5. **Exact Naming Traceability:** Every output TSV must include both archived repository codes (`H2-v3-Combined`, `P3B-Shared`, `H2-v2`, `Cchem-int`, `C1`, `C2`, `C3`, `H2-LOSO-Full`) and manuscript v5 names (`Hier-MTK`, `Hier-MTK (Shared)`, `Pooled-Tuned`, `ChemTarget+Int`, `ChemTarget`, `Avail-Mask`, `Perm-LINCS`, `LOSO-Pooled`) so updating Paper B v6 is unambiguous.

---

## 1. EXP-01 (P0): `Hier-MTK` (`H2-v3-Combined`) under E3 Double-Cold (`REF-EXCLUDED`)

### 1.1 Scientific Objective
Close the #1 logical gap identified in peer review: in Paper B v5, double-cold evaluation (simultaneous Bemis–Murcko scaffold blocking + 980 Cellosaurus family blocking + query-family LINCS reference exclusion `REF-EXCLUDED`) was run only for `Pooled-Tuned` (`H2-v2`), leaving the paper's proposed hierarchical multi-task model (`Hier-MTK` / `H2-v3-Combined`) untested under double-cold.

### 1.2 Exact Archived Inputs to Reuse (Read-Only)
- **Split manifest:** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/registration/split_manifest.json`
- **Query-family-excluded LINCS profiles (`REF-EXCLUDED`):** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/profiles/` (verified `receipt.json` matching `split_manifest.json` SHA-256; 116 active non-liver lines, 4 unresolved aliases excluded, 699 common observed drugs across 139,353 rows)
- **Archived E3 baselines for exact row-parity & paired contrasts:**
  - Forecasts: `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/e3-forecast/{0,1,2}/`
  - Reference metrics & CIs: `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/e3-score/E3_METRICS.tsv` and `E3_PAIRED_95CI.tsv`
- **Reference codebases:**
  - E3 split loader, `REF-EXCLUDED` profile binding, and crossed bootstrap evaluator: `followup_h2_e1e3/src/followup_h2/e3.py` and `followup_h2_e1e3/src/followup_h2/score.py`
  - Hierarchical MTK solver (`ScreenKernel`, `System`, `BlockSpectral`, `solve_shifts`) and shrunk intercept (`screen_median_centered_shrinkage`): `followup_h2_e5_upgrade/src/followup_h2_e5/{kernel.py,anchors.py,spectral.py,select.py}`

### 1.3 Protocol & Implementation Steps
1. **Verify exact replay of archived E3 `REF-EXCLUDED` baselines first:**
   - Load `e3-forecast/{0,1,2}/` and verify `max_abs_diff == 0.0` against archived `E3_METRICS.tsv` (`C1 = 0.1816`, `H2-v1 = 0.1948`, `H2-v2 = 0.1922`, `C2 = 0.1788`, `C3 = 0.1680`) and `E3_PAIRED_95CI.tsv` (`H2-v2 - C1 = +0.0106 [+0.0016, +0.0195]`).
2. **Build `E3-ScreenKernel` adapter preserving zero leakage:**
   - For each E3 inner role (`3 outer × 3 inner = 9` roles, `role["name"] == f"{f}-{i}"`) and each outer role (`f = 0, 1, 2`), load `fit, query = role_rows(role, inner=...)` and bind `data.profiles = reference_excluded(profiles, receipt["roles"], role)` — asserting zero drug overlap, zero 980-family overlap, zero `cell_id` overlap, and zero overlap between `used_24h_references` and `excluded_references`.
   - Confirm `ScreenKernel` builds its enriched cell kernel (`K_cell = 0.7 K_RNA + 0.2 K_pathway + 0.1 K_aux`) and drug kernel (`K_drug`, using `v2_base` + `REF-EXCLUDED` LINCS 24h profile; fallback to `C1` on unobserved drugs) **strictly on `fit` cells and `fit` drugs**!
3. **Evaluate BOTH inference contracts and BOTH nested vs. fixed-E5 policies:**
   - **Primary (`E3-Nested-HierMTK`):** Select `(base, shape, weight, lambda, tau)` for `P3B-HierarchicalMTK` (over `tau ∈ {0.25, 0.5, 1, 2, 4}`, `lambda` grid matching E5 `PENALTIES`, `weight` matching E5 `WEIGHTS`) and select the intercept rule (including `screen_median_centered_shrinkage` vs. standard E5 anchor grid) strictly on the 3 inner double-cold subfolds per outer fold `f ∈ {0, 1, 2}` (zero outer outcome access!).
     - Predict BOTH **Shared inference** (`Hier-MTK (Shared)`, $\tau f_s = 0$) AND **Known-screen inference** (`Hier-MTK (Known)`, $+\tau f_s$) on the outer double-cold fold!
     - Also fit matched locked E3 negative controls for `Hier-MTK`: `Hier-MTK-C2` (availability mask) and `Hier-MTK-C3` (drug-permuted LINCS) under both Shared and Known-screen modes so any gain can be verified against screen-hierarchy/missingness artifacts!
   - **Secondary sensitivity (`E3-Fixed-HierMTK`):** Apply the already-sealed E5 full-DRP hyperparameters (`lambda = 2, tau = 4`, `screen_median_centered_shrinkage`) directly on each E3 outer fold (mirroring how E3 originally reported both `E3-Fixed` and `E3-Nested` for `H2-v2`).
   - **Bonus ablation (zero extra cost):** Include `P1-Minimax` (`Minimax-Base`) and `P3A-ScreenDebiased` (`Screen-Std`) if fast, or at minimum `Hier-MTK (Shared)`, `Hier-MTK (Known)`, `Hier-MTK-C2`, `Hier-MTK-C3`.
4. **Scoring & Crossed Bootstrap (`EXP-01`):**
   - Score on the exact same `common_REF-EXCLUDED_LINCS` support (699 observed drugs, 139,353 rows) **AND** on `all` double-cold drugs (with `C1` fallback on unobserved) for complete reporting:
     - Metrics: `within-drug Spearman ρ` (primary), `interaction Spearman ρ`, `NDCG@5`, `Precision@5`.
     - Paired 95% CIs using the **exact archived crossed `scaffold × family` bootstrap** (2,000 draws, same seed as `e3-score`):
       - `Hier-MTK (Shared) - C1` & `Hier-MTK (Known) - C1` (test against prespecified `+0.020` advancement gate!)
       - `Hier-MTK (Shared) - H2-v2` & `Hier-MTK (Known) - H2-v2`
       - `Hier-MTK (Known) - Hier-MTK (Shared)` (isolating the $+\tau f_s$ screen increment under double-cold!)
       - `Hier-MTK - Hier-MTK-C2` and `Hier-MTK - Hier-MTK-C3` (confirming real LINCS signal beyond hierarchy/missingness under double-cold!).
   - Also run the `REF-INCLUDED` vs. `REF-EXCLUDED` check for `Hier-MTK` to quantify query-family reference-line sensitivity.

### 1.4 Required Outputs & Verification Criteria (`.../exp01_e3_hier_mtk/`)
- `E3_HIER_MTK_METRICS.tsv` (per-screen + equal-screen macro; `REF-EXCLUDED` and `REF-INCLUDED`; `common_REF-EXCLUDED_LINCS` and `all`)
- `E3_HIER_MTK_PAIRED_95CI.tsv` (crossed `scaffold × family` 95% CIs for all contrasts above)
- `e3_hier_mtk_selection_receipt.json` (selected `(weight, lambda, tau, intercept)` per outer fold, `outer_query_outcomes_loaded == 0`, SHA-256 of forecasts)
- `forecasts/{0,1,2}/predictions.parquet` + `receipt.json`
- **Pass Criteria:** Exact `0.0` replay match on archived E3 baselines; zero train/query family or scaffold overlap; PCG/Lanczos relative residual $\le 5 \times 10^{-5}$ on every solve; all predictions finite.

---

## 2. EXP-02 (P0, Zero Retraining): `Held/core68` Re-Scoring Under the Native Evaluator

### 2.1 Scientific Objective
Resolve the evaluator-inconsistency critique cleanly with **zero model retraining**: in Paper B v5, Drug-Cold/CrossScreen/External use the **Native evaluator** (linear min–max NDCG@5 + alternating double-centered within-drug interaction $\rho$ + Exponential(1) cluster bootstrap), whereas `Held/core68` uses the legacy **core68 evaluator** (rank-gain NDCG@5 + pooled orthogonal-residual $\rho$ + lineage multinomial bootstrap). Re-scoring the archived `Held/core68` predictions under the Native evaluator verifies whether the negative macro contrast (`Selected Nonlinear − Split Kernel < 0`) is invariant to evaluator choice.

### 2.2 Exact Archived Inputs to Reuse (Read-Only)
- **Frozen `Held/core68` forecasts (9 splits = `{CTRPv2, GDSC2, PRISM20Q2} × {0, 1, 2}`):**
  - Nonlinear models (5 families × 3 seeds = 15 parquets/split): `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h3_v2/final/{screen}-{fold}/{attention,gbdt,film,gnn,hybrid}/{11711,11729,11743}/forecast.parquet`
  - Reference baselines (`C1`, `H2`, `drug_mean`, `drug_ridge`, `lincs`, `structured_v1`, `H3v1__*`): `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h3_v2/final/{screen}-{fold}/references/forecast.parquet`
  - Selection lock (mapping which family is split `Champion`): `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h3_v2/locks/` (loaded via `h3_closing_inputs.py`)
- **Reference codebases:**
  - `paper_b_h2_posthoc/analysis/h3_closing_inputs.py` (loads verified `Held/core68` frames + truth + 980-family map)
  - `paper_b_h2_posthoc/analysis/h3_closing_held.py` (exact `core68` assembly & 980-family exclusion masks)
  - `paper_b_h2_posthoc/analysis/h3_closing_native.py` (`native_tables`, `boot_points`, `paired_native` using `nextgen_h2.metrics.ScoreBlock`)
  - `paper_b_h2_posthoc/analysis/h3_closing_null.py` (`1e-9` residual clamp diagnostic)

### 2.3 Protocol & Implementation Steps
1. **Verify exact replay of archived `core68` results first:**
   - Assert exact `0.0` diff against archived `H3V2_HELD68_VS_H2_PAIRED_95CI.tsv` (`Macro Champion − H2 held`: within-drug $\rho$ `−0.0140 [−0.0224, −0.0059]`, pooled interaction $\rho$ `−0.0186 [−0.0251, −0.0123]`, rank-gain NDCG@5 `−0.0068 [−0.0091, −0.0046]`, total `45,428` rows, `36` observed parents).
2. **Score exact same 9 `Held/core68` splits with the Native evaluator:**
   - Feed all 9 `(screen, fold)` frames into `ScoreBlock` (using `native_minmax_NDCG_and_within_drug_interaction`: min–max NDCG@5, Precision@5, within-drug Spearman $\rho$, within-drug Pearson $r$, double-centered interaction Spearman $\rho$ both raw and with `1e-9` null-surface clamp).
   - Score ALL models: `Champion` (split-selected nonlinear), `attention`, `gbdt`, `film`, `gnn`, `hybrid` (each across 3 seeds `11711, 11729, 11743` + 3-seed mean & unbiased SD), `H2 held` (split archived H2 kernel), `C1`, and `drug_mean`.
   - Compute per-screen (`CTRPv2`, `GDSC2`, `PRISM20Q2`) and equal-screen `macro` scores.
3. **Compute paired 95% conditional CIs under BOTH clustering schemes + exclusion check:**
   - 2,000 shared Exponential(1) Bayesian cluster-bootstrap draws (seed `318743`, matching `h3_closing_native.py`):
     - Drug metrics (`spearman`, `interaction_spearman`): clustered by **transitive Bemis–Murcko scaffold** (`scaffold_block`).
     - Cell ranking metrics (`ndcg_at_5`, `precision_at_5`): run with BOTH **991 global lineages** AND **980 Cellosaurus families** (reporting width ratios & sign preservation).
   - Also run the **post-hoc 980-family train/query exclusion check** (excluding the 668/45,428 = 1.47% crossing rows) under the Native evaluator to confirm sensitivity stability.
4. **Produce side-by-side comparison table (`Native` vs. `core68`):**
   - Directly align `Macro`, `CTRPv2`, `GDSC2`, `PRISM20Q2` deltas (`Champion − H2 held`) across both evaluators so Supplementary Table S8 is drop-in ready.

### 2.4 Required Outputs (`.../exp02_held68_native/`)
- `HELD68_NATIVE_METRICS.tsv`
- `HELD68_NATIVE_PAIRED_95CI.tsv` (991-lineage & 980-family Bayesian cluster CIs + 3-seed SD)
- `HELD68_NATIVE_VS_CORE68_COMPARISON.tsv` (clean manuscript-ready side-by-side table)
- `HELD68_NATIVE_EXCLUSION_SENSITIVITY.tsv` (1.47% 980-family overlap exclusion check + `1e-9` clamp check)
- `exp02_receipt.json` (input SHA-256s, exact `core68` replay diff `== 0.0`, output SHA-256s)

---

## 3. EXP-03 (P1): CrossScreen `ChemTarget+Int` Symmetry + End-to-End Nested LOSO (`v1_base`) Sensitivity

### 3.1 Scientific Objective
Close both CrossScreen critiques from Table 2 and Audit W1:
- **Part 3A (`ChemTarget+Int` on CrossScreen `T1/0–2`):** Table 2 currently shows `—` for `ChemTarget+Int` on CrossScreen because `Cchem-int` was originally run only in E1 (DRP + external), breaking symmetric comparison against `Hier-MTK`.
- **Part 3B (End-to-End Nested LOSO `v1_base` / Unexposed Base Kernel Sensitivity on `T1/0–2`):** Audit W1 showed that E5 `T1/0–2` inherited `v2_base` drug-kernel weights selected upstream across all 3 screens, and could only compare inner `P3-Best` regret (`−0.0026`, `−0.0002`, `−5×10⁻⁵`) with `matched NDCG = NA`. Generating actual held-out CrossScreen forecasts using **strictly screen-unexposed `v1_base`** (and/or fixed uniform non-tuned weights) quantifies the exact end-to-end held-out $\rho$ and NDCG@5 sensitivity!

### 3.2 Exact Archived Inputs & Code to Reuse (Read-Only)
- **E5 preflight split & inner roles:** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e5_upgrade/preflight/split.json` (`T1/0` holds out CTRPv2; `T1/1` holds out GDSC2; `T1/2` holds out PRISM20Q2)
- **Archived E5 `T1/0–2` outer forecasts:** `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e5_upgrade/forecasts/{0,1,2}/predictions.parquet` (contains exact frozen `C1`, `H2-v1`, `H2-v2`, `H2-LOSO-Full`, `P1-Minimax`, `P3B-Shared`, `H2-v3-Combined`, `lincs_observed`)
- **Chemistry-target 9-candidate anchor grid:** `followup_h2_e1e3/src/followup_h2/e1.py` (`CHEM_GRID = (("chem", 1.), *(("krr", a) for a in (.01, .10, 1., 10.)), *(("neighbors", n) for n in (3., 5., 10., 20.)))`)
- **E5 grid/selection/anchor code:** `followup_h2_e5_upgrade/src/followup_h2_e5/{grid.py,select.py,anchors.py,forecast.py}` and `followup_h2_e4_loso/src/followup_h2_e4/model.py` (`GRID_PARTS`, `v1_base` vs `v2_base` definitions)

### 3.3 Protocol & Implementation Steps

#### Part 3A: CrossScreen `ChemTarget+Int` (`T1/0–2`)
1. For each CrossScreen fold `k ∈ {0, 1, 2}` (held-out screen strictly excluded from both training and inner selection; `outer_query_outcomes_loaded == 0`):
   - Load training rows from the 2 non-held-out screens (`split["roles"][f"T1/{k}/outer"]`) and inner LOSO/scaffold roles (`split["selections"][f"T1/{k}/Sel-LOSO"]` and `Sel-Pooled`).
   - Fit `C1` (`ChemTarget`) residuals and evaluate the exact 9-candidate chemistry–target intercept grid (`CHEM_GRID` from `e1.py`) strictly on the 2 training screens' inner splits to select the best chemistry–target intercept rule (maximize inner NDCG@5, matching `e1.py` selection criterion!). Also record BOTH inner-selected rules (under `Sel-Pooled` and under `Sel-LOSO` inner CV) for transparency.
   - Verify exact `C1` residual parity (`max_abs_diff < 1e-6`) with the archived `C1` column in `h2_e5_upgrade/forecasts/{k}/predictions.parquet` (using `C1` residual + selected chemistry–target intercept = `ChemTarget+Int` forecast on the held-out screen).
2. Score `ChemTarget+Int` on CrossScreen (`all`, `lincs_observed`, `lincs_unobserved`; per-screen + equal-screen macro) and compute 2,000 shared Exp(1) Bayesian cluster-bootstrap paired 95% CIs (both 991-lineage and 980-family) against `Hier-MTK`, `Hier-MTK (Shared)`, `Minimax-Base`, `LOSO-Pooled`, `Pooled-Tuned`, `Pooled-Base`, and `C1`.

#### Part 3B: End-to-End Nested LOSO (`v1_base` Unexposed Base Kernel) Sensitivity on `T1/0–2`
1. Note that in E5 `grid-final/` (`/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e5_upgrade/grid-final/`), **both `v1_base` and `v2_base` quadrants were already evaluated on all inner roles** (check `trackb_provenance.py` and `GRID_PARTS` in `followup_h2_e4/model.py`!).
2. Restrict E5 inner kernel selection (`select.py`) on `T1/0`, `T1/1`, and `T1/2` **strictly to `base == "v1_base"`** (zero upstream exposure to the 3-screen `v2_base` tuning!), re-run the exact E5 anchor selection (`anchors.py`, 18-candidate grid including `screen_median_centered_shrinkage`) on `T1/0–2` inner roles for the `v1_base`-selected `P3B-HierarchicalMTK` (`Hier-MTK-v1base`) and `P1-Minimax` (`Minimax-v1base`), and refit/freeze outer held-out CrossScreen forecasts on `T1/0–2` (strictly `queried_outcomes == 0`).
3. Score `Hier-MTK-v1base` and `Minimax-v1base` on held-out CrossScreen (`all`, `obs`, `unobs`) and compute direct paired 95% CIs comparing:
   - `Hier-MTK-v1base` vs. `Hier-MTK` (`v2_base` archived) — directly quantifying the exact outer held-out $\Delta\rho$, $\Delta\text{Interaction }\rho$, and $\Delta\text{NDCG@5}$ attributable to upstream `v2_base` inheritance!
   - `Hier-MTK-v1base` vs. `ChemTarget+Int`, `C1`, `H2-v1`, `LOSO-Pooled` — verifying whether CrossScreen conclusions hold under strictly end-to-end unexposed `v1_base`!

### 3.4 Required Outputs (`.../exp03_crossscreen_symmetry_and_nested/`)
- `CROSSSCREEN_CCHEM_INT_METRICS.tsv` and `CROSSSCREEN_CCHEM_INT_PAIRED_95CI.tsv`
- `CROSSSCREEN_V1BASE_NESTED_METRICS.tsv` and `CROSSSCREEN_V1BASE_VS_V2BASE_PAIRED_95CI.tsv`
- `forecasts/{0,1,2}/predictions.parquet` + `exp03_selection_receipt.json`

---

## 4. EXP-04 (P1, GPU `a40`): Fix `parts=True` (`component_targets`) Bug & Retrain Affected `H3-v2` Arms

### 4.1 Verified Exact Root Cause of Bug (Already Audited in `h3_closing_null.py`)
- **Affected files in `nextgen_h3_v2/src/h3v2/`:**
  - `objectives.py:25-41` (`component_targets`): performs alternating masked least squares on `centered = labels/scale - bt/scale` to fit cell effects `c` and drug effects `d`, then returns only `(c, centered - c[a] - d[b])` — **dropping `d[b]`**.
  - `fit_neural.py:70-73, 88-92` & `network.py:89-101, 124-148` (`Film` and `CrossAttention`, noting `GNN` uses `Film` backbone with `MoleculeNet` drug encoder): computes `score = p + alpha`, supervises `alpha → c[a]` and `p → centered - c[a] - d[b]`, while supervising total `pred = (p + alpha) + bt/scale → y = bt/scale + centered`. On unbalanced observation masks, `d[b] ≠ 0` (verified error `1.2286` on synthetic unbalanced test in `h3_closing_null.py:34-40`), so the auxiliary heads mathematically contradict the total prediction target (`alpha + p = centered - d[b] ≠ centered`).
- **Exact scope of affected configs in archived `H3-v2` ledger (`1,357` configs, `4,071` inner trials, `75` selected split–family arms):**
  - **4/75 selected arms (all in `Held/core68`):** `("GDSC2-1", "film")`, `("GDSC2-1", "gnn")`, `("PRISM20Q2-0", "film")`, `("PRISM20Q2-0", "gnn")` — containing **44 of the 71 `parts=True` configs** (11 configs each).
  - **27 other affected arms (0 selected):** 13 other Held/core68 FiLM/GNN arms (1 config each = 13), 5 Cell-Cold arms (1 config each = 5), 9 Drug-Cold FiLM/GNN/Hybrid arms (1 config each = 9). Total = **71/1,357 configs (213 inner subfold trials)**.

### 4.2 Exact Mathematical & Code Fix (in new isolated branch/copy only)
1. **`objectives.py` (`component_targets` & `objectives`):**
   - Return all three exact orthogonal components: `return c.astype(np.float32), d.astype(np.float32), (centered - c[a] - d[b]).astype(np.float32)`.
   - Add unit test verifying **exact reconstruction** `max(|y - (baseline + c[a] + d[b] + resid)|) < 1e-6` on BOTH the `h3_closing_null.py:34-40` synthetic unbalanced test (previously `1.2286`!) AND actual `GDSC2-1` / `PRISM20Q2-0` training masks.
   - In `objectives(..., beta=None, parts=None)`: when `parts` is a 3-tuple `(c_target, d_target, inter_target)`, add:
     ```python
     regression = regression + 0.35 * F.smooth_l1_loss(alpha.float(), parts[0], beta=0.45)
     regression = regression + 0.35 * F.smooth_l1_loss(beta.float(), parts[1], beta=0.45)
     regression = regression + 0.35 * F.smooth_l1_loss(delta.float(), parts[2], beta=0.45)
     ```
2. **`network.py` (`Film` and `CrossAttention`) & `fit_neural.py`:**
   - When `cfg.get("parts", False)` is True, add `self.beta = nn.Linear(w, 1)` operating on the drug representation (`self.beta(drug).squeeze(-1)` in `Film`; pooled non-masked drug tokens in `CrossAttention`).
   - Return `p + alpha + beta, alpha, beta, p` so `score = alpha + beta + p` reconstructs `centered = c[a] + d[b] + resid` **identically with zero missing-term contradiction**!
   - When `cfg.get("parts", False)` is False, `alpha = beta = zeros_like(p)`, guaranteeing bit-identical behavior for all non-`parts` configs (assert exact unit-test equivalence on a dummy seed!).

### 4.3 Two-Tier Retraining Protocol (Fast on Idle `gpu:a40:8`)
- **Use exact same inputs, splits, seeds (`11711`, `11729`, `11743`), `bfloat16`/AdamW/batching, and inner-CV selection rule as archived `H3-v2`.**
- **Tier 1 (Mandatory — 4 Selected `Held/core68` Arms; ~1–1.5 hr on 4×A40):**
  1. Re-run all 44 `parts=True` inner configs (4 arms × 11 configs × 3 inner subfolds = 132 trials; single run verified `43–120s` on A40) across `GDSC2-1` (`film`, `gnn`) and `PRISM20Q2-0` (`film`, `gnn`).
  2. Merge the repaired `parts=True` inner scores with the unchanged archived non-`parts` inner scores for those 4 arms, and re-apply the exact archived `H3-v2` selection rule (`selection.py`) to pick the winning config per arm (recording whether the winner stays `parts=True` or switches to a non-`parts` config!).
  3. Retrain the 4 selected winners across all 3 final seeds (`11711, 11729, 11743`; 12 runs = ~15 min on A40) and re-select the split `Champion` on `GDSC2-1` and `PRISM20Q2-0` (checking whether `Champion` changes!).
- **Tier 2 (Strongly Recommended — Remaining 27 `parts=True` Configs; ~30–45 min on 4×A40):**
  1. Re-run the remaining 27 `parts=True` inner configs (81 inner subfold trials across the 13 other Held/core68 arms, 5 Cell-Cold arms, and 9 Drug-Cold FiLM/GNN/Hybrid arms).
  2. Compare repaired inner score against each arm's archived winning non-`parts` inner score.
  3. **Only if** any repaired `parts=True` config overtakes the archived winner in an arm, retrain that arm's 3 final seeds; otherwise document `0/27 winner flips` with full inner-rank ledger!
- **Scoring (`EXP-04`):**
  - Re-score `Held/core68` (all 9 splits + macro) under **BOTH** the archived `core68` evaluator (`h3_closing_held.py`) **AND** the Native evaluator (`EXP-02`), comparing **Archived (`Before`) vs. Repaired (`After`)** side by side for `film`, `gnn`, and `Champion`!
  - If Tier 2 causes any Drug-Cold / Cell-Cold winner change, also re-score the affected split under `h3_closing_native.py` and report Before vs. After.

### 4.4 Required Outputs (`.../exp04_h3v2_parts_fix/`)
- `PARTS_FIX_UNIT_TEST_RECEIPT.json` (proving `max_abs_reconstruction_error < 1e-6` vs archived `1.2286`, plus non-`parts` bit-equivalence)
- `PARTS_FIX_INNER_LEDGER.tsv` (Before vs. After inner score and rank for all 44 Tier-1 + 27 Tier-2 = 71 configs across all 31 affected arms)
- `PARTS_FIX_SELECTION_DIFF.tsv` (winner changes per arm & split Champion changes across all 75 arms)
- `HELD68_REPAIRED_CORE68_PAIRED_95CI.tsv` (Before vs. After under `core68` evaluator)
- `HELD68_REPAIRED_NATIVE_PAIRED_95CI.tsv` (Before vs. After under Native evaluator)
- `final_repaired/{split}/{family}/{seed}/forecast.parquet` + `receipt.json`

---

## 5. Master Deliverables, Receipts & Paper B v6 Integration Handoff

Upon completing EXP-01 through EXP-04, assemble the following unified delivery bundle under `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261126/paper_b_v5_rebuttal/delivery/` (and mirror the summary tables & reports to `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/tables_rebuttal_v6/`):

1. `REBUTTAL_EXPERIMENTS_SUMMARY.md`: Concise, claim-audited synthesis reporting exact point estimates, 95% CIs, Before-vs-After diffs, and whether any Paper B v5 scientific conclusion changed (including honest reporting of any negative/unexpected outcome!).
2. `SLURM_REBUTTAL_JOBS.tsv`: Complete SLURM ledger (`exp_id, stage, job_id, partition, node, elapsed, max_rss, state, output_dir`).
3. `rebuttal_experiments_receipt.json`: Master SHA-256 manifest of all input locks, code git commit hash, unit-test receipts, and output TSVs/parquets.
4. **Drop-in manuscript tables** (matching exact Paper B v5 column formats & naming map):
   - `EXP01_E3_HIER_MTK_TABLE4_PATCH.tsv`
   - `EXP02_HELD68_NATIVE_TABLE_S8.tsv`
   - `EXP03_CROSSSCREEN_TABLE2_AND_V1BASE_PATCH.tsv`
   - `EXP04_H3V2_PARTS_FIX_TABLE_S4_PATCH.tsv`
5. **Final Integrity Checks:**
   - Assert `git status --porcelain` is **clean** on all archived worktrees (`followup_h2_e1e3`, `followup_h2_e4_loso`, `followup_h2_e5_upgrade`, `nextgen_h3_v2`).
   - Assert **zero modified files** inside any archived G1 directory (`h2_e1e3/`, `h2_e4_loso/`, `h2_e5_upgrade/`, `nextgen_v2/h3_v2/`).
   - Commit all new code & summary TSVs cleanly on the new branch `research/paper-b-v5-rebuttal-experiments` (do **NOT** force-push or push to remote unless explicitly instructed).
