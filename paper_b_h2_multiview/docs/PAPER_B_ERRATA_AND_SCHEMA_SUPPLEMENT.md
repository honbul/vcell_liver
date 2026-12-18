# Paper B Closing Errata, Interpretation Precedence, and Schema Supplement

- **Date:** 2026-11-25 (KST)
- **Scope:** Non-destructive closing supplement resolving all technical audit items (P1–P3) flagged against commit `881c55c00c6c6cc0ea5366454a05085727dcb4eb` (`research/nextgen-h3-v2-closing-audit`).
- **Compute Policy:** Zero model retraining, zero refits, zero policy re-selections, zero edits to any frozen experiment branch (`nextgen_h2_v2`, `followup_h2_e1e3`, `followup_h2_e4_loso`, `followup_h2_e5_upgrade`, `nextgen_h3_v2`), and zero modifications to any archived receipt or frozen audit table. All original SHA-256 digests remain byte-identical.

---

## 1. Document Interpretation Precedence

To preserve full hash integrity of archived reports while maintaining a single consistent scientific record for Paper B, the following interpretation hierarchy governs all claims:

1. **Highest Precedence (Current Authoritative Errata & Schema):** `PAPER_B_ERRATA_AND_SCHEMA_SUPPLEMENT.md` (this document) and `tables/H3V2_A1_SCREEN_SUPPORT_SIDECAR.tsv`.
2. **Primary Audit & Claim Ledgers:** `H3V2_CLOSING_AUDIT_AND_PAPER_B_BRIDGE.md` and `PAPER_B_POSTHOC_AUDIT_AND_CLAIM_LEDGER.md`.
3. **Preserved Historical Artifact (Do Not Adopt Overridden Wording):** `E1_E4_E5_PAIRED_AUDIT.md` is retained verbatim solely to preserve its original SHA-256 chain. Where wording in `E1_E4_E5_PAIRED_AUDIT.md` conflicts with Sections 3–5 below, this supplement supersedes it.

---

## 2. [P1] Resolution of Track B Packaging Gap (40/40 Manifest Verification)

Commit `881c55c0` archived 24 of the 40 entries listed in `tables/e5_trackb_posthoc_audit_receipt.json` (`artifact_sha256`), omitting 9 analysis/pin files and 7 Slurm logs that were already present locally and on G1 with matching SHA-256 hashes.

- **Restored exact original bytes (16 files, zero byte changes):**
  - Analysis scripts & sbatch (8): `analysis/trackb_blocks.py`, `analysis/trackb_family.py`, `analysis/trackb_cross_family.py`, `analysis/trackb_provenance.py`, `analysis/trackb_release.py`, `analysis/trackb_replay.py`, `analysis/trackb_status.py`, `analysis/trackb_cpu.sbatch`.
  - Pinned upstream selection (1): `analysis/pins/v2_final_selection.json` (identical SHA-256 `839ec38a0825824ab155785a8115a4f810fc8f4308ed95b38af3a21daaeaa415` to `nextgen_h2_v2` commit `dafa4d8` `final_selection.json`).
  - Execution logs (7): `logs/paper-b-replay-39118.log`, `logs/paper-b-w1-39121.log`, `logs/paper-b-w2-39123.log`, `logs/paper-b-w3-39140.log`, `logs/paper-b-w3-39201.log`, `logs/paper-b-w3-39204.log`, `logs/paper-b-w3-cross-39216.log`.
- **Verification:** All **40/40** entries in `e5_trackb_posthoc_audit_receipt.json` and all **17/17** analysis/output/log entries in `h3v2_closing_audit_receipt.json` now verify cleanly in the audit repository package, local workspace (`/home/gsun/work/vc_liver/paper_b_h2_multiview/`), and G1 mirror (`/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/`).
- **External Data & Frozen Forecast Access Map:** Raw pharmacogenomic matrices and frozen forecast parquet files exceed Git object limits and reside outside the Git tree:
  - Public source datasets: CTRPv2.1, GDSC1/GDSC2 (release 8.5), PRISM Repurposing 20Q2, CCLE/DepMap RNA-seq, LINCS L1000 Phase I/II 24h profiles, LIMORE (2D HCC), and LICOB (3D HCC organoids).
  - Cluster archive root (G1, read-only): `/mnt/S1/sdata/workbench/Virtual_Cell/gssong/` (`nextgen_h123/h2_multiview/assets-v3/`, `followup_20261124/{h2_e1e3,h2_e4_loso,h2_e5_upgrade}/`, `nextgen_v2/h3_v2/`), with every input parquet file hash-pinned in `tables/h3v2_closing_audit_receipt.json` (`input_sha256`) and `tables/e5_trackb_posthoc_audit_receipt.json`.

---

## 3. [P2] Correction of 3D LICOB Summary (`P3A-ScreenDebiased` Auxiliary Signal)

The historical report `E1_E4_E5_PAIRED_AUDIT.md` (lines 34 and conclusion) incorrectly stated that *"all 3D models"* had within-drug Spearman $\rho \le 0.036$ on LICOB. The archived tables (`E1_E4_E5_METRICS.tsv` and `E1_E4_E5_PAIRED_95CI.tsv`) record a higher donor-ranking signal for the non-promoted `P3A-ScreenDebiased` arm:

| Cohort (Support) | `P3A-ScreenDebiased` Value | Paired Δ vs. `H2-v2` [95% CI] | Paired Δ vs. `Cchem-int` [95% CI] | Interpretation & Non-Promotion Basis |
| :--- | :---: | :---: | :---: | :--- |
| LICOB (all 76 drugs) within-drug $\rho$ | `0.075901` | `+0.061077 [+0.034904, +0.092477]` | `+0.079181 [+0.045300, +0.118900]` | Auxiliary positive signal; absolute correlation remains low |
| LICOB (55 LINCS-obs) within-drug $\rho$ | `0.110382` | `+0.084398 [+0.048900, +0.122960]` | `+0.109413 [+0.064647, +0.157509]` | Largest 3D donor-ranking point estimate among archived E5 arms |
| LICOB (all 76 drugs) NDCG@5 | `0.643836` | `-0.018405 [-0.037106, +0.000773]` | `-0.001594 [-0.015956, +0.013458]` | **No full-panel Top-5 ranking advantage** over `H2-v2` or `Cchem-int` |
| LICOB18 (all 18 drugs) within-drug $\rho$ | `0.028000` | `+0.104813 [+0.024844, +0.201237]` | `+0.113433 [+0.019541, +0.239468]` | 18-drug subset of same 38 donors (9 LINCS-obs: `0.134989`) |
| LICOB18 (all 18 drugs) NDCG@5 | `0.755021` | `+0.136860 [+0.108366, +0.165026]` | `+0.073144 [+0.048192, +0.098306]` | Positive post-hoc subset ranking signal; **not independent 3D replication** |

**Authoritative Paper B Position:** Selected `H2-v3-Combined` exhibits weak 3D donor personalization (`LICOB LINCS-obs ρ = 0.0361`, `all ρ = 0.0222`, `NDCG@5 -0.0262` vs. `H2-v2`), and `H3-v2 Champion` is near zero (`all ρ = 0.0006`). The non-promoted `P3A-ScreenDebiased` arm displays a modest auxiliary positive signal in 3D donor ranking (`LICOB LINCS-obs ρ = 0.1104`) and on the 18-drug `LICOB18` subset (`NDCG@5 = 0.7550`), but fails to improve full 76-drug `LICOB NDCG@5` (`-0.0184` vs. `H2-v2`), degrades internal `DRP` (`obs ρ = 0.1590`, `-0.1891` vs. `H2-v2`) and `GDSC1` personalization (`obs ρ = 0.0938`, `-0.1126` vs. `H2-v2`), and lacks independent prospective 3D validation. `P3A` is therefore recorded transparently as a diagnostic observation and is **not promoted**.

---

## 4. [P2] Relabeling of `E5 − F01-only` and W2 Shapley Decomposition

- **`E5 − F01-only` is a full recipe contrast, not pure personalization:** In `E1`, `F01-only` uses the fixed `H2-v2` drug potency intercept (`i1`) with zero personalization residual, whereas `E5` (`H2-v3-Combined`) combines its own newly selected intercept with its hierarchical multi-task residual (and archived `H2-v3-Combined` forecasts do not store separate intercept/residual columns). Consequently, the archived differences (`GDSC1 NDCG@5 +0.1875 [+0.1746, +0.2000]`, `DRP NDCG@5 +0.0221 [+0.0192, +0.0249]`) are **full recipe differences relative to the fixed `H2-v2` potency-only reference**, reflecting joint changes in drug-potency estimation and personalization rather than pure residual increment. The historical section title *"Personalization Gain Over Pure Potency Intercept"* in `E1_E4_E5_PAIRED_AUDIT.md` is retired and is not used in Paper B.
- **W2 Shapley decomposition is descriptive:** The per-block Shapley decomposition of `E5 − H2-v2` NDCG@5 (e.g., `GDSC2 fold 1`: `-0.1653 = -0.1538 [93.1%] drug-mean shift + -0.0115 personalization shift`) is an empirical decomposition of observed frozen predictions across evaluated drugs/cells, not an isolation of fitted model intercept parameters or a causal mechanistic effect.

---

## 5. [P2] Scientific Wording & Statistical Inference Guardrails

The following over-strong phrases in the preserved historical `E1_E4_E5_PAIRED_AUDIT.md` are retired and replaced throughout Paper B:

| Retired Historical Wording | Reason Retired | Authoritative Replacement |
| :--- | :--- | :--- |
| "eliminate" LIMORE $\rho$ gap (`-0.0152 [-0.0406, +0.0118]`) | Non-significant CI spanning zero is not proof of gap elimination | "reduced the point-estimate gap relative to `H2-v2`, while uncertainty spans zero" |
| "at parity" (`+0.0036 [-0.0119, +0.0199]`) | No formal equivalence test was conducted | "did not clearly distinguish superiority or inferiority" |
| GDSC1 gain arises "exclusively" from LINCS-observed drugs | 48-drug and 18-drug NDCG@5 have distinct candidate sets and ideal rankings, not additive parts of 66-drug NDCG@5 | "exhibited a support-conditional pattern: superior in the 48 LINCS-observed drugs (`+0.0944`) and inferior in the 18 LINCS-unobserved drugs (`-0.1430`)" |
| "strict proof" / "genuine orthogonal gains" | Post-hoc CIs on pre-exposed external panels cannot provide independent confirmation or causal mechanistic proof | "direct paired conditional comparisons on frozen predictions support the observed multi-axis improvement" |

- **Conditional Bootstrap Scope:** All reported 95% CIs are **conditional fixed-panel Bayesian cluster-bootstrap intervals** (2,000 shared Exponential(1) draws over transitive drug scaffolds for within-drug/interaction $\rho$ and over 991 lineages or 980 Cellosaurus families for NDCG@5/Precision@5/Jaccard, conditional on frozen predictions and fixed screen panels). They do not capture variance from model retraining, hyperparameter re-selection, novel screening platforms, or prospective patient sampling.

---

## 6. [P2] A1 Drug-Cold Per-Screen Denominator Schema Sidecar

In frozen `tables/H3V2_VS_H2V2_E5_METRICS.tsv` (`1,674` Drug-Cold per-screen rows) and `tables/H3V2_VS_H2V2_E5_PAIRED_95CI.tsv` (`2,268` Drug-Cold per-screen rows), the metadata columns `rows`, `parents`, and `cells` record **scope totals** (`670,830` rows, `1,186` parents, `1,014` cells for `all`), even on individual screen rows (`CTRPv2`, `GDSC2`, `PRISM20Q2`). All metric point estimates and cluster bootstraps were computed strictly on each screen's own rows; only the exported metadata columns reflected scope totals.

To clarify exact per-screen denominators without altering frozen files, `tables/H3V2_A1_SCREEN_SUPPORT_SIDECAR.tsv` (generated read-only by `analysis/make_a1_screen_support_sidecar.py`) records exact `screen_rows`, `screen_parents`, `screen_cells`, eligible fold units, and cluster counts alongside `scope_*` totals for all 36 `(scope, support, screen)` combinations:

| Scope (Support) | Screen | `screen_rows` | `screen_parents` | `screen_cells` | Eligible Drug-Fold / Cell-Fold Units | `scope_rows` (Frozen Metadata) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Drug-Cold (`all`) | `CTRPv2` | `285,842` | `494` | `731` | `494` / `2,185` | `670,830` |
| Drug-Cold (`all`) | `GDSC2` | `83,995` | `139` | `714` | `139` / `2,139` | `670,830` |
| Drug-Cold (`all`) | `PRISM20Q2` | `300,993` | `682` | `718` | `682` / `2,153` | `670,830` |
| Drug-Cold (`all`) | `macro` (sum / union) | `670,830` | `1,186` | `1,014` | `1,315` / `6,477` | `670,830` |
| Drug-Cold (`lincs_obs`) | `CTRPv2` / `GDSC2` / `PRISM20Q2` | `179,769` / `55,913` / `194,477` | `301` / `94` / `440` | `731` / `714` / `718` | `835` / `6,467` (macro) | `430,159` |
| Drug-Cold (`lincs_unobs`) | `CTRPv2` / `GDSC2` / `PRISM20Q2` | `106,073` / `28,082` / `106,516` | `193` / `45` / `242` | `731` / `714` / `718` | `480` / `6,425` (macro) | `240,671` |

---

## 7. [P3] Distinction Among Replay Tolerances

Paper B distinguishes exact bitwise replays from tiny floating-point numerical tolerances across historical ledgers:

- **Exact `0.0` machine replay gates:** Track B `E5_METRICS.tsv` (`4,200` rows, max diff `0.0`) & `E5_PAIRED_95CI.tsv` (`12,420` rows, max diff `0.0`); H3-v2 closing `H3V2_METRICS.tsv` (`4,692` rows, max diff `0.0`) & `E5_METRICS.tsv` (`4,200` rows, max diff `0.0`); A1 forecast row/truth parity (`max_abs_diff = 0.0`).
- **Tiny non-zero numerical tolerances in historical cross-ledger checks (not gate failures):**
  - Historical `E1_E4_E5_PAIRED_AUDIT` key-intersection comparison against legacy `E1_PAIRED_95CI.tsv`: max diff `~1.29e-9`.
  - E5 auxiliary `lincs_unobs` `PRISM20Q2` fold 2 interaction $\rho$ (`E4` archived residual component vs. `E5` full-prediction double-centering): `2.92e-9` (unused in GO gates).
  - A1 LICOB `H2-v1` Pearson rows (4 rows) vs. legacy `H3V2_METRICS.tsv`: max diff `~1.18e-8` (while matching the shared E1/E4/E5 ledger exactly; all Spearman/NDCG metrics and verdicts unchanged).

---

## 8. Integrity Manifest

All 40 Track B artifacts, all 17 H3 closing audit artifacts, and the new additive supplement artifacts (`PAPER_B_ERRATA_AND_SCHEMA_SUPPLEMENT.md`, `analysis/make_a1_screen_support_sidecar.py`, `tables/H3V2_A1_SCREEN_SUPPORT_SIDECAR.tsv`) are indexed with exact SHA-256 digests in `tables/paper_b_closing_supplement_receipt.json` (detached hash in `tables/paper_b_closing_supplement_receipt.sha256`).
