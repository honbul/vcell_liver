**Question** — Do selection bias in CTRPv2 (`271/622`), equal-well allocation (`16pt×1rep` vs `8pt×2rep` at 92 wells), or raw-endpoint reconstruction vs `Published-anchor` alter the E2 measurement-compression conclusions?<br>
**What changed** — Zero model refits; exact replay (`max_abs_diff = 4.879e-12`) of frozen `H1-v2` (`fa64b59`) and `E2` (`37d4f29`) predictions with 2,000-draw lineage paired bootstraps (`seed = 765213`).<br>
**Primary results & 95% CIs** — CTRPv2 inclusion shows no tissue ($\chi^2=13.35, p=0.647$), response ($p=0.782$), or RNA PC1–5 bias (all $p \ge 0.076$) and slightly harder absolute `Dual` ρ (`0.6002` included vs `0.6323` excluded). At 92 wells, `16pt×1rep − 8pt×2rep` is indistinguishable for `Dual` (`ΔNDCG +0.0004 [-0.0008, +0.0017]`, `Δρ +0.0023 [-0.0012, +0.0060]`) and significantly favors `16pt×1rep` for `AnchorOnly` ρ (`+0.0073 [+0.0011, +0.0140]`). On `GDSC2`, 76.2% of the `Reduced-3pt − Published-anchor` ρ gap (`-0.0836`) arises from raw trapezoidal reconstruction (`-0.0637`), not 7pt→3pt thinning (`-0.0199`), while `NDCG@5` stays non-inferior (`-0.0013 [-0.0025, 0.0000]`).<br>
**Verdict** — All E2 Top-5 compression conclusions hold without selection-bias distortion; reporting must explicitly separate Top-5 recommendation preservation from within-drug sensitivity discrimination and endpoint-reconstruction differences.<br>
**Next decision** — Incorporate all three verified audit tables directly into Paper A (`MANUSCRIPT_DRAFT.md`) and `CLAIMS_TO_EVIDENCE.md`.

# E2 Zero-Retraining Post-Processing Audit (`Paper A`)

- **Frozen sources**: `research/nextgen-h1-v2` (`fa64b590a40b4d4c34a9b7b234a3a76c363ae322`) and `research/followup-h1-e2` (`37d4f290ce50ec3d588d7471f092b008a9771666`).
- **Model refits**: `0`.
- **Replay parity vs archived `E2_METRICS.tsv`**: `max_abs_diff = 4.879e-12` (exact machine parity across all screens, arms, conditions, metrics, and 95% CIs; see [e2_posthoc_audit_receipt.json](file:///home/gsun/work/vc_liver/paper_a_h1_anchor/tables/e2_posthoc_audit_receipt.json)).
- **Generated tables**:
  - [E2_CTRPV2_INCLUDED_VS_EXCLUDED_PERF.tsv](file:///home/gsun/work/vc_liver/paper_a_h1_anchor/tables/E2_CTRPV2_INCLUDED_VS_EXCLUDED_PERF.tsv)
  - [E2_CTRPV2_INCLUDED_VS_EXCLUDED_TISSUES.tsv](file:///home/gsun/work/vc_liver/paper_a_h1_anchor/tables/E2_CTRPV2_INCLUDED_VS_EXCLUDED_TISSUES.tsv)
  - [E2_CTRPV2_LINEAGE_EXCLUSION_AUDIT.tsv](file:///home/gsun/work/vc_liver/paper_a_h1_anchor/tables/E2_CTRPV2_LINEAGE_EXCLUSION_AUDIT.tsv)
  - [E2_POSTHOC_PAIRED_CONTRASTS.tsv](file:///home/gsun/work/vc_liver/paper_a_h1_anchor/tables/E2_POSTHOC_PAIRED_CONTRASTS.tsv)

---

## 1. CTRPv2 Support Selection-Bias Audit (`n=271` Included vs `n=351` Excluded)

### 1.1 Exact Mutually Exclusive Exclusion Breakdown (`n=351 / 622`, 56.4%)
| Exclusion category (hierarchical across fold K5 union) | Excluded lineages | Share of excluded | Share of all 622 |
|---|---:|---:|---:|
| Incomplete or non-16pt post-QC locked dose grid (`incomplete_or_non16pt_curve_qc`) | 322 | 91.7% | 51.8% |
| Complete 16pt grid but single technical replicate only (`single_rep_only_not_2rep`) | 23 | 6.6% | 3.7% |
| Raw well key unmatched despite native registration (`raw_well_key_unmatched`) | 6 | 1.7% | 1.0% |
| Missing native K5 registration (`missing_native_k5_anchor`) | 0 | 0.0% | 0.0% |
| **Total excluded** | **351** | **100.0%** | **56.4%** |

### 1.2 Covariate & Metadata Balance (`Included n=271` vs `Excluded n=351`)
- **Tissue distribution** (all tissues with `n ≥ 10`, remaining grouped): $\chi^2 = 13.346$, $\text{df} = 16$, $p = 0.647$ — no lineage-type enrichment.
- **Query drug-sensitivity mean** (`y_mean`, negative native AUC): included `-11.065` vs excluded `-10.979`, Mann-Whitney $p = 0.782$.
- **Basal RNA state (`17,871` genes, top 5 PCs)**: `PC1` SMD `-0.089` ($p=0.461$), `PC2` SMD `-0.164` ($p=0.076$), `PC3` SMD `+0.043` ($p=0.445$), `PC4` SMD `+0.082` ($p=0.264$), `PC5` SMD `+0.023` ($p=0.866$) — all `|SMD| < 0.17` and non-significant.

### 1.3 Archived Frozen `H1-v2` (`K=5`) Performance Across Subsets
| CTRPv2 Subset (`n`) | Arm / Contrast | NDCG@5 [95% CI] | Precision@5 | Within-drug ρ [95% CI] | Interaction ρ |
|---|---|---:|---:|---:|---:|
| All (`622`) | `B1 (RNA-only)` | 0.9504 [0.9461, 0.9547] | 0.6483 | 0.4663 [0.4319, 0.4973] | 0.4175 |
| All (`622`) | `H1-v2-AnchorOnly` | 0.9474 [0.9429, 0.9518] | 0.6371 | 0.5500 [0.5232, 0.5719] | 0.3807 |
| All (`622`) | `H1-v2-Dual` | 0.9556 [0.9518, 0.9592] | 0.6607 | 0.6213 [0.5996, 0.6383] | 0.5068 |
| All (`622`) | **`Dual − B1`** | **+0.0052 [+0.0028, +0.0076]** | **+0.0124** | **+0.1550 [+0.1305, +0.1803]** | **+0.0893** |
| Included (`271`) | `B1 (RNA-only)` | 0.9488 [0.9408, 0.9558] | 0.6473 | 0.4602 [0.4029, 0.5036] | 0.4081 |
| Included (`271`) | `H1-v2-AnchorOnly` | 0.9433 [0.9343, 0.9510] | 0.6289 | 0.5178 [0.4727, 0.5510] | 0.3643 |
| Included (`271`) | `H1-v2-Dual` | 0.9548 [0.9484, 0.9605] | 0.6594 | 0.6002 [0.5620, 0.6234] | 0.4986 |
| Included (`271`) | **`Dual − B1`** | **+0.0060 [+0.0023, +0.0097]** | **+0.0121** | **+0.1400 [+0.1024, +0.1847]** | **+0.0905** |
| Excluded (`351`) | `B1 (RNA-only)` | 0.9512 [0.9460, 0.9561] | 0.6466 | 0.4641 [0.4137, 0.5035] | 0.4190 |
| Excluded (`351`) | `H1-v2-AnchorOnly` | 0.9498 [0.9446, 0.9544] | 0.6393 | 0.5660 [0.5300, 0.5937] | 0.3893 |
| Excluded (`351`) | `H1-v2-Dual` | 0.9560 [0.9512, 0.9604] | 0.6613 | 0.6323 [0.6003, 0.6528] | 0.5096 |
| Excluded (`351`) | **`Dual − B1`** | **+0.0048 [+0.0018, +0.0077]** | **+0.0146** | **+0.1682 [+0.1342, +0.2014]** | **+0.0906** |

> **Interpretation**: The complete-curve subset (`n=271`) is not an "easier" subpopulation; absolute `Dual` `within-drug ρ` is slightly lower in the included cohort (`0.6002` vs `0.6323`), while the incremental `Dual − B1` gains (`ΔNDCG@5 +0.0060` vs `+0.0048`; `Δinteraction +0.0905` vs `+0.0906`) are closely conserved across both partitions.

---

## 2. Equal-92-Well Direct Paired Allocation Audit (`CTRPv2`, `n=271`)

Compares two exact single-plate (92-well, including 12 controls) experimental designs for `K=5` anchors: **`Full-curve-1rep` (`16 doses × 1 replicate`)** minus **`Reduced-8pt` (`8 doses × 2 replicates`)**.

| Arm | ΔNDCG@5 [95% CI] | ΔPrecision@5 [95% CI] | ΔWithin-drug ρ [95% CI] | ΔOracle Regret [95% CI] |
|---|---:|---:|---:|---:|
| **`Dual (RNA+Anchor)`** | +0.00042 [−0.00078, +0.00165] | +0.00063 [−0.00448, +0.00609] | +0.00233 [−0.00122, +0.00599] | +0.00149 [−0.02043, +0.02354] |
| **`AnchorOnly`** | +0.00090 [−0.00025, +0.00229] | −0.00115 [−0.00692, +0.00500] | **+0.00729 [+0.00107, +0.01402]** | −0.00466 [−0.02734, +0.01552] |

> **Interpretation**: Under `Dual`, 16pt×1rep and 8pt×2rep are statistically indistinguishable across every ranking and correlation metric (so 8pt×2rep can be chosen when operational duplicate-well QC redundancy is preferred, or 16pt×1rep when fine IC50/curve resolution is prioritized). Under `AnchorOnly` (no RNA), investing the 92 wells into finer dose density (`16pt×1rep`) yields a statistically significant `+0.0073 [+0.0011, +0.0140]` gain in within-drug sensitivity correlation over `8pt×2rep`.

---

## 3. Direct Paired Decomposition Against `Published-anchor` (`Dual`, Study Level)

| Screen (`n`) | Condition − `Published-anchor` | ΔNDCG@5 [95% CI] | ΔPrecision@5 [95% CI] | ΔWithin-drug ρ [95% CI] |
|---|---|---:|---:|---:|
| CTRPv2 (`271`) | `Full-curve` (172w) *(reconstruction only)* | −0.00022 [−0.00144, +0.00098] | +0.00355 [−0.00139, +0.00881] | −0.00170 [−0.00572, +0.00207] |
| CTRPv2 (`271`) | `Full-curve-1rep` (92w) | −0.00022 [−0.00146, +0.00097] | +0.00349 [−0.00188, +0.00919] | −0.00133 [−0.00585, +0.00320] |
| CTRPv2 (`271`) | `Reduced-8pt` (92w) | −0.00064 [−0.00196, +0.00073] | +0.00286 [−0.00258, +0.00831] | −0.00366 [−0.00809, +0.00068] |
| CTRPv2 (`271`) | `Reduced-6pt` (72w) | −0.00096 [−0.00233, +0.00044] | −0.00304 [−0.01050, +0.00425] | −0.00732 [−0.01274, −0.00242] |
| CTRPv2 (`271`) | `Reduced-3pt` (42w) | −0.00271 [−0.00493, −0.00045] | −0.00712 [−0.01726, +0.00319] | −0.02102 [−0.03119, −0.01135] |
| CTRPv2 (`271`) | `Single-dose` (22w) | −0.00020 [−0.00218, +0.00180] | +0.00468 [−0.00522, +0.01419] | −0.02747 [−0.03638, −0.01821] |
| GDSC2 (`679`) | `Full-curve` (47w) *(reconstruction only)* | −0.00080 [−0.00187, +0.00018] | −0.00302 [−0.00754, +0.00152] | **−0.06370 [−0.07537, −0.05198]** |
| GDSC2 (`679`) | `Reduced-6pt` (42w) | −0.00057 [−0.00154, +0.00037] | −0.00237 [−0.00677, +0.00169] | −0.06321 [−0.07489, −0.05186] |
| GDSC2 (`679`) | `Reduced-3pt` (27w) | −0.00127 [−0.00249, +0.00000] | −0.00297 [−0.00802, +0.00203] | **−0.08361 [−0.09652, −0.07086]** |
| GDSC2 (`679`) | `Single-dose` (17w) | −0.00145 [−0.00263, −0.00042] | −0.00890 [−0.01426, −0.00387] | −0.07793 [−0.09389, −0.06218] |

> **Interpretation**: On `CTRPv2`, raw-well trapezoidal reconstruction introduces virtually zero shift (`Δρ -0.0017`, `ΔNDCG -0.0002`), and both 92-well designs (`Full-curve-1rep`, `Reduced-8pt`) remain statistically indistinguishable from `Published-anchor` on ALL metrics. On `GDSC2`, Top-5 recommendation (`NDCG@5`, `Precision@5`) remains non-inferior even against `Published-anchor` down to 27 wells (`Reduced-3pt: ΔNDCG -0.0013`), whereas **76.2% (`-0.0637` of `-0.0836`) of the within-drug ρ drop comes from trapezoidal integration of raw Glo wells versus published multi-plate nonlinear curve fitting**, and only **23.8% (`-0.0199`)** comes from thinning 7 points down to 3 points.
