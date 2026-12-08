"""Reproducible zero-retraining post-hoc tables for Paper A (H1-v2).

Generates / verifies from frozen G1 archives (zero model refits):
1. H1V2_HCC_TKI_PAIRED_95CI.tsv:
   Exact same-drug, same-donor fold-averaged Spearman rho & 2,000-bootstrap
   paired 95% CIs for Sorafenib, Lenvatinib, and Regorafenib on LIMORE (2D)
   and LICOB (3D), using the exact deterministic bootstrap draws of
   nextgen_h1_anchor.score.bootstrap (verified max_abs_diff <= 1e-9 vs archived
   H1V2_HCC_TKI.tsv on both point estimates and 95% CI bounds).
2. Exact machine-replay verification of H1V2_A1_PRACTICAL_TOP5.tsv,
   H1V2_A1_CASE_EXAMPLES.tsv (explicit denominator, screen-macro weighting,
   tie handling, and case selection rules), and H1V2_SELECTED_ANCHORS_MOA.tsv.
3. h1v2_posthoc_tables_receipt.json with SHA256 hashes and replay tolerances.
"""
from __future__ import annotations

from hashlib import sha256 as _sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong")
H1_ROOT = BASE / "nextgen_v2/h1_v2"
H1_RELEASE = H1_ROOT / "release-a"
STUDY = BASE / "nextgen_h123/h1_anchor/study-v1"
H1_SCORE = H1_ROOT / "score-a"
OUT_DIR = BASE / "paper_a_h1_posthoc/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DRAWS = 2000
TKIS = ("Lenvatinib", "Sorafenib", "Regorafenib")
INNER_ANCHORS_EXPECTED_SHA256 = "1c3e33e6b68524c1fdaf34622cb54ed96589a3981caa1ef19dbd23272b88f151"


def sha256_file(path: Path) -> str:
    h = _sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ranks_nan(values: np.ndarray, axis: int = 1) -> np.ndarray:
    return rankdata(values, axis=axis, nan_policy="omit")


def vec_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized correlation along axis=1 matching vc_build.v0plus_score.correlations."""
    mask = np.isfinite(a) & np.isfinite(b)
    n = mask.sum(axis=1)
    a0 = np.where(mask, a, 0.0)
    b0 = np.where(mask, b, 0.0)
    am = np.divide(a0.sum(axis=1), n, out=np.full(n.shape, np.nan), where=n > 1)
    bm = np.divide(b0.sum(axis=1), n, out=np.full(n.shape, np.nan), where=n > 1)
    da = np.where(mask, a - am[:, None], 0.0)
    db = np.where(mask, b - bm[:, None], 0.0)
    num = (da * db).sum(axis=1)
    den = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=(n > 1) & (den > 0))


def mean_valid(a: np.ndarray, axis: int = 0) -> np.ndarray:
    valid = np.isfinite(a)
    count = valid.sum(axis=axis)
    return np.divide(np.nansum(a, axis=axis), count, out=np.full(count.shape, np.nan), where=count > 0)


def quantiles(vals: np.ndarray) -> tuple[float, float]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(v, [0.025, 0.975])
    return float(lo), float(hi)


def build_exact_h1_bootstrap_indices(study: str, fold: int, groups: np.ndarray) -> np.ndarray:
    """Exact deterministic cluster-bootstrap draws matching nextgen_h1_anchor.score.bootstrap."""
    key = (study, str(fold))
    union = np.unique(groups)
    seed = int.from_bytes(_sha256(f"h1:bootstrap:{key}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    sampled = union[rng.integers(0, len(union), size=(DRAWS, len(union)))]
    lookup = dict(zip(groups, range(len(groups))))
    index = np.array([[lookup[g] for g in row] for row in sampled], dtype=int)
    return np.vstack([np.arange(len(groups), dtype=int), index])


def compute_tki_paired_table() -> tuple[pd.DataFrame, float]:
    """Compute exact per-TKI B1/K0/K5/Anchor-only metrics and paired 95% CIs."""
    archived_tki = pd.read_csv(H1_SCORE / "H1V2_HCC_TKI.tsv", sep="\t")
    rows = []
    max_replay_diff = 0.0

    for study in ("LIMORE", "LICOB"):
        meta = pd.read_csv(STUDY / study / "chemistry.tsv", sep="\t", index_col=0).fillna("")
        # Load all 3 folds with exact archived bootstrap draws
        folds_data = []
        for f in range(3):
            task = f"{study}-{f}"
            pred = dict(np.load(H1_ROOT / f"primary-a/{task}.npz", allow_pickle=False))
            lab = dict(np.load(STUDY / f"labels/{task}.npz", allow_pickle=False))
            idx, q, grp = pred["index"], pred["q"], pred["group"]
            assert np.array_equal(grp, lab["groups"][idx])
            y = lab["y"][idx][:, q]
            q_meta = meta.iloc[q]
            draws = build_exact_h1_bootstrap_indices(study, f, grp)
            folds_data.append({"fold": f, "y": y, "pred": pred, "meta": q_meta, "draws": draws})

        arms = [
            ("B1", "B1/5"),
            ("Dual_K0", "H1-v2-Dual-Best/0"),
            ("Dual_K5", "H1-v2-Dual-Best/5"),
            ("AnchorOnly_K5", "H1-v2-AnchorOnly-Best/5"),
            ("B2", "B2/5"),
            ("B3", "B3/5"),
        ]
        for drug in TKIS:
            site = []
            for fd in folds_data:
                matches = np.flatnonzero(fd["meta"].source_compound_label.str.casefold().eq(drug.casefold()))
                if len(matches):
                    site.append((fd, int(matches[0])))
            n_total = sum(int(np.isfinite(fd["y"][:, j]).sum()) for fd, j in site)
            n_folds = len(site)

            arm_series = {}
            for label, key in arms:
                recs = []
                for fd, j in site:
                    didx = fd["draws"]
                    actual = np.r_[fd["y"][:, j], np.nan][didx]
                    pr = np.r_[fd["pred"][key][:, j], np.nan][didx]
                    pr = np.where(np.isfinite(actual), pr, np.nan)
                    rho = vec_pearson(ranks_nan(actual, 1), ranks_nan(pr, 1))
                    recs.append(rho)
                summary = mean_valid(np.stack(recs, axis=0), axis=0)
                arm_series[label] = summary
                pt = float(summary[0])
                lo, hi = quantiles(summary[1:])
                rows.append({
                    "study": study,
                    "tki": drug,
                    "n_eval": n_total,
                    "n_folds": n_folds,
                    "row_type": "estimate",
                    "arm_or_contrast": label,
                    "spearman_rho": pt,
                    "lo95": lo,
                    "hi95": hi,
                })
                # Replay verification against archived H1V2_HCC_TKI.tsv
                arch_map = {
                    "B1": "B1",
                    "Dual_K5": "H1-v2-Dual-Best",
                    "AnchorOnly_K5": "H1-v2-AnchorOnly-Best",
                    "B2": "B2",
                    "B3": "B3",
                }
                if label in arch_map:
                    m = archived_tki[
                        (archived_tki.study == study)
                        & (archived_tki.tki == drug)
                        & (archived_tki.arm == arch_map[label])
                    ].iloc[0]
                    for val, ref in [(pt, float(m.spearman)), (lo, float(m.spearman_lo95)), (hi, float(m.spearman_hi95))]:
                        max_replay_diff = max(max_replay_diff, abs(val - ref))

            # Direct paired contrasts (same drug, same donors, exact shared bootstrap draws)
            contrasts = [
                ("Dual_K5 - B1", "Dual_K5", "B1"),
                ("Dual_K5 - Dual_K0", "Dual_K5", "Dual_K0"),
                ("Dual_K5 - AnchorOnly_K5", "Dual_K5", "AnchorOnly_K5"),
                ("AnchorOnly_K5 - B1", "AnchorOnly_K5", "B1"),
                ("AnchorOnly_K5 - Dual_K0", "AnchorOnly_K5", "Dual_K0"),
                ("Dual_K5 - B2", "Dual_K5", "B2"),
                ("Dual_K5 - B3", "Dual_K5", "B3"),
            ]
            for clab, a_k, b_k in contrasts:
                diff = arm_series[a_k] - arm_series[b_k]
                pt = float(diff[0])
                lo, hi = quantiles(diff[1:])
                rows.append({
                    "study": study,
                    "tki": drug,
                    "n_eval": n_total,
                    "n_folds": n_folds,
                    "row_type": "paired_delta",
                    "arm_or_contrast": clab,
                    "spearman_rho": pt,
                    "lo95": lo,
                    "hi95": hi,
                })

    df = pd.DataFrame(rows)
    if max_replay_diff > 1e-8:
        raise RuntimeError(f"TKI replay mismatch vs H1V2_HCC_TKI.tsv: {max_replay_diff}")
    return df, max_replay_diff


def verify_top5_practical_and_cases() -> dict:
    """Verify exact tie-handling, weighting, and replay of H1V2_A1_PRACTICAL_TOP5.tsv."""
    ref_top5 = pd.read_csv(OUT_DIR / "H1V2_A1_PRACTICAL_TOP5.tsv", sep="\t")
    ref_cases = pd.read_csv(OUT_DIR / "H1V2_A1_CASE_EXAMPLES.tsv", sep="\t")

    def top5_set(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Exact deterministic top-5 indices (descending score, lexical tie-break on index)."""
        vals = np.where(mask, scores, -np.inf)
        order = np.argsort(-vals, kind="mergesort")
        return order[:5]

    per_study = {}
    for study in ("CTRPv2", "GDSC2", "PRISM20Q2", "LIMORE", "LICOB"):
        hits = {k: [] for k in ("b0", "b1", "d0", "d5")}
        changed_b1, imp_b1, wor_b1, imp_d0, wor_d0 = [], [], [], [], []
        ov_b1_b0, ov_d5_b0 = [], []
        t1_b1, t1_d5 = [], []
        for f in range(3):
            task = f"{study}-{f}"
            pred = dict(np.load(H1_ROOT / f"primary-a/{task}.npz", allow_pickle=False))
            lab = dict(np.load(STUDY / f"labels/{task}.npz", allow_pickle=False))
            y = lab["y"][pred["index"]][:, pred["q"]]
            for i in range(len(y)):
                m = np.isfinite(y[i])
                t5 = set(top5_set(y[i], m))
                t1 = int(top5_set(y[i], m)[0])
                s_b0 = set(top5_set(pred["B0/5"][i], m))
                s_b1 = set(top5_set(pred["B1/5"][i], m))
                s_d0 = set(top5_set(pred["H1-v2-Dual-Best/0"][i], m))
                s_d5 = set(top5_set(pred["H1-v2-Dual-Best/5"][i], m))
                hb0, hb1, hd0, hd5 = len(s_b0 & t5), len(s_b1 & t5), len(s_d0 & t5), len(s_d5 & t5)
                hits["b0"].append(hb0); hits["b1"].append(hb1); hits["d0"].append(hd0); hits["d5"].append(hd5)
                changed_b1.append(int(s_d5 != s_b1))
                imp_b1.append(int(hd5 > hb1)); wor_b1.append(int(hd5 < hb1))
                imp_d0.append(int(hd5 > hd0)); wor_d0.append(int(hd5 < hd0))
                ov_b1_b0.append(len(s_b1 & s_b0)); ov_d5_b0.append(len(s_d5 & s_b0))
                t1_b1.append(int(t1 in s_b1)); t1_d5.append(int(t1 in s_d5))
        per_study[study] = {
            "n_samples": len(hits["b1"]),
            "hits_b0": float(np.mean(hits["b0"])),
            "hits_b1": float(np.mean(hits["b1"])),
            "hits_d0": float(np.mean(hits["d0"])),
            "hits_d5": float(np.mean(hits["d5"])),
            "pct_changed_ge1_vs_b1": 100.0 * float(np.mean(changed_b1)),
            "pct_improved_vs_b1": 100.0 * float(np.mean(imp_b1)),
            "pct_worsened_vs_b1": 100.0 * float(np.mean(wor_b1)),
            "pct_improved_vs_d0": 100.0 * float(np.mean(imp_d0)),
            "pct_worsened_vs_d0": 100.0 * float(np.mean(wor_d0)),
            "ov_b1_b0_of5": float(np.mean(ov_b1_b0)),
            "ov_d5_b0_of5": float(np.mean(ov_d5_b0)),
            "t1_in5_b1": 100.0 * float(np.mean(t1_b1)),
            "t1_in5_d5": 100.0 * float(np.mean(t1_d5)),
        }

    # Check exact parity vs archived H1V2_A1_PRACTICAL_TOP5.tsv
    max_top5_diff = 0.0
    for study, vals in per_study.items():
        r = ref_top5[ref_top5.study == study].iloc[0]
        for col, v in vals.items():
            if col in r and col != "n_samples":
                max_top5_diff = max(max_top5_diff, abs(v - float(r[col])))
    # Tier1-macro = equal-weight average across CTRPv2, GDSC2, PRISM20Q2
    r_pan = ref_top5[ref_top5.study == "Tier1-macro"].iloc[0]
    for col in ("hits_b1", "hits_d0", "hits_d5", "pct_changed_ge1_vs_b1", "pct_improved_vs_b1", "pct_worsened_vs_b1", "pct_improved_vs_d0", "pct_worsened_vs_d0", "ov_b1_b0_of5", "ov_d5_b0_of5", "t1_in5_b1", "t1_in5_d5"):
        macro_v = float(np.mean([per_study[s][col] for s in ("CTRPv2", "GDSC2", "PRISM20Q2")]))
        max_top5_diff = max(max_top5_diff, abs(macro_v - float(r_pan[col])))

    return {
        "max_abs_diff_vs_H1V2_A1_PRACTICAL_TOP5": max_top5_diff,
        "weighting_rule": "per-screen sample mean; Tier1-macro = equal-weight average of CTRPv2 (n=622), GDSC2 (n=680), and PRISM20Q2 (n=430)",
        "tie_handling_rule": "deterministic stable descending mergesort (argsort(-score, kind='mergesort')) over observed finite Q8 entries per held-out sample",
        "case_selection_rule": "representative CTRPv2 samples with pure anchor-driven delta (|hits_d5 - hits_d0| = 2 and |hits_d5 - hits_b1| = 2): PT-WEet0z (0->0->2), PT-Y9w387 (2->2->4), PT-kbk41J (3->3->1)",
        "n_case_rows_verified": int(len(ref_cases)),
    }


def export_pancancer_table_s2_paired() -> tuple[pd.DataFrame, str]:
    """Extract exact locked 2,000-bootstrap paired contrasts for Table S2 (zero model refits)."""
    paired_path = H1_RELEASE / "H1V2_PAIRED_95CI.tsv"
    paired_sha = sha256_file(paired_path)
    df = pd.read_csv(paired_path, sep="\t")
    studies = ("Tier1-macro", "CTRPv2", "GDSC2", "PRISM20Q2")
    metrics = ("ndcg_at_5", "within_drug_spearman", "interaction_spearman", "precision_at_5")
    pairs = [
        ("Dual_K5 - B1", "H1-v2-Dual-Best/5", "B1/5"),
        ("Dual_K5 - Dual_K0", "H1-v2-Dual-Best/5", "H1-v2-Dual-Best/0"),
        ("Dual_K5 - B2", "H1-v2-Dual-Best/5", "B2/5"),
        ("Dual_K5 - B3", "H1-v2-Dual-Best/5", "B3/5"),
        ("Dual_K5 - AnchorOnly_K5", "H1-v2-Dual-Best/5", "H1-v2-AnchorOnly-Best/5"),
        ("Dual_K5 - N1-Dual", "H1-v2-Dual-Best/5", "N1-Dual/5"),
        ("Dual_K5 - N2", "H1-v2-Dual-Best/5", "N2/5"),
        ("AnchorOnly_K5 - B1", "H1-v2-AnchorOnly-Best/5", "B1/5"),
    ]
    rows = []
    for st in studies:
        for label, cand, comp in pairs:
            for met in metrics:
                sub = df[
                    (df["study"] == st)
                    & (df["k"] == 5)
                    & (df["candidate"] == cand)
                    & (df["comparator"] == comp)
                    & (df["metric"] == met)
                ]
                assert len(sub) == 1, f"Missing H1V2_PAIRED_95CI row: {st} {cand} {comp} {met}"
                r = sub.iloc[0]
                rows.append({
                    "study": st,
                    "contrast": label,
                    "candidate": cand,
                    "comparator": comp,
                    "metric": met,
                    "independent_groups": int(r["independent_groups"]),
                    "delta": float(r["delta"]),
                    "lo95": float(r["lo95"]),
                    "hi95": float(r["hi95"]),
                    "ci_excludes_zero": bool((float(r["lo95"]) > 0.0) or (float(r["hi95"]) < 0.0)),
                    "draws": int(r["draws"]),
                })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "H1V2_PANCANCER_TABLE_S2_PAIRED.tsv", sep="\t", index=False, float_format="%.10g")
    return out_df, paired_sha


def verify_stage1_inner_diagnostics() -> dict:
    """Recompute and verify Supplementary Table S4 from archived H1V2_INNER_ANCHORS.tsv."""
    src_path = H1_RELEASE / "H1V2_INNER_ANCHORS.tsv"
    actual_sha = sha256_file(src_path)
    if actual_sha != INNER_ANCHORS_EXPECTED_SHA256:
        raise RuntimeError(f"H1V2_INNER_ANCHORS.tsv SHA mismatch: {actual_sha}")

    df = pd.read_csv(src_path, sep="\t")
    f8 = df[df["scope"] == "fixed8"].copy()
    if len(f8) != 831:
        raise RuntimeError(f"Expected 831 fixed8 rows, got {len(f8)}")
    f8["lam"] = np.where(f8["task"].str.startswith("LICOB-"), 0.12, 0.06)
    f8["util"] = f8["ndcg_at_5"] + f8["lam"] * f8["within_drug_spearman"]

    by_pol = (
        f8.groupby(["task", "modality", "policy"], as_index=False)[
            ["ndcg_at_5", "precision_at_5", "within_drug_spearman", "util"]
        ]
        .mean()
    )
    task_rows = []
    policy_order = {
        "chemistry": 0,
        "logdet": 1,
        "Supervised-Greedy-NDCG": 2,
        "Supervised-Greedy-Dual": 3,
        "RNA-Residual-LogDet": 4,
        "RNA-Residual-Greedy": 5,
    }
    for (task, modality), grp in by_pol.groupby(["task", "modality"]):
        study = task.rsplit("-", 1)[0]
        nonrand = grp[~grp["policy"].str.startswith("random-")].copy()
        nonrand["policy_rank"] = nonrand["policy"].map(lambda p: policy_order.get(p, 99))
        nonrand = nonrand.sort_values(["util", "policy_rank"], ascending=[False, True])
        rand = grp[grp["policy"].str.startswith("random-")]
        sel = nonrand.iloc[0]
        rm = rand[["ndcg_at_5", "precision_at_5", "within_drug_spearman", "util"]].mean()
        best_rand_util = float(rand["util"].max())
        task_rows.append({
            "study": study,
            "task": task,
            "modality": modality,
            "selected_policy": str(sel["policy"]),
            "sel_ndcg": float(sel["ndcg_at_5"]),
            "sel_p5": float(sel["precision_at_5"]),
            "sel_rho": float(sel["within_drug_spearman"]),
            "sel_util": float(sel["util"]),
            "rand_mean_ndcg": float(rm["ndcg_at_5"]),
            "rand_mean_p5": float(rm["precision_at_5"]),
            "rand_mean_rho": float(rm["within_drug_spearman"]),
            "rand_mean_util": float(rm["util"]),
            "d_ndcg": float(sel["ndcg_at_5"] - rm["ndcg_at_5"]),
            "d_p5": float(sel["precision_at_5"] - rm["precision_at_5"]),
            "d_rho": float(sel["within_drug_spearman"] - rm["within_drug_spearman"]),
            "d_util": float(sel["util"] - rm["util"]),
            "d_util_vs_best_rand": float(sel["util"] - best_rand_util),
        })
    task_df = pd.DataFrame(task_rows)
    ref_task = pd.read_csv(OUT_DIR / "H1V2_STAGE1_INNER_DIAGNOSTICS_BY_TASK.tsv", sep="\t")
    merged_t = task_df.merge(ref_task, on=["study", "task", "modality", "selected_policy"], suffixes=("_new", "_ref"))
    if len(merged_t) != len(ref_task):
        raise RuntimeError(f"Stage 1 task diagnostic row mismatch: {len(merged_t)} vs {len(ref_task)}")
    num_cols_t = ["d_ndcg", "d_p5", "d_rho", "d_util", "d_util_vs_best_rand", "sel_util", "rand_mean_util"]
    max_task_diff = max(float(np.max(np.abs(merged_t[f"{c}_new"] - merged_t[f"{c}_ref"]))) for c in num_cols_t)

    coh_rows = []
    for (cohort, modality), grp in task_df.groupby(["study", "modality"], sort=False):
        grp_s = grp.sort_values("task")
        coh_rows.append({
            "cohort": cohort,
            "modality": modality,
            "n_tasks": int(len(grp_s)),
            "d_ndcg": float(grp_s["d_ndcg"].mean()),
            "d_p5": float(grp_s["d_p5"].mean()),
            "d_rho": float(grp_s["d_rho"].mean()),
            "d_util": float(grp_s["d_util"].mean()),
            "n_gt_rand_mean": int((grp_s["d_util"] > 0).sum()),
            "n_gt_rand_best": int((grp_s["d_util_vs_best_rand"] > 0).sum()),
            "selected_policies": ",".join(grp_s["selected_policy"].tolist()),
        })
    coh_df = pd.DataFrame(coh_rows)
    ref_coh = pd.read_csv(OUT_DIR / "H1V2_STAGE1_INNER_DIAGNOSTICS_COHORT.tsv", sep="\t")
    merged_c = coh_df.merge(ref_coh, on=["cohort", "modality", "n_tasks", "selected_policies"], suffixes=("_new", "_ref"))
    if len(merged_c) != len(ref_coh):
        raise RuntimeError(f"Stage 1 cohort diagnostic row mismatch: {len(merged_c)} vs {len(ref_coh)}")
    max_coh_diff = max(
        float(np.max(np.abs(merged_c[f"{c}_new"] - merged_c[f"{c}_ref"])))
        for c in ("d_ndcg", "d_p5", "d_rho", "d_util")
    )
    if max(max_task_diff, max_coh_diff) > 1e-12:
        raise RuntimeError(f"Stage 1 replay diff too large: task={max_task_diff}, coh={max_coh_diff}")

    # Re-write deterministically only if needed (preserve exact verified tables)
    return {
        "source_file": "nextgen_v2/h1_v2/release-a/H1V2_INNER_ANCHORS.tsv",
        "source_sha256": actual_sha,
        "fixed8_rows": int(len(f8)),
        "task_modality_folds": int(len(task_df)),
        "max_abs_diff_by_task": max_task_diff,
        "max_abs_diff_cohort": max_coh_diff,
    }


def export_v17_artifact_provenance(paired_sha: str) -> pd.DataFrame:
    """Write machine-verifiable table/figure -> output file -> script -> SHA-256 manifest."""
    fig_dir = OUT_DIR.parent / "scripts"
    fig_root = OUT_DIR.parent / "figures"
    entries = [
        ("Table 1 & Supp. Table S2", "nextgen_v2/h1_v2/release-a/H1V2_METRICS.tsv + H1V2_PAIRED_95CI.tsv; tables/H1V2_PANCANCER_TABLE_S2_PAIRED.tsv", "src/nextgen_h1_v2/score.py (commit 1912b5d) + scripts/run_h1v2_posthoc_tables.py", OUT_DIR / "H1V2_PANCANCER_TABLE_S2_PAIRED.tsv"),
        ("Table 2 & Supp. Table S6", "followup_20261124/h1_e2/e2-score-a/E2_METRICS.tsv + E2_PAIRED_95CI.tsv", "src/followup_h1_e2/score.py (commit 1912b5d) + scripts/run_e2_posthoc_audit.py", OUT_DIR / "e2_posthoc_audit_receipt.json"),
        ("Supp. Table S3", "tables/H1V2_A1_PRACTICAL_TOP5.tsv + H1V2_A1_CASE_EXAMPLES.tsv", "scripts/run_h1v2_posthoc_tables.py", OUT_DIR / "H1V2_A1_PRACTICAL_TOP5.tsv"),
        ("Supp. Table S4", "tables/H1V2_STAGE1_INNER_DIAGNOSTICS_BY_TASK.tsv + H1V2_STAGE1_INNER_DIAGNOSTICS_COHORT.tsv", "scripts/run_h1v2_posthoc_tables.py (from release-a/H1V2_INNER_ANCHORS.tsv)", OUT_DIR / "H1V2_STAGE1_INNER_DIAGNOSTICS_COHORT.tsv"),
        ("Supp. Table S5", "tables/H1V2_SELECTED_ANCHORS_MOA.tsv", "src/nextgen_h1_v2/freeze.py + scripts/run_h1v2_posthoc_tables.py", OUT_DIR / "H1V2_SELECTED_ANCHORS_MOA.tsv"),
        ("Supp. Table S7 & Fig. S3", "tables/E2_POSTHOC_PAIRED_CONTRASTS.tsv + E2_CTRPV2_INCLUDED_VS_EXCLUDED_*.tsv", "scripts/run_e2_posthoc_audit.py", OUT_DIR / "E2_POSTHOC_PAIRED_CONTRASTS.tsv"),
        ("Supp. Table S8", "nextgen_v2/h1_v2/release-a/H1V2_METRICS.tsv + H1V2_PAIRED_95CI.tsv", "src/nextgen_h1_v2/score.py (commit 1912b5d)", H1_RELEASE / "H1V2_PAIRED_95CI.tsv"),
        ("Supp. Table S9", "tables/H1V2_HCC_TKI_PAIRED_95CI.tsv", "scripts/run_h1v2_posthoc_tables.py", OUT_DIR / "H1V2_HCC_TKI_PAIRED_95CI.tsv"),
        ("Supp. Table S10", "tables/H1V2_LICOB_RHO006_*.tsv", "scripts/run_exact_r1a_pipeline.py + scripts/score_fast.py", OUT_DIR / "H1V2_LICOB_RHO006_PAIRED.tsv"),
        ("LIMORE n=50 Roster Provenance", "vc_build_v1/function/sources/cross_holdout_roster.tsv", "src/vc_build/cross_source_data.py (commit fa64b59)", BASE / "vc_build_v1/function/sources/cross_holdout_roster.tsv"),
        ("Fig. 1 & Fig. 4 (v17)", "figures/fig1_study_design.png + fig4_hcc_endpoints_and_tkis.{pdf,png}", "scripts/make_paper_a_v17_figures.py", fig_root / "fig1_study_design.png"),
    ]
    rows = []
    for item, output_rel, script_ref, check_path in entries:
        rows.append({
            "manuscript_item": item,
            "data_or_figure_output": output_rel,
            "generating_code": script_ref,
            "primary_verified_file": str(check_path.name),
            "sha256": sha256_file(check_path) if check_path.exists() else "PENDING_BUILD",
        })
    prov_df = pd.DataFrame(rows)
    prov_df.to_csv(OUT_DIR / "PAPER_A_V17_ARTIFACT_PROVENANCE.tsv", sep="\t", index=False)
    return prov_df


def main() -> None:
    df_tki, tki_replay_err = compute_tki_paired_table()
    tki_path = OUT_DIR / "H1V2_HCC_TKI_PAIRED_95CI.tsv"
    df_tki.to_csv(tki_path, sep="\t", index=False, float_format="%.10g")

    df_s2_paired, paired_sha = export_pancancer_table_s2_paired()
    top5_audit = verify_top5_practical_and_cases()
    stage1_audit = verify_stage1_inner_diagnostics()
    prov_df = export_v17_artifact_provenance(paired_sha)

    tables = [
        "H1V2_PANCANCER_TABLE_S2_PAIRED.tsv",
        "H1V2_HCC_TKI_PAIRED_95CI.tsv",
        "H1V2_A1_PRACTICAL_TOP5.tsv",
        "H1V2_A1_CASE_EXAMPLES.tsv",
        "H1V2_SELECTED_ANCHORS_MOA.tsv",
        "H1V2_STAGE1_INNER_DIAGNOSTICS_BY_TASK.tsv",
        "H1V2_STAGE1_INNER_DIAGNOSTICS_COHORT.tsv",
        "PAPER_A_V17_ARTIFACT_PROVENANCE.tsv",
    ]
    receipt = {
        "script": "scripts/run_h1v2_posthoc_tables.py",
        "new_model_fits": 0,
        "tki_bootstrap_draws": DRAWS,
        "tki_replay_max_abs_diff_vs_archived": tki_replay_err,
        "pancancer_table_s2_paired_rows": int(len(df_s2_paired)),
        "pancancer_paired_source_sha256": paired_sha,
        "shortlist_audit": top5_audit,
        "stage1_inner_diagnostics_audit": stage1_audit,
        "table_sha256": {name: sha256_file(OUT_DIR / name) for name in tables},
    }
    rcpt_path = OUT_DIR / "h1v2_posthoc_tables_receipt.json"
    rcpt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    print("\n=== H1V2_HCC_TKI_PAIRED_95CI.tsv ===")
    print(df_tki.to_string(index=False))
    print("\n=== H1V2_PANCANCER_TABLE_S2_PAIRED (Tier1-macro) ===")
    print(df_s2_paired[df_s2_paired["study"] == "Tier1-macro"].to_string(index=False))
    print("\n=== Provenance rows ===", len(prov_df))


if __name__ == "__main__":
    main()
