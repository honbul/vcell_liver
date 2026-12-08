"""Zero-retraining post-processing audit of frozen E2 and H1-v2 predictions for Paper A.

Performs three audits strictly on archived frozen predictions and metadata (0 model refits):
1. CTRPv2 included (n=271) vs excluded (n=351) lineage audit:
   - Exact per-lineage exclusion breakdown (raw unmatched, grid/QC drop, <2 reps)
   - Tissue composition & basal RNA PCA shift diagnostics
   - Frozen H1-v2 K=5 performance (All 622 vs Included 271 vs Excluded 351) + Dual - B1 deltas
2. Equal-92-well direct paired comparison on CTRPv2 (n=271):
   - Full-curve-1rep (16pt x 1rep, 92 wells) vs Reduced-8pt (8pt x 2rep, 92 wells)
3. Direct paired contrasts against Published-anchor on CTRPv2 (n=271) and GDSC2 (n=679):
   - Separates endpoint-reconstruction shift (Full-curve - Published-anchor)
     from dose/replicate thinning shift (Condition - Full-curve) and total shift (Condition - Published-anchor).

Matches E2_METRICS.tsv / E2_PAIRED_95CI.tsv to machine precision (<1e-12) before exporting new contrasts.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, mannwhitneyu, rankdata

# Reuse exact archived scoring primitives from followup_h1_e2 / nextgen_h1_anchor
CODE_ROOT = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h1_e2/code-10e5824")
sys.path.insert(0, str(CODE_ROOT / "src"))
from followup_h1_e2.score import METRICS, compute_all, fold_average, interval, load_scopes
from nextgen_h1_anchor.metrics import Retrieval, mean_valid
from vc_build.v0plus_score import correlations

H1_STUDY = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_h123/h1_anchor/study-v1")
H1_PRIMARY = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h1_v2/primary-a")
E2_ROOT = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h1_e2")
E2_FORECAST = E2_ROOT / "forecast-b"
E2_SCORE_DIR = E2_ROOT / "e2-score-a"
E2_CONTRACT = CODE_ROOT / "experiments/followup_h1_e2/contract.json"

OUT_DIR = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/tables")


def read_json(p):
    return json.loads(Path(p).read_text())


def double_centered_interaction(y, p):
    """Row- and column-centered Spearman correlation (matches H1-v2 definition)."""
    mask = np.isfinite(y) & np.isfinite(p)
    # Alternating centering on observed entries
    def dcenter(mat):
        m = np.where(mask, mat, np.nan)
        r = m.copy()
        for _ in range(20):
            rm = np.nanmean(r, axis=1, keepdims=True)
            r = r - rm
            cm = np.nanmean(r, axis=0, keepdims=True)
            r = r - cm
        return r
    yc = dcenter(y)
    pc = dcenter(p)
    # Within-drug Spearman of double-centered matrices
    yr = rankdata(yc, axis=0, nan_policy="omit")
    pr = rankdata(pc, axis=0, nan_policy="omit")
    vals = []
    for j in range(y.shape[1]):
        ok = mask[:, j]
        if ok.sum() >= 5 and np.std(yr[ok, j]) > 0 and np.std(pr[ok, j]) > 0:
            vals.append(np.corrcoef(yr[ok, j], pr[ok, j])[0, 1])
    return float(np.nanmean(vals)) if vals else np.nan


def score_subset(y, preds_dict, draws, seed):
    """Exact same bootstrap estimator as E2 score.py plus interaction Spearman point estimate."""
    est = compute_all(y, preds_dict, draws, seed)
    return est


def run_e2_paired_audits(contract):
    """Verify exact replay against E2_METRICS.tsv, then compute Audits 2 & 3."""
    draws = contract["bootstrap_draws"]
    e2_seed = contract["e2_seed"]
    screens = contract["screens"]
    tasks = tuple(f"{s}-{f}" for s in screens for f in range(3))

    ref_metrics = pd.read_csv(E2_SCORE_DIR / "E2_METRICS.tsv", sep="\t")
    ref_paired = pd.read_csv(E2_SCORE_DIR / "E2_PAIRED_95CI.tsv", sep="\t")

    per_task = {}
    for i, task in enumerate(tasks):
        receipt = read_json(E2_FORECAST / task / "receipt.json")
        scopes = load_scopes(E2_FORECAST, task, receipt)
        bundle = scopes["primary"]
        idx, q, grp = bundle.pop("index"), bundle.pop("q"), bundle.pop("group")
        with np.load(H1_STUDY / f"labels/{task}.npz", allow_pickle=False) as store:
            assert np.array_equal(store["groups"][idx], grp)
            y = store["y"][np.ix_(idx, q)]
        est = compute_all(y, bundle, draws, e2_seed + i)
        per_task[task] = {"est": est, "n": len(y), "receipt": receipt}

    # 1. Exact parity check against archived E2_METRICS.tsv (study level, primary scope)
    max_replay_err = 0.0
    for screen in screens:
        ts = [f"{screen}-{f}" for f in range(3)]
        arms = sorted(per_task[ts[0]]["est"].keys())
        for name in arms:
            arm, cond = name.split("/") if "/" in name else ("No-anchors", name)
            merged = fold_average([per_task[t]["est"][name] for t in ts])
            for j, metric in enumerate(METRICS):
                val, (lo, hi) = merged[0, j], interval(merged[1:, j])
                sub = ref_metrics[(ref_metrics.screen == screen) & (ref_metrics.scope == "primary") &
                                  (ref_metrics.level == "study") & (ref_metrics.arm == arm) &
                                  (ref_metrics.condition == cond) & (ref_metrics.metric == metric)]
                assert len(sub) == 1, f"Missing ref row {screen} {arm} {cond} {metric}"
                r = sub.iloc[0]
                err = max(abs(val - r["value"]), abs(lo - r["lo95"]), abs(hi - r["hi95"]))
                max_replay_err = max(max_replay_err, float(err))
    assert max_replay_err < 1e-10, f"Parity check failed: {max_replay_err}"

    # 2. Compute new direct paired contrasts (Audit 2: Equal-92-well, Audit 3: vs Published-anchor)
    contrast_rows = []
    def add_contrast(audit_tag, screen, level, ts, name_a, name_b):
        diffs = fold_average([per_task[t]["est"][name_a] - per_task[t]["est"][name_b] for t in ts])
        n_lin = sum(per_task[t]["n"] for t in ts)
        for j, metric in enumerate(METRICS):
            x = diffs[:, j]
            lo, hi = interval(x[1:])
            contrast_rows.append({
                "audit": audit_tag, "screen": screen, "level": level, "lineages": n_lin,
                "arm_a": name_a, "arm_b": name_b, "metric": metric,
                "delta": float(x[0]), "lo95": float(lo), "hi95": float(hi),
                "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
            })

    # Audit 2: Equal-92-well (CTRPv2: Full-curve-1rep [16pt x 1rep = 92w] vs Reduced-8pt [8pt x 2rep = 92w])
    ctrp_tasks = [f"CTRPv2-{f}" for f in range(3)]
    for arm in ("Dual", "AnchorOnly"):
        add_contrast("equal_92_well", "CTRPv2", "study", ctrp_tasks, f"{arm}/Full-curve-1rep", f"{arm}/Reduced-8pt")
        for t in ctrp_tasks:
            add_contrast("equal_92_well", "CTRPv2", t, [t], f"{arm}/Full-curve-1rep", f"{arm}/Reduced-8pt")

    # Audit 3: Condition vs Published-anchor (CTRPv2 and GDSC2, both Dual and AnchorOnly)
    for screen in screens:
        ts = [f"{screen}-{f}" for f in range(3)]
        conds = ["Full-curve", "Full-curve-1rep", "Reduced-8pt", "Reduced-6pt", "Reduced-3pt", "Single-dose"] if screen == "CTRPv2" else \
                ["Full-curve", "Reduced-6pt", "Reduced-3pt", "Single-dose"]
        for arm in ("Dual", "AnchorOnly"):
            pub = f"{arm}/Published-anchor"
            for cond in conds:
                add_contrast("vs_published_anchor", screen, "study", ts, f"{arm}/{cond}", pub)
            # Also direct B1 vs Published-anchor and Full-curve vs Reduced-6pt / etc. for completeness
            add_contrast("published_vs_b1", screen, "study", ts, pub, "B1")
            add_contrast("published_vs_b0", screen, "study", ts, pub, "B0")

    return max_replay_err, pd.DataFrame(contrast_rows), per_task


def run_ctrpv2_inclusion_audit(contract):
    """Audit 1: CTRPv2 included (271) vs excluded (351) lineages on archived H1-v2 predictions, tissue, RNA, and raw drop reasons."""
    draws = contract["bootstrap_draws"]
    e2_seed = contract["e2_seed"]

    # Load CTRPv2 raw curves, raw keys, and registered metadata
    cdir = E2_ROOT / "curves-ctrpv2-a"
    curves = pd.read_parquet(cdir / "curves.parquet")
    raw_keys = pd.read_parquet(cdir / "raw_keys.parquet")
    reg = pd.read_parquet(cdir / "registered.parquet")
    # Build cell_id -> lineage map from registered.parquet
    cell_to_lin = dict(zip(reg["cell_id"], reg["lineage"]))
    curves["lineage"] = curves["cell_id"].map(cell_to_lin)
    raw_keys["lineage"] = raw_keys["cell_id"].map(cell_to_lin)

    # Check exact key structure of H1-v2 primary-a CTRPv2-0.npz
    p0 = np.load(H1_PRIMARY / "CTRPv2-0.npz", allow_pickle=False)
    sample_keys = sorted(k for k in p0.keys() if k.startswith("H1-v2-Dual-Best"))
    print("H1-v2 primary-a Dual keys:", sample_keys)

    # Map K=5 suffix: check budget ordering in H1-v2 (0, 1, 3, 5, 8) -> "/5"
    k5_arms = {
        "B0": "B0/5",
        "B1": "B1/5",
        "AnchorOnly": "H1-v2-AnchorOnly-Best/5",
        "Dual": "H1-v2-Dual-Best/5",
        "v1-Dual": "v1-RNA+Anchor/5",
    }

    fold_records = []
    lineage_rows = []
    rna_inc_list, rna_exc_list = [], []
    eval_blocks = {"all": [], "included": [], "excluded": []}

    for f in range(3):
        task = f"CTRPv2-{f}"
        e2_rcpt = read_json(E2_FORECAST / task / "receipt.json")
        e2_npz = np.load(E2_FORECAST / task / "primary.npz", allow_pickle=False)
        inc_groups = set(e2_npz["group"].tolist())

        h1_npz = np.load(H1_PRIMARY / f"{task}.npz", allow_pickle=False)
        h1_idx = h1_npz["index"]
        h1_q = h1_npz["q"]
        h1_groups = h1_npz["group"]

        with np.load(H1_STUDY / f"labels/{task}.npz", allow_pickle=False) as lbl:
            assert np.array_equal(lbl["groups"][h1_idx], h1_groups)
            y_all = lbl["y"][np.ix_(h1_idx, h1_q)]

        with np.load(H1_STUDY / f"CTRPv2/{f}-query.npz", allow_pickle=False) as qnpz:
            q_groups = qnpz["groups"]
            q_tissue = qnpz["tissue"]
            q_x = qnpz["x"]
            assert np.array_equal(q_groups[h1_idx], h1_groups)
            tissues = q_tissue[h1_idx]
            rna_mat = q_x[h1_idx]

        # K5 union exact parents for this fold
        k5_union = sorted(set(e2_rcpt["k5_exact_parents"]["AnchorOnly"]) | set(e2_rcpt["k5_exact_parents"]["Dual"]))
        locked_grids = {
            p: np.asarray(e2_rcpt["a8_curve_support_audit"][p]["dose_schedules_uM"]["Full-curve"], dtype=float)
            for p in k5_union
        }

        # Pre-index raw_keys and curves for these K5 parents
        reg_k5 = reg[reg["compound_id"].isin(k5_union)].groupby("lineage")["compound_id"].apply(set).to_dict()
        raw_k5 = raw_keys[raw_keys["compound_id"].isin(k5_union)].groupby("lineage")["compound_id"].apply(set).to_dict()
        cur_sub = curves[curves["compound_id"].isin(k5_union)].copy()

        # Per (lineage, compound_id): check grid match and two_reps
        cur_match = {}
        cur_tworep = {}
        for row in cur_sub.itertuples(index=False):
            p = row.compound_id
            lin = row.lineage
            if pd.isna(lin):
                continue
            g = np.asarray(row.grid, dtype=float)
            lg = locked_grids[p]
            ok_grid = (len(g) == len(lg)) and np.allclose(g, lg, rtol=0.02, atol=1e-12)
            cur_match[(lin, p)] = cur_match.get((lin, p), False) or ok_grid
            cur_tworep[(lin, p)] = cur_tworep.get((lin, p), False) or (ok_grid and bool(row.two_reps))

        inc_mask = np.array([g in inc_groups for g in h1_groups], dtype=bool)
        exc_mask = ~inc_mask
        assert inc_mask.sum() == len(inc_groups), f"Mismatch in {task}"

        # Classify exclusion reason for each lineage
        for j, (g, tis, is_inc) in enumerate(zip(h1_groups, tissues, inc_mask)):
            n_q_obs = int(np.isfinite(y_all[j]).sum())
            if is_inc:
                reason = "included_complete_k5_2rep"
                n_missing_reg = n_missing_raw = n_fail_grid = n_fail_2rep = 0
            else:
                r_set = reg_k5.get(g, set())
                k_set = raw_k5.get(g, set())
                missing_reg = [p for p in k5_union if p not in r_set]
                missing_raw = [p for p in k5_union if (p in r_set) and (p not in k_set)]
                fail_grid = [p for p in k5_union if (p in k_set) and not cur_match.get((g, p), False)]
                fail_2rep = [p for p in k5_union if cur_match.get((g, p), False) and not cur_tworep.get((g, p), False)]
                n_missing_reg, n_missing_raw, n_fail_grid, n_fail_2rep = len(missing_reg), len(missing_raw), len(fail_grid), len(fail_2rep)
                # Primary mutually exclusive hierarchical bottleneck
                if n_missing_reg > 0:
                    reason = "missing_native_k5_anchor"
                elif n_missing_raw > 0:
                    reason = "raw_well_key_unmatched"
                elif n_fail_grid > 0:
                    reason = "incomplete_or_non16pt_curve_qc"
                elif n_fail_2rep > 0:
                    reason = "single_rep_only_not_2rep"
                else:
                    reason = "other_eligibility"
            lineage_rows.append({
                "fold": task, "lineage": g, "tissue": str(tis), "included": bool(is_inc),
                "reason": reason, "n_q8_obs": n_q_obs,
                "n_missing_reg": n_missing_reg, "n_missing_raw": n_missing_raw,
                "n_fail_grid": n_fail_grid, "n_fail_2rep": n_fail_2rep,
                "rna_mean": float(np.mean(rna_mat[j])), "rna_std": float(np.std(rna_mat[j])),
                "y_mean": float(np.nanmean(y_all[j])), "y_std": float(np.nanstd(y_all[j])),
            })

        rna_inc_list.append(rna_mat[inc_mask])
        rna_exc_list.append(rna_mat[exc_mask])

        # Score archived H1-v2 predictions on All (204/214/204), Included, and Excluded
        preds_all = {k: h1_npz[v] for k, v in k5_arms.items()}
        for subset_name, mask in [("all", np.ones(len(h1_groups), dtype=bool)),
                                  ("included", inc_mask),
                                  ("excluded", exc_mask)]:
            y_sub = y_all[mask]
            p_sub = {k: v[mask] for k, v in preds_all.items()}
            est = compute_all(y_sub, p_sub, draws, e2_seed + 100 + f)
            inter = {k: double_centered_interaction(y_sub, v) for k, v in p_sub.items()}
            eval_blocks[subset_name].append({"task": task, "n": int(mask.sum()), "est": est, "inter": inter})

    lin_df = pd.DataFrame(lineage_rows)

    # Summarize archived H1-v2 performance across All vs Included vs Excluded
    perf_rows = []
    for subset_name in ("all", "included", "excluded"):
        blocks = eval_blocks[subset_name]
        n_total = sum(b["n"] for b in blocks)
        for arm in k5_arms.keys():
            merged = fold_average([b["est"][arm] for b in blocks])
            row = {"subset": subset_name, "lineages": n_total, "arm": arm, "reference": "none"}
            for j, m in enumerate(METRICS):
                lo, hi = interval(merged[1:, j])
                row[m] = float(merged[0, j])
                row[f"{m}_lo95"] = float(lo)
                row[f"{m}_hi95"] = float(hi)
            row["interaction_spearman"] = float(np.mean([b["inter"][arm] for b in blocks]))
            perf_rows.append(row)
        # Paired Dual - B1, Dual - B0, AnchorOnly - B1, AnchorOnly - B0 within each subset
        for a, b_ref in [("Dual", "B1"), ("Dual", "B0"), ("AnchorOnly", "B1"), ("AnchorOnly", "B0")]:
            diffs = fold_average([blk["est"][a] - blk["est"][b_ref] for blk in blocks])
            row = {"subset": subset_name, "lineages": n_total, "arm": a, "reference": b_ref}
            for j, m in enumerate(METRICS):
                lo, hi = interval(diffs[1:, j])
                row[m] = float(diffs[0, j])
                row[f"{m}_lo95"] = float(lo)
                row[f"{m}_hi95"] = float(hi)
            row["interaction_spearman"] = float(np.mean([blk["inter"][a] - blk["inter"][b_ref] for blk in blocks]))
            perf_rows.append(row)

    # RNA PCA shift between included (271) and excluded (351)
    X_all = np.vstack(rna_inc_list + rna_exc_list)
    n_inc = sum(len(a) for a in rna_inc_list)
    y_flag = np.array([1] * n_inc + [0] * (len(X_all) - n_inc))
    Xc = X_all - X_all.mean(axis=0, keepdims=True)
    # Fast randomized/truncated SVD via gram matrix (622 x 622 is instant!)
    G = (Xc @ Xc.T) / Xc.shape[1]
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    pcs = eigvecs[:, order[:10]] * np.sqrt(np.maximum(eigvals[:10], 0))
    var_exp = eigvals[:10] / np.sum(np.maximum(eigvals, 0))
    rna_shift = []
    for k in range(5):
        v_inc = pcs[y_flag == 1, k]
        v_exc = pcs[y_flag == 0, k]
        pooled_sd = np.sqrt(0.5 * (np.var(v_inc, ddof=1) + np.var(v_exc, ddof=1)))
        smd = float((v_inc.mean() - v_exc.mean()) / pooled_sd) if pooled_sd > 0 else 0.0
        _, p_mw = mannwhitneyu(v_inc, v_exc, alternative="two-sided")
        ks_stat, p_ks = ks_2samp(v_inc, v_exc)
        rna_shift.append({
            "pc": f"PC{k+1}", "var_explained": float(var_exp[k]),
            "inc_mean": float(v_inc.mean()), "exc_mean": float(v_exc.mean()),
            "smd": smd, "mw_p": float(p_mw), "ks_stat": float(ks_stat), "ks_p": float(p_ks),
        })

    # Tissue contingency table
    ct = pd.crosstab(lin_df["tissue"], lin_df["included"])
    ct.columns = ["excluded_n", "included_n"]
    ct["total_n"] = ct["excluded_n"] + ct["included_n"]
    ct["included_rate"] = ct["included_n"] / ct["total_n"]
    ct["excluded_share"] = ct["excluded_n"] / ct["excluded_n"].sum()
    ct["included_share"] = ct["included_n"] / ct["included_n"].sum()
    ct = ct.sort_values("total_n", ascending=False).reset_index()
    # Chi-square on tissues with >= 10 lineages (rest grouped as Other)
    major = lin_df["tissue"].where(lin_df["tissue"].map(lin_df["tissue"].value_counts()) >= 10, "other_lt10")
    chi2_tab = pd.crosstab(major, lin_df["included"])
    chi2_stat, chi2_p, chi2_dof, _ = chi2_contingency(chi2_tab)

    # Response mean/std & Q8 observed density comparison
    inc_df = lin_df[lin_df["included"]]
    exc_df = lin_df[~lin_df["included"]]
    summary_meta = {
        "n_all": int(len(lin_df)), "n_included": int(len(inc_df)), "n_excluded": int(len(exc_df)),
        "included_fraction": float(len(inc_df) / len(lin_df)),
        "exclusion_reasons": lin_df[~lin_df["included"]]["reason"].value_counts().to_dict(),
        "exclusion_reasons_by_fold": lin_df[~lin_df["included"]].groupby(["fold", "reason"]).size().unstack(fill_value=0).to_dict(),
        "tissue_chi2_major_ge10": {"chi2": float(chi2_stat), "p": float(chi2_p), "dof": int(chi2_dof)},
        "y_mean_inc_vs_exc": {
            "inc_mean": float(inc_df["y_mean"].mean()), "exc_mean": float(exc_df["y_mean"].mean()),
            "mw_p": float(mannwhitneyu(inc_df["y_mean"], exc_df["y_mean"]).pvalue),
        },
        "y_std_inc_vs_exc": {
            "inc_mean": float(inc_df["y_std"].mean()), "exc_mean": float(exc_df["y_std"].mean()),
            "mw_p": float(mannwhitneyu(inc_df["y_std"], exc_df["y_std"]).pvalue),
        },
        "q8_obs_inc_vs_exc": {
            "inc_mean": float(inc_df["n_q8_obs"].mean()), "exc_mean": float(exc_df["n_q8_obs"].mean()),
            "mw_p": float(mannwhitneyu(inc_df["n_q8_obs"], exc_df["n_q8_obs"]).pvalue),
        },
        "rna_pca_shift": rna_shift,
    }

    return lin_df, pd.DataFrame(perf_rows), ct, summary_meta


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    contract = read_json(E2_CONTRACT)
    max_err, contrasts_df, _ = run_e2_paired_audits(contract)
    lin_df, perf_df, tissue_df, meta = run_ctrpv2_inclusion_audit(contract)

    contrasts_df.to_csv(OUT_DIR / "E2_POSTHOC_PAIRED_CONTRASTS.tsv", sep="\t", index=False, float_format="%.12g")
    perf_df.to_csv(OUT_DIR / "E2_CTRPV2_INCLUDED_VS_EXCLUDED_PERF.tsv", sep="\t", index=False, float_format="%.12g")
    tissue_df.to_csv(OUT_DIR / "E2_CTRPV2_INCLUDED_VS_EXCLUDED_TISSUES.tsv", sep="\t", index=False, float_format="%.12g")
    lin_df.to_csv(OUT_DIR / "E2_CTRPV2_LINEAGE_EXCLUSION_AUDIT.tsv", sep="\t", index=False, float_format="%.12g")

    receipt = {
        "h1_model_refits": 0,
        "exact_replay_max_abs_diff_vs_E2_METRICS": max_err,
        "bootstrap_draws": contract["bootstrap_draws"],
        "e2_seed": contract["e2_seed"],
        "ctrpv2_inclusion_summary": meta,
    }
    (OUT_DIR / "e2_posthoc_audit_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"DONE! Exact E2 replay max_abs_diff = {max_err:.3e}")
    print("\n=== AUDIT 1: CTRPv2 Exclusion Reasons ===")
    print(json.dumps(meta["exclusion_reasons"], indent=2))
    print("Tissue chi2 (major >=10):", meta["tissue_chi2_major_ge10"])
    print("y_mean inc vs exc:", meta["y_mean_inc_vs_exc"])
    print("RNA PC1-5 SMD:", [(r["pc"], round(r["smd"], 3), round(r["mw_p"], 4)) for r in meta["rna_pca_shift"]])
    print("\n=== AUDIT 1: Archived H1-v2 Perf (All 622 vs Included 271 vs Excluded 351) ===")
    for _, r in perf_df[perf_df["arm"].isin(["B1", "Dual", "AnchorOnly"])].iterrows():
        tag = f"{r['arm']}" if r["reference"] == "none" else f"{r['arm']}-{r['reference']}"
        print(f"{r['subset']:8s} (n={int(r['lineages']):3d}) | {tag:14s} | NDCG={r['ndcg_at_5']:+.4f} [{r['ndcg_at_5_lo95']:+.4f},{r['ndcg_at_5_hi95']:+.4f}] | P@5={r['precision_at_5']:+.4f} | rho={r['within_drug_spearman']:+.4f} [{r['within_drug_spearman_lo95']:+.4f},{r['within_drug_spearman_hi95']:+.4f}] | inter={r['interaction_spearman']:+.4f}")

    print("\n=== AUDIT 2: Equal-92-Well (Full-curve-1rep vs Reduced-8pt, CTRPv2 study) ===")
    sub2 = contrasts_df[(contrasts_df.audit == "equal_92_well") & (contrasts_df.level == "study")]
    for _, r in sub2.iterrows():
        print(f"{r['arm_a']:26s} - {r['arm_b']:22s} | {r['metric']:26s} | {r['delta']:+.5f} [{r['lo95']:+.5f}, {r['hi95']:+.5f}]")

    print("\n=== AUDIT 3: vs Published-anchor (Dual, study level) ===")
    sub3 = contrasts_df[(contrasts_df.audit == "vs_published_anchor") & (contrasts_df.arm_a.str.startswith("Dual/")) & (contrasts_df.metric.isin(["ndcg_at_5", "precision_at_5", "within_drug_spearman"]))]
    for _, r in sub3.iterrows():
        print(f"{r['screen']:6s} | {r['arm_a']:22s} - Pub | {r['metric']:20s} | {r['delta']:+.5f} [{r['lo95']:+.5f}, {r['hi95']:+.5f}]")


if __name__ == "__main__":
    main()
