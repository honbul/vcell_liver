import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

WORK = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/licob_rho006_exact_r1a")
H1 = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h1_v2")
FROZEN = WORK / "frozen"
PRED = WORK / "primary"
SCORE_DIR = WORK / "score"
TABLES_OUT = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc/tables")
SCORE_DIR.mkdir(parents=True, exist_ok=True)
TABLES_OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(H1 / "deps"))

import numpy as np
import pandas as pd
from nextgen_h1_anchor.inputs import json_write
from nextgen_h1_anchor.metrics import NAMES, ranks, mean_valid
from nextgen_h1_anchor.score import DRAWS, Task, bootstrap, combined, quantiles
from nextgen_h1_v2.data import STUDY
from nextgen_h1_v2.freeze import ANCHOR, DUAL, read_package
from nextgen_h1_v2.score import fit_metrics
from vc_build.v0plus_score import correlations

t0 = time.time()
LICOB_TASKS = ["LICOB-0", "LICOB-1", "LICOB-2"]
KEEP_KEYS = {
    f"{DUAL}/5", f"{DUAL}/0", f"{ANCHOR}/5", f"{ANCHOR}/0",
    "B0/5", "B1/5", "B2/5", "B3/5", "B4/5", "Bsimple/5",
    "N1/5", "N1-Dual/5", "N2/5",
}

def load_tasks(pred_dir, freeze_dir, prefix):
    tasks = []
    for task in LICOB_TASKS:
        _, pkg = read_package(freeze_dir / task)
        with np.load(STUDY / "labels" / f"{task}.npz", allow_pickle=False) as orig:
            y, groups = orig["y"], orig["groups"]
        study, fold = task.rsplit("-", 1)
        with np.load(STUDY / study / f"{fold}-query.npz", allow_pickle=False) as ident:
            tissue = ident["tissue"]
        meta = pd.read_csv(STUDY / study / "chemistry.tsv", sep="\t", index_col=0).fillna("")
        with np.load(pred_dir / f"{task}.npz", allow_pickle=False) as arch:
            index, q, ids = arch["index"], arch["q"], arch["group"]
            p = {f"{prefix}{k}": arch[k] for k in arch.files if k in KEEP_KEYS}
        assert np.array_equal(q, pkg["q8"]) and np.array_equal(ids, groups[index])
        tasks.append(Task(task, y[index][:, q], p, ids, tissue[index], meta.iloc[q]))
    return tasks

tasks_012 = load_tasks(H1 / "primary-a", H1 / "frozen-a", "L012::")
tasks_006 = load_tasks(PRED, FROZEN, "L006::")

merged_tasks = []
for t12, t06 in zip(tasks_012, tasks_006):
    assert t12.task == t06.task and np.array_equal(t12.group, t06.group) and np.array_equal(t12.y, t06.y, equal_nan=True)
    p_all = {}
    p_all.update(t12.p)
    p_all.update(t06.p)
    merged_tasks.append(Task(t12.task, t12.y, p_all, t12.group, t12.tissue, t12.meta))

merged_tasks = bootstrap(merged_tasks)
with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
    scored = {name: (metrics, samples, counts) for name, metrics, samples, counts in pool.map(fit_metrics, merged_tasks)}
values = combined(merged_tasks, scored)
print(f"Scored 3 folds x {len(merged_tasks[0].p)} arms in {time.time() - t0:.2f}s", flush=True)

# 1) Replay parity check against archived score-a
arch_m = pd.read_csv(H1 / "score-a/H1V2_METRICS.tsv", sep="\t")
arch_p = pd.read_csv(H1 / "score-a/H1V2_PAIRED_95CI.tsv", sep="\t")
max_err_m = 0.0
for arm in (DUAL, ANCHOR, "B1", "Bsimple", "B0"):
    for k in (0, 5):
        key = f"L012::{arm}/{k}"
        if key not in values:
            continue
        block = values[key]
        for j, mname in enumerate(NAMES):
            lo, hi = quantiles(block[1:, j])
            ref = arch_m[(arch_m.study == "LICOB") & (arch_m.panel == "Q8") & (arch_m.arm == arm) & (arch_m.k == k) & (arch_m.metric == mname)].iloc[0]
            max_err_m = max(max_err_m, abs(block[0, j] - ref.value), abs(lo - ref.lo95), abs(hi - ref.hi95))
max_err_p = 0.0
for cand, comp in ((f"{DUAL}/5", "B1/5"), (f"{DUAL}/5", f"{DUAL}/0"), (f"{ANCHOR}/5", "B1/5"),
                   (f"{ANCHOR}/5", f"{ANCHOR}/0"), (f"{DUAL}/5", f"{ANCHOR}/5"), (f"{ANCHOR}/5", "Bsimple/5")):
    d = values[f"L012::{cand}"] - values[f"L012::{comp}"]
    for j, mname in enumerate(NAMES):
        lo, hi = quantiles(d[1:, j])
        ref = arch_p[(arch_p.study == "LICOB") & (arch_p.panel == "Q8") & (arch_p.k == 5) &
                     (arch_p.candidate == cand) & (arch_p.comparator == comp) & (arch_p.metric == mname)].iloc[0]
        max_err_p = max(max_err_p, abs(d[0, j] - ref.delta), abs(lo - ref.lo95), abs(hi - ref.hi95))
print(f"REPLAY CHECK vs archived score-a: max_err_metrics={max_err_m:.3e}, max_err_paired={max_err_p:.3e}", flush=True)
assert max_err_m < 1e-8 and max_err_p < 1e-8

KEY_METRICS = ["ndcg_at_5", "precision_at_5", "within_drug_spearman", "interaction_spearman"]
metric_idx = {n: i for i, n in enumerate(NAMES)}

abs_rows = []
for lam_tag, lam_val in (("L012", 0.12), ("L006", 0.06)):
    for arm, k in ((DUAL, 5), (DUAL, 0), (ANCHOR, 5), (ANCHOR, 0), ("B1", 5), ("Bsimple", 5), ("B0", 5)):
        block = values[f"{lam_tag}::{arm}/{k}"]
        for mname in KEY_METRICS:
            j = metric_idx[mname]
            lo, hi = quantiles(block[1:, j])
            abs_rows.append(dict(lambda_rho=lam_val, arm=arm, k=k, metric=mname, value=block[0, j], lo95=lo, hi95=hi))
abs_df = pd.DataFrame(abs_rows)

pair_rows = []
contrasts_within = [
    ("Dual K5 - B1", f"{DUAL}/5", "B1/5"),
    ("Anchor-only K5 - B1", f"{ANCHOR}/5", "B1/5"),
    ("Dual K5 - matched Dual K0", f"{DUAL}/5", f"{DUAL}/0"),
    ("Anchor-only K5 - matched Anchor K0", f"{ANCHOR}/5", f"{ANCHOR}/0"),
    ("Dual K5 - Anchor-only K5", f"{DUAL}/5", f"{ANCHOR}/5"),
    ("Anchor-only K5 - Bsimple (B4)", f"{ANCHOR}/5", "Bsimple/5"),
    ("Dual K5 - Bsimple (B4)", f"{DUAL}/5", "Bsimple/5"),
    ("Dual K5 - N1-Dual", f"{DUAL}/5", "N1-Dual/5"),
    ("Anchor-only K5 - N1", f"{ANCHOR}/5", "N1/5"),
]
for lam_tag, lam_val in (("L012", 0.12), ("L006", 0.06)):
    for label, cand, comp in contrasts_within:
        d = values[f"{lam_tag}::{cand}"] - values[f"{lam_tag}::{comp}"]
        for mname in KEY_METRICS:
            j = metric_idx[mname]
            lo, hi = quantiles(d[1:, j])
            pair_rows.append(dict(scope=f"lambda={lam_val:.2f}", contrast=label, metric=mname,
                                  delta=d[0, j], lo95=lo, hi95=hi))

for label, arm_k in (("Dual K5 (0.06 - 0.12)", f"{DUAL}/5"),
                     ("Anchor-only K5 (0.06 - 0.12)", f"{ANCHOR}/5"),
                     ("Dual K0 (0.06 - 0.12)", f"{DUAL}/0"),
                     ("Anchor-only K0 (0.06 - 0.12)", f"{ANCHOR}/0")):
    d = values[f"L006::{arm_k}"] - values[f"L012::{arm_k}"]
    for mname in KEY_METRICS:
        j = metric_idx[mname]
        lo, hi = quantiles(d[1:, j])
        pair_rows.append(dict(scope="cross_lambda_direct", contrast=label, metric=mname,
                              delta=d[0, j], lo95=lo, hi95=hi))

for label, cand, comp in contrasts_within[:6]:
    dd = (values[f"L006::{cand}"] - values[f"L006::{comp}"]) - (values[f"L012::{cand}"] - values[f"L012::{comp}"])
    for mname in KEY_METRICS:
        j = metric_idx[mname]
        lo, hi = quantiles(dd[1:, j])
        pair_rows.append(dict(scope="cross_lambda_did", contrast=f"({label})[0.06 - 0.12]", metric=mname,
                              delta=dd[0, j], lo95=lo, hi95=hi))
pair_df = pd.DataFrame(pair_rows)

def extract_prior(cfg):
    if "prior" in cfg:
        p = cfg["prior"]
        a = cfg.get("alpha", "NA")
        return f"{p} (alpha={a})"
    if "stage" in cfg and isinstance(cfg["stage"], dict) and "prior" in cfg["stage"]:
        p = cfg["stage"]["prior"]
        a = cfg["stage"].get("alpha", "NA")
        return f"stage:{p} (alpha={a})"
    return "none"

ledger_rows = []
for task in LICOB_TASKS:
    f12 = json.loads((H1 / "frozen-a" / task / "freeze.json").read_text())
    f06 = json.loads((FROZEN / task / "freeze.json").read_text())
    for mode, arm in (("anchor", ANCHOR), ("dual", DUAL)):
        c12, c06 = f12["choices"][mode], f06["choices"][mode]
        cfg12, cfg06 = f12["configs"][arm], f06["configs"][arm]
        ledger_rows.append(dict(
            task=task, modality=mode,
            policy_012=c12["policy"], policy_006=c06["policy"], policy_changed=(c12["policy"] != c06["policy"]),
            family_012=c12["champion"], family_006=c06["champion"], family_changed=(c12["champion"] != c06["champion"]),
            prior_012=extract_prior(cfg12), prior_006=extract_prior(cfg06),
            prior_changed=(extract_prior(cfg12) != extract_prior(cfg06)),
            bsimple_012=f12["simple"]["strongest"], bsimple_006=f06["simple"]["strongest"],
            cfg_012=json.dumps(cfg12, sort_keys=True), cfg_006=json.dumps(cfg06, sort_keys=True),
        ))
ledger_df = pd.DataFrame(ledger_rows)

tki_rows = []
for drug in ("Lenvatinib", "Sorafenib", "Regorafenib"):
    for lam_tag, lam_val in (("L012", 0.12), ("L006", 0.06)):
        recs_dual, recs_anc, recs_b1 = [], [], []
        for t in merged_tasks:
            j = int(np.flatnonzero(t.meta.source_compound_label.str.casefold().eq(drug.casefold()))[0])
            idx = t.drawn_indices
            actual = np.r_[t.y[:, j], np.nan][idx, None]
            for arm_key, bucket in ((f"{lam_tag}::{DUAL}/5", recs_dual), (f"{lam_tag}::{ANCHOR}/5", recs_anc), (f"{lam_tag}::B1/5", recs_b1)):
                pred = np.where(np.isfinite(actual), np.r_[t.p[arm_key][:, j], np.nan][idx, None], np.nan)
                bucket.append(correlations(ranks(actual, 1), ranks(pred, 1))[:, 0])
        s_dual = mean_valid(np.stack(recs_dual), 0)
        s_anc = mean_valid(np.stack(recs_anc), 0)
        s_b1 = mean_valid(np.stack(recs_b1), 0)
        for cname, arr in (("Dual K5", s_dual), ("Anchor-only K5", s_anc), ("B1", s_b1),
                           ("Dual K5 - B1", s_dual - s_b1), ("Anchor-only K5 - B1", s_anc - s_b1)):
            lo, hi = quantiles(arr[1:])
            tki_rows.append(dict(tki=drug, lambda_rho=lam_val, arm_or_contrast=cname, rho=arr[0], lo95=lo, hi95=hi))
tki_df = pd.DataFrame(tki_rows)

hits_rows = []
for lam_tag, lam_val in (("L012", 0.12), ("L006", 0.06)):
    for arm_lbl, arm_k in (("B1", f"{lam_tag}::B1/5"), ("Dual K0", f"{lam_tag}::{DUAL}/0"), ("Dual K5", f"{lam_tag}::{DUAL}/5"), ("Anchor-only K5", f"{lam_tag}::{ANCHOR}/5")):
        hits_all = []
        for t in merged_tasks:
            for i in range(len(t.y)):
                m = np.isfinite(t.y[i])
                yv, pv = t.y[i, m], t.p[arm_k][i, m]
                top_true = set(np.argsort(-yv, kind="mergesort")[:5])
                top_pred = set(np.argsort(-pv, kind="mergesort")[:5])
                hits_all.append(len(top_true & top_pred))
        hits_rows.append(dict(lambda_rho=lam_val, arm=arm_lbl, mean_hits=float(np.mean(hits_all))))
hits_df = pd.DataFrame(hits_rows)

for d_out in (SCORE_DIR, TABLES_OUT):
    abs_df.to_csv(d_out / "H1V2_LICOB_RHO006_ABSOLUTE.tsv", sep="\t", index=False)
    pair_df.to_csv(d_out / "H1V2_LICOB_RHO006_PAIRED.tsv", sep="\t", index=False)
    ledger_df.to_csv(d_out / "H1V2_LICOB_RHO006_FOLD_LEDGER.tsv", sep="\t", index=False)
    tki_df.to_csv(d_out / "H1V2_LICOB_RHO006_TKI.tsv", sep="\t", index=False)
    hits_df.to_csv(d_out / "H1V2_LICOB_RHO006_SHORTLIST_HITS.tsv", sep="\t", index=False)

json_write(SCORE_DIR / "licob_rho006_receipt.json", {
    "scope": "Full post-hoc sensitivity for LICOB with lambda=0.06: Stage 1 winner re-selection from immutable archived round1-a states + full Stage 2 adaptive grid search/refinement/closure across Families A-D + outer refit + outer prediction + 2,000 donor cluster-bootstrap scoring",
    "bootstrap_draws": DRAWS,
    "replay_max_err_metrics_vs_score_a": max_err_m,
    "replay_max_err_paired_vs_score_a": max_err_p,
    "patched_files": ["anchors.py:188", "search.py:183", "neural.py:182"],
})

print("\n=== FOLD SELECTION LEDGER ===", flush=True)
print(ledger_df[["task", "modality", "policy_012", "policy_006", "family_012", "family_006", "prior_012", "prior_006", "bsimple_012", "bsimple_006"]].to_string(index=False), flush=True)
print("\n=== ABSOLUTE METRICS (pivoted) ===", flush=True)
print(abs_df.assign(val=lambda d: d.apply(lambda r: f"{r.value:.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]", axis=1))
      .pivot(index=["lambda_rho", "arm", "k"], columns="metric", values="val")[KEY_METRICS].to_string(), flush=True)
print("\n=== PAIRED CONTRASTS (pivoted) ===", flush=True)
print(pair_df.assign(val=lambda d: d.apply(lambda r: f"{r.delta:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]", axis=1))
      .pivot(index=["scope", "contrast"], columns="metric", values="val")[KEY_METRICS].to_string(), flush=True)
print("\n=== SHORTLIST HITS ===", flush=True)
print(hits_df.to_string(index=False), flush=True)
print("\n=== LICOB TKI CHECK ===", flush=True)
print(tki_df.assign(val=lambda d: d.apply(lambda r: f"{r.rho:+.3f} [{r.lo95:+.3f}, {r.hi95:+.3f}]", axis=1))
      .pivot(index=["tki", "arm_or_contrast"], columns="lambda_rho", values="val").to_string(), flush=True)
