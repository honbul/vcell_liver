"""Post-hoc ranking on stored forecasts, annotated targets and growth covariates."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from nextgen_h1_anchor.inputs import COLD, CORE, CROSS, LICOB_LABEL
from nextgen_h1_anchor.metrics import Retrieval, mean_valid
from nextgen_h1_anchor.models import mean_scale
from nextgen_h1_anchor.score import bootstrap
from nextgen_h1_v2.data import source
from vc_build.v0plus_score import correlations

from v20_common import (
    ANCHOR, BASE, DRAWS, DUAL, PAIRED, PAN, RNA_TASKS, STUDY, contrasts, freeze_path, parallel,
    prediction, quantiles, ranks, read_json, receipt, replay, supported_task, task_files, write_table,
)
from v20_prior_aliases import DEPMAP, LIMORE as LIMORE_REG, SOURCE

D, D0, A = f"{DUAL}/5", f"{DUAL}/0", f"{ANCHOR}/5"
ARMS = (D, D0, A, "B1/5", "B2/5", "B0/5")
COMPARE = [(D, b) for b in ("B1/5", D0, "B2/5", A)] + [(A, "B1/5"), ("B1/5", "B0/5")]
SELECTIVE_METRICS = ("z_ndcg_at_5", "z_precision_at_5", "top20_auroc", "top20_auprc")
STRATA = ("shared_target", "disjoint_annotated_target", "unannotated_target")
COVARIATES = ("RNA_proliferation", "ABCB1", "log2_doubling_time_hours")
GENES = ("MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "CCNB2", "BUB1", "BUB1B", "AURKA", "AURKB",
         "BIRC5", "MCM2", "MCM6", "TYMS", "RRM2", "UBE2C", "CDC20", "NUSAP1", "TPX2", "KIF11")
TARGET = re.compile(r"[A-Z][A-Z0-9-]{1,12}")
SCREENS = DEPMAP.parent.parent / "DrugScreens"
CTRP_META = SCREENS / "CTRP_CTD2/v20.meta.per_cell_line.txt"
GDSC_META = SCREENS / "GDSC_rel8.5/Cell_Lines_Details.xlsx"
PRISM_META = SCREENS / "PRISM_Repurposing_20Q2/prism-repurposing-20q2-secondary-screen-cell-line-info.csv"
LIMORE_S1 = SOURCE / "LIMORE-CancerCell-2019-TableS1.xlsx"
RNA_SOURCES = {**{s: CORE / "train/rna.parquet" for s in PAN}, "LIMORE": CROSS / "test_inputs/rna.parquet",
               "LICOB": COLD / "rna.parquet"}


def pad(a):
    return np.vstack((a, np.full((1, a.shape[1]), np.nan)))


def aucs(y, p):
    """Per-drug binary AUROC and average precision with ties, along sample axis 1."""
    have = np.isfinite(y)
    pos, neg = y == 1, y == 0
    npos, nneg = pos.sum(1), neg.sum(1)
    eligible = (npos > 0) & (nneg > 0)
    masked = np.where(have, p, np.nan)
    positive_rank = np.where(pos, ranks(masked, 1), 0.).sum(1)
    roc = np.divide(positive_rank - npos * (npos + 1.) / 2., npos * nneg,
                    out=np.full(npos.shape, np.nan), where=eligible)

    # Integrate precision over recall increments at each distinct prediction score.
    scores = np.where(have, p, -np.inf)
    order = np.argsort(-scores, axis=1)
    score = np.take_along_axis(scores, order, axis=1)
    valid = np.take_along_axis(have, order, axis=1)
    tp = np.cumsum(np.take_along_axis(pos, order, axis=1), axis=1)
    end = valid.copy()
    end[:, :-1] &= score[:, :-1] != score[:, 1:]
    prior = np.zeros_like(tp)
    prior[:, 1:] = np.maximum.accumulate(np.where(end, tp, 0), axis=1)[:, :-1]
    precision = tp / np.arange(1, y.shape[1] + 1)[None, :, None]
    ap = np.divide(np.where(end, (tp - prior) * precision, 0.).sum(1), npos,
                   out=np.full(npos.shape, np.nan), where=eligible)
    return roc, ap


def validate_aucs(y, p):
    ours = aucs(y[None], p[None])
    diffs = []
    for j in range(y.shape[1]):
        mask = np.isfinite(y[:, j])
        labels = y[mask, j]
        if len(set(labels)) < 2:
            assert all(np.isnan(m[0, j]) for m in ours)
            continue
        for out, callback in zip(ours, (roc_auc_score, average_precision_score)):
            diffs.append(abs(out[0, j] - callback(labels, p[mask, j])))
    error = max(diffs, default=0.)
    assert error < 1e-12, error
    return error


def selective(job):
    task, mu, sd, threshold = job
    y = task.y
    zy = (y - mu) / sd
    binary = np.where(np.isfinite(y), y >= threshold, np.nan)
    positives, negatives = (binary == 1).sum(0), (binary == 0).sum(0)
    eligible = (positives > 0) & (negatives > 0)
    diagnostics = dict(task=task.task, study=task.study, n=len(y), query_drug_folds=y.shape[1],
                       evaluable_drug_folds=int(eligible.sum()), positives_all=int(positives.sum()),
                       negatives_all=int(negatives.sum()), positives=int(positives[eligible].sum()),
                       negatives=int(negatives[eligible].sum()))
    retrieval = Retrieval(zy)
    valid = pad(np.where(retrieval.valid, 1., np.nan)[:, None])[:, 0]
    result = {}
    ex = 0.
    outcome = pad(binary)
    for arm, p in task.p.items():
        ex = max(ex, validate_aucs(binary, p))
        summaries = pad(retrieval((p - mu) / sd))
        forecasts = pad(p)
        blocks = []
        for ii in np.array_split(task.drawn_indices, 1 + DRAWS // 32):
            a, b = aucs(outcome[ii], forecasts[ii])
            blocks.append(np.column_stack((mean_valid(summaries[ii], 1), mean_valid(a, 1), mean_valid(b, 1))))
        result[arm] = np.concatenate(blocks)
    return task.task, (result, np.isfinite(valid[task.drawn_indices]).sum(1)), diagnostics, ex


def aggregate(roster, by_fold, sample_axes=()):
    outputs, groups = {}, {}
    for study in sorted({t.study for t in roster}):
        tasks = [t for t in roster if t.study == study]
        groups[study] = tasks
        block = [by_fold[t.task] for t in tasks]
        weight = np.stack([w for _, w in block])
        outputs[study] = {}
        for arm in block[0][0]:
            x = np.stack([m[arm] for m, _ in block])
            pooled = mean_valid(x, 0)
            for j in sample_axes:
                value = x[:, :, j]
                denominator = np.where(np.isfinite(value), weight, 0).sum(0)
                pooled[:, j] = np.divide(np.nansum(value * weight, axis=0), denominator,
                                         out=np.full(len(denominator), np.nan), where=denominator > 0)
            outputs[study][arm] = pooled
    if set(PAN) <= set(outputs):
        groups["Tier1-macro"] = [t for t in roster if t.study in PAN]
        # Pair arms within each fold before averaging when validity differs. Most strata have full support.
        outputs["Tier1-macro"] = {k: mean_valid(np.stack([outputs[study][k] for study in PAN]), 0)
                                 for k in outputs[PAN[0]]}
    return outputs, groups


def rho_stats(y, predictors, indices):
    ys = pad(y)
    forecasts = {arm: pad(np.where(np.isfinite(y), p, np.nan)) for arm, p in predictors.items()}
    rows = {arm: [] for arm in forecasts}
    for ii in np.array_split(indices, 1 + DRAWS // 40):
        yr = ranks(ys[ii], 1)
        for arm, p in forecasts.items():
            rho = correlations(yr, ranks(p[ii], 1))
            rows[arm].append(rho)
    return {arm: np.concatenate(blocks) for arm, blocks in rows.items()}


def paired_rho(rho, comparisons):
    output = {arm: mean_valid(r, 1)[:, None] for arm, r in rho.items()}
    for a, b in comparisons:
        # Each endpoint uses the archive's per-arm valid-drug averaging rule.
        output[f"{a} vs {b}"] = output[a] - output[b]
    return output


def moa(task):
    study, _, meta = source(task.task)
    fold = read_json(freeze_path(task.task))
    anchor = [set(TARGET.findall(v)) for v in meta.iloc[fold["orders"]["dual"][:5]].drug_target_source_labels]
    anchor_targets = set.union(*anchor)
    query = [set(TARGET.findall(v)) for v in task.meta.drug_target_source_labels]
    category = np.asarray([STRATA[0] if tokens & anchor_targets else STRATA[1] if tokens else STRATA[2] for tokens in query])
    assert len(category) == task.y.shape[1]
    scores, info = {}, []
    for name in STRATA:
        cols = category == name
        yy = task.y[:, cols]
        if cols.any():
            rho = rho_stats(yy, {arm: task.p[arm][:, cols] for arm in ARMS}, task.drawn_indices)
        else:
            rho = {arm: np.empty((DRAWS + 1, 0)) for arm in ARMS}
        scores[name] = (paired_rho(rho, COMPARE), (task.drawn_indices >= 0).sum(1))
        info.append(dict(task=task.task, study=study, stratum=name, drug_folds=int(cols.sum()),
                         multi_target_drug_folds=sum(len(tokens) > 1 for tokens, use in zip(query, cols) if use),
                         annotated_anchors=sum(bool(a) for a in anchor), multi_target_anchors=sum(len(a) > 1 for a in anchor),
                         observed_pairs=int(np.isfinite(yy).sum()),
                         notes="|".join(sorted(anchor_targets)),
                         observed_samples="|".join(task.group[np.isfinite(yy).any(1)])))
    return task.task, scores, info


def limore_doubling_time():
    model = pd.read_excel(LIMORE_S1, sheet_name="Descriptive information", header=2)
    normalize = lambda name: re.sub(r"[^A-Z0-9]", "", str(name).upper())
    registry = pd.read_csv(LIMORE_REG, sep="\t")
    registered = set(registry.source_name.map(normalize))
    model["source_key"] = model["Unnamed: 0"].map(normalize)
    growth_column = "Doubling time (hr)"
    model[growth_column] = pd.to_numeric(model[growth_column], errors="coerce")
    registered_rows = model[model.source_key.isin(registered)]
    assert not registered_rows.source_key.duplicated().any()
    time = registered_rows.set_index("source_key")[growth_column]
    core = registry[["family_id", "source_name", "cellosaurus_id"]].copy()
    core["source_key"] = core.source_name.map(normalize)
    core = core.merge(registered_rows[["source_key", growth_column, "Culture Medium", "Culture Condition"]],
                      on="source_key", how="left", validate="many_to_one")
    valid = core[growth_column].gt(0)
    # A single model per cohort lineage was selected in the registered cross-holdout roster.
    roster = pd.read_csv(SOURCE / "cross_holdout_roster.tsv", sep="\t")
    locked = set(roster[roster.confirmation_query.eq(True)].cell_id)
    chosen = core[registry.model_id.isin(locked) & valid]
    assert chosen.family_id.is_unique
    return dict(zip(chosen.family_id, chosen[growth_column])), core, int(model[growth_column].gt(0).sum()), len(time)


def availability(limore_rows, coverage, n_registered, held_n):
    listed = [
        ("CTRPv2", CTRP_META, pd.read_csv(CTRP_META, sep="\t", nrows=0).columns),
        ("GDSC2", GDSC_META, [c for x in pd.read_excel(GDSC_META, sheet_name=None, nrows=0).values() for c in x]),
        ("PRISM20Q2", PRISM_META, pd.read_csv(PRISM_META, nrows=0).columns),
        ("LICOB", LICOB_LABEL, [c for x in pd.read_excel(LICOB_LABEL, sheet_name=None, nrows=0).values() for c in x]),
        ("all_pan_cancer", DEPMAP, pd.read_csv(DEPMAP, nrows=0).columns),
    ]
    rows = []
    for study, path, columns in listed:
        matched = [str(c) for c in columns if re.search(r"doubling|population doubling", str(c), re.I)]
        assert not matched, (path, matched)
        rows.append(dict(study=study, source=str(path), field="absent", cohort_matched=0,
                         cohort_total=held_n.get(study), inspected_fields="|".join(map(str, columns))))
    rows.append(dict(study="LIMORE", source=str(LIMORE_S1), field="Doubling time (hr)", cohort_matched=coverage,
                     cohort_total=held_n["LIMORE"], original_values=int(n_registered),
                     notes="Source descriptive workbook lists cell-specific culture media/conditions; screen-matched seeding, timepoints and replicate provenance for doubling time not reported in the workbook."))
    return rows


def residualize(y, covariate, held):
    finite = np.isfinite(y) & np.isfinite(covariate[:, None])
    count = finite.sum(0)
    x = np.where(finite, covariate[:, None], 0.)
    z = np.where(finite, y, 0.)
    mx = x.sum(0) / np.maximum(count, 1)
    my = z.sum(0) / np.maximum(count, 1)
    xx = np.where(finite, x - mx, 0.)
    zz = np.where(finite, z - my, 0.)
    denom = (xx * xx).sum(0)
    fitted = (count >= 5) & (denom > 1e-12)
    slope = np.divide((xx * zz).sum(0), denom, out=np.zeros_like(denom), where=fitted)
    return (held[:, None] - np.nanmean(covariate)) * slope, count, slope, fitted


def adjust(job):
    task, name, y_train, covariate, held = job
    subset = np.flatnonzero(np.isfinite(held))
    assert len(subset) > 1
    ix = np.full(len(task.group) + 1, -1, dtype=int)
    ix[subset] = np.arange(len(subset))
    draws = ix[task.drawn_indices]
    before = task.y[subset]
    shift, counts, slopes, fitted = residualize(y_train, covariate, held[subset])
    predictors = {k: p[subset] for k, p in task.p.items()}
    unadjusted = paired_rho(rho_stats(before, predictors, draws), COMPARE)
    adjusted = paired_rho(rho_stats(before - shift, {k: p - shift for k, p in predictors.items()}, draws), COMPARE)
    outcomes = {k: np.column_stack((unadjusted[k], adjusted[k], adjusted[k] - unadjusted[k])) for k in unadjusted}
    details = [dict(task=task.task, study=task.study, covariate=name, compound=compound, train_n=c,
                    slope=s, fitted=fit, held_n=len(subset))
               for compound, c, s, fit in zip(task.meta.index, counts, slopes, fitted)]
    return task.task, name, (outcomes, (draws >= 0).sum(1)), task.group[subset], details


def main():
    rng = np.random.default_rng(122)
    ys = rng.integers(0, 2, (43, 6)).astype(float)
    ys[rng.random(ys.shape) < .2] = np.nan
    ys[:, -1] = 1
    ps = rng.integers(0, 3, ys.shape)
    auc_error = validate_aucs(ys, ps)
    r = rng.integers(0, 6, (3, 17, 5)).astype(float)
    r[rng.random(r.shape) < .25] = np.nan
    assert np.array_equal(ranks(r, 1), rankdata(r, axis=1, nan_policy="omit"), equal_nan=True)
    gene_axes = {}
    for study, path in RNA_SOURCES.items():
        genes = ParquetFile(path).schema_arrow
        index = __import__("json").loads(genes.metadata[b"pandas"])["index_columns"]
        gene_axes[study] = [name for name in genes.names if name not in index]
    assert gene_axes[PAN[0]] == gene_axes["LIMORE"]
    dt, dt_rows, source_count, registered_count = limore_doubling_time()
    tasks = bootstrap([supported_task(t, ARMS) for t in RNA_TASKS])
    selection_jobs, adjustment_jobs = [], []
    for t in tasks:
        study, dev, _, held = source(t.task, query=True)
        p = prediction(t.task)
        q, idx = p["q"], p["index"]
        mu, sd = mean_scale(dev["y"])
        selection_jobs.append((t, mu[q], sd[q], np.nanquantile(dev["y"][:, q], .8, axis=0)))
        genes = gene_axes[study]
        assert len(genes) == dev["x"].shape[1] == (14421 if study == "LICOB" else 17871)
        use = [genes.index(g) for g in GENES]
        abcb1 = genes.index("ABCB1")
        # Gene centers and scales for the unweighted proliferation score are fitted on outer training.
        x = dev["x"][:, use].astype(float)
        val = held["x"][idx][:, use].astype(float)
        center, scale = x.mean(0), np.maximum(x.std(0), .05)
        covs = [(((x - center) / scale).mean(1), ((val - center) / scale).mean(1)),
                (dev["x"][:, abcb1].astype(float), held["x"][idx, abcb1].astype(float))]
        if study == "LIMORE":
            vals = lambda groups: np.log2(np.asarray([dt.get(group, np.nan) for group in groups]))
            covs.append((vals(dev["groups"]), vals(t.group)))
        adjustment_jobs.extend((t, name, dev["y"][:, q], train, test)
                               for name, (train, test) in zip(COVARIATES, covs))
    ranking = parallel(selective, selection_jobs)
    auc_error = max(auc_error, *(error for _, _, _, error in ranking))
    selection, roster = aggregate(tasks, {t: block for t, block, _, _ in ranking}, sample_axes=(0, 1))
    ranking_details = {t: counts for t, _, counts, _ in ranking}
    select_rows = []
    for study, val in selection.items():
        local = roster[study]
        counts = {k: sum(ranking_details[t.task][k] for t in local) for k in ("query_drug_folds",
                  "evaluable_drug_folds", "positives", "negatives", "positives_all", "negatives_all")}
        for row in contrasts(val, local, COMPARE + [(a, a) for a in ARMS], metrics=SELECTIVE_METRICS,
                             study=study, **counts, positive_prevalence=counts["positives"] /
                             (counts["positives"] + counts["negatives"])):
            if row["candidate"] == row["comparator"]:
                j = SELECTIVE_METRICS.index(row["metric"])
                vector = val[row["candidate"]][:, j]
                row.update(row_type="absolute", delta=vector[0], lo95=quantiles(vector[1:])[0],
                           hi95=quantiles(vector[1:])[1], comparator="")
            else:
                row["row_type"] = "paired"
            select_rows.append(row)
    print("Priority 4 completed; AUROC/AUPRC replay maximum error", auc_error, flush=True)
    moa_result = parallel(moa, tasks)
    moa_details = [r for _, _, ds in moa_result for r in ds]
    moa_rows = []
    for name in STRATA:
        val, cohort = aggregate(tasks, {t: block[name] for t, block, _ in moa_result})
        for study, result in val.items():
            subset = {t.task for t in cohort[study]}
            records = [r for r in moa_details if r["task"] in subset and r["stratum"] == name]
            n = len({a for r in records for a in r["observed_samples"].split("|") if a})
            for a, b in COMPARE:
                v = result[f"{a} vs {b}"][:, 0]
                lo, hi = quantiles(v[1:])
                moa_rows.append(dict(study=study, stratum=name, candidate=a, comparator=b, delta=v[0], lo95=lo, hi95=hi,
                                     candidate_value=result[a][0, 0], reference_value=result[b][0, 0],
                                     independent_groups=n, observed_pairs=sum(r["observed_pairs"] for r in records),
                                     drug_folds=sum(r["drug_folds"] for r in records), draws=DRAWS,
                                     valid_draws=np.isfinite(v[1:]).sum(),
                                     multi_target_drug_folds=sum(r["multi_target_drug_folds"] for r in records),
                                     nonempty_folds=sum(r["drug_folds"] > 0 for r in records)))
    cov_results = parallel(adjust, adjustment_jobs)
    cov_rows = []
    for c in COVARIATES:
        selected = {task: (out, ids) for task, name, out, ids, _ in cov_results if name == c}
        local = [t for t in tasks if t.task in selected]
        val, cohort = aggregate(local, {task: out for task, (out, _) in selected.items()})
        for study, result in val.items():
            n = len({g for t in cohort[study] for g in selected[t.task][1]})
            for a, b in COMPARE:
                for j, adjustment in enumerate(("unadjusted_same_subset", "adjusted_both_training_slope",
                                                "adjusted_minus_unadjusted")):
                    v = result[f"{a} vs {b}"][:, j]
                    lo, hi = quantiles(v[1:])
                    cov_rows.append(dict(covariate=c, study=study, adjustment=adjustment, independent_groups=n,
                                         candidate=a, comparator=b, metric="within_drug_spearman", delta=v[0],
                                         lo95=lo, hi95=hi, draws=DRAWS, n_folds=len(cohort[study])))
    archived = pd.read_csv(PAIRED, sep="\t").query("panel == 'Q8' and k == 5")
    fixed = [r for r in cov_rows if r["covariate"] == COVARIATES[0] and
             r["adjustment"] == "unadjusted_same_subset" and r["candidate"] == D]
    error = replay(fixed, archived, ["study", "candidate", "comparator", "metric"], ["delta", "lo95", "hi95"], 1e-9)
    limore_held = {g for t in tasks if t.study == "LIMORE" for g in t.group}
    lim_count = len(limore_held & set(dt))
    cohort_sizes = {study: len({g for t in tasks if t.study == study for g in t.group}) for study in (*PAN, "LIMORE", "LICOB")}
    # The workbook join records conditions and matching denominators without exporting expression or response matrices.
    limore_rows = dt_rows[dt_rows.family_id.isin(limore_held)].copy()
    out = [
        write_table("H1V2_POSTHOC_SELECTIVE_RANKING.tsv", select_rows),
        write_table("H1V2_POSTHOC_SELECTIVE_SUPPORT_BY_FOLD.tsv", list(ranking_details.values())),
        write_table("H1V2_POSTHOC_MOA_STRATIFICATION.tsv", moa_rows),
        write_table("H1V2_POSTHOC_MOA_SUPPORT_BY_FOLD.tsv",
                    [{k: v for k, v in r.items() if k != "observed_samples"} | {"n": len(r["observed_samples"].split("|")) if r["observed_samples"] else 0}
                     for r in moa_details]),
        write_table("H1V2_POSTHOC_PROLIFERATION_AUDIT.tsv", cov_rows),
        write_table("H1V2_POSTHOC_COVARIATE_FIT_BY_DRUG.tsv", [d for *_, rows in cov_results for d in rows]),
        write_table("H1V2_DOUBLING_TIME_AVAILABILITY.tsv", availability(limore_rows, lim_count, source_count, cohort_sizes)),
        write_table("H1V2_LIMORE_DOUBLING_TIME_SUPPORT.tsv",
                    limore_rows[["family_id", "source_name", "cellosaurus_id", "Doubling time (hr)", "Culture Medium", "Culture Condition"]]),
    ]
    inputs = [PAIRED, STUDY / "receipt.json", Path(__file__), Path(__file__).with_name("v20_common.py"),
              LIMORE_REG, LIMORE_S1, DEPMAP, CTRP_META, GDSC_META, PRISM_META, LICOB_LABEL,
              SOURCE / "cross_holdout_roster.tsv", *RNA_SOURCES.values(), *(p for t in RNA_TASKS for p in task_files(t))]
    result = receipt("v20_priority45_receipt.json", out, inputs, sk_metrics_max_abs=auc_error,
                     archived_rho_max_abs=error, new_model_fits=0, proliferation_genes=GENES,
                     measured_doubling_time_matched=lim_count, limore_source_doubling_time_values=source_count,
                     source_models_in_limore_registry=registered_count, limore_total=len(limore_held))
    print(result["checks"], flush=True)


if __name__ == "__main__":
    main()
