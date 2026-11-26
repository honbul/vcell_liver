"""Native scoring units and paired, fixed-panel cluster inference."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from h3_closing_native import boot_points
from nextgen_h2.metrics import CELL, DRUG, ScoreBlock, center_interactions, correlation

DRUG_METRICS = (*DRUG, "interaction_spearman_clamped", "interaction_pearson_clamped")
CELL_METRICS = tuple(CELL)
SEED = 318743
DRAWS = 2000
CLAMP = 1e-9
NATIVE = "Native"


def units(parts, groups, scope, support, models):
    drug, cell = [], []
    for fold, panel in parts:
        for screen, frame in panel.groupby("source_id", sort=True):
            layout = ScoreBlock(frame, np.arange(len(frame)), scope, fold, screen, groups, True)
            actual = np.where(np.abs(layout.residual) <= CLAMP, 0., layout.residual)
            truth_rank = rankdata(actual, axis=0, nan_policy="omit")
            for model in models:
                values = frame[model].to_numpy()
                d, c = layout.score(values, model, support)
                residual = center_interactions(layout.wide(values))
                residual = np.where(np.abs(residual) <= CLAMP, 0., residual)
                pred_rank = rankdata(residual, axis=0, nan_policy="omit")
                keep = layout.drug_eligible
                d["interaction_spearman_clamped"] = correlation(truth_rank, pred_rank)[keep]
                d["interaction_pearson_clamped"] = correlation(actual, residual)[keep]
                drug.append(d)
                cell.append(c)
    return pd.concat(drug, ignore_index=True), pd.concat(cell, ignore_index=True)


def bootstrap(units, metrics, axis, groups=None, *, per_fold=False):
    current = units
    if groups is not None:
        current = units.assign(cluster=units.unit.map(groups))
        assert current.cluster.notna().all()
    p, b, n = boot_points(current, metrics)
    panels = [(screen, "all", p[screen], b[screen], n) for screen in p]
    if per_fold:
        for (screen, fold), group in current.groupby(["screen", "fold"], sort=True):
            op, ob, on = boot_points(group, metrics)
            panels.append((screen, str(fold), op[screen], ob[screen], on))
    return [(axis, *p) for p in panels]


def stats(parts, source, roster, scope, support, models, pairs, *, per_fold=False):
    all_columns = list(dict.fromkeys(k for cols in models.values() for k in cols))
    drug, cell = units(parts, source, scope, support, all_columns)
    specs = [
        (drug, DRUG_METRICS, "transitive_scaffold", None),
        (cell, CELL_METRICS, "global_lineage_991", roster.lineage_group),
        (cell, CELL_METRICS, "strengthened_family_980", roster.family),
    ]
    points, intervals = [], []
    for data, metrics, cluster_axis, group in specs:
        for axis, screen, fold, p, boot, nclusters in bootstrap(data, metrics, cluster_axis, group, per_fold=per_fold):
            matching = [d for f, d in parts if fold == "all" or str(f) == fold]
            panel = pd.concat([d if screen == "macro" else d.loc[d.source_id.eq(screen)] for d in matching])
            for metric in metrics:
                count = data[(screen == "macro") | data.screen.eq(screen)]
                if fold != "all":
                    count = count.loc[count.fold.eq(int(fold))]
                tag = {"scope": scope, "support": support, "evaluator": NATIVE, "screen": screen, "fold": fold,
                       "metric": metric, "rows": len(panel), "parents": panel.compound_id.nunique(),
                       "cells": panel.cell_id.nunique(), "n_screen_fold_units": len(count) // len(all_columns)}
                means, bs = {}, {}
                for model, cols in models.items():
                    vals = np.array([p[metric, k] for k in cols])
                    means[model] = vals
                    bs[model] = np.array([boot[metric, k] for k in cols])
                    if axis == "strengthened_family_980":
                        continue
                    sd = vals.std(ddof=1) if len(vals) > 1 else np.nan
                    points.append(tag | {"model": model, "seed": "mean" if len(vals) > 1 else "fixed",
                                         "value": vals.mean(), "seed_sd": sd})
                    if len(vals) > 1:
                        points.extend(tag | {"model": model, "seed": k.rsplit("__", 1)[-1],
                                             "value": x, "seed_sd": np.nan} for k, x in zip(cols, vals))
                for a, q in pairs:
                    ma, mq = means[a], means[q]
                    va, vq = bs[a], bs[q]
                    delta = ma - mq
                    lo, hi = np.quantile(va.mean(axis=0) - vq.mean(axis=0), [.025, .975])
                    fields = {"candidate_value": ma.mean(), "baseline_value": mq.mean(),
                              "delta": delta.mean(), "lo95": lo, "hi95": hi,
                              "delta_seed_sd": delta.std(ddof=1) if len(delta) > 1 else np.nan}
                    if len(delta) > 1:
                        fields.update({f"delta_seed_{i}": x for i, x in enumerate(delta)})
                    clusters_here = count.cluster if group is None else count.unit.map(group)
                    intervals.append(tag | {"model": a, "baseline": q, **fields,
                                            "cluster_axis": axis, "clusters_in_rng": nclusters,
                                            "clusters_in_panel": clusters_here.nunique(),
                                            "draws": DRAWS, "seed": SEED})
    result = pd.DataFrame(intervals)
    assert np.isfinite(result[["delta", "lo95", "hi95"]]).all().all()
    return pd.DataFrame(points), result
