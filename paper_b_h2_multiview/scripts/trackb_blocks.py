"""Matched-block performance, frozen potency swaps and Top-5 turnover."""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from followup_h2.common import sha256
from followup_h2.inference import DRAWS, Resampling, measure, summarize
from followup_h2_e4.data import cpu_threads
from followup_h2_e5.score import ANCHOR_ONLY
from nextgen_h2.assets import KEY
from nextgen_h2.metrics import ScoreBlock
from vc_build.io import publish_json

from trackb_provenance import outputs
from trackb_replay import ARCHIVE, LEGACY, TABLES, panels, require_replay, timestamp

V3, V2, E4 = "H2-v3-Combined", "H2-v2", "H2-LOSO-Full"
CHEM, SHARED, INSCREEN, P1 = "Cchem-int", "P3B-Shared", "P3B-InScreen", "P1-Minimax"
SCOPES = ("all", "lincs_observed", "lincs_unobserved")
WITHIN = {"T1": (E4, P1, SHARED, "C1"), "T2": (V2, E4, CHEM, "C2"), "T3": (V2, E4, CHEM)}
CI_KEYS = ["cohort", "support", "screen", "fold", "metric", "contrast"]


def scoped(part, scope):
    return part if scope == "all" else part.loc[part.lincs_observed.eq(scope == "lincs_observed")]


def indexed(file):
    p = pd.read_csv(file, sep="\t", float_precision="round_trip", dtype={"fold": str})
    return p.set_index(CI_KEYS, verify_integrity=True)


def lookup(table, prefix, a, b):
    for sign, (left, right) in ((1, (a, b)), (-1, (b, a))):
        mark = (*prefix, f"{left} - {right}")
        if mark in table.index:
            r = table.loc[mark]
            assert r.draws == DRAWS
            result = (r.delta, r.lo95, r.hi95) if sign > 0 else (-r.delta, -r.hi95, -r.lo95)
            assert np.isfinite(result).all()
            return tuple(float(x) for x in result)
    raise KeyError((*prefix, a, b))


def previously_unscored(cross, groups):
    """Only two missing CrossScreen pairs need fresh paired intervals at 991."""
    new_arms = (V3, P1, SHARED)
    contrasts = [(f"{V3} - {b}", {V3: 1., b: -1.}) for b in new_arms[1:]]
    result = []
    for sup in ("all", "lincs_observed"):
        blocks = measure([(f, scoped(p, sup)) for f, p in cross], groups, new_arms, components=ANCHOR_ONLY)
        tags = {"cohort": "CrossScreen", "support": sup}
        for block in blocks:
            _, ci = summarize([block], tags, {a: {"arm": a} for a in new_arms}, contrasts)
            result.extend(row | {"screen": block.screen, "fold": str(block.fold)} for row in ci)
    return pd.DataFrame(result).set_index(CI_KEYS, verify_integrity=True)


def supports(layout, panel):
    roster = panel[[KEY, "lincs_observed"]].drop_duplicates().set_index(KEY, verify_integrity=True)
    return {"rows": len(panel), "n_samples": len(layout.cells), "n_top5_eligible_samples": int(layout.cell_eligible.sum()),
            "n_drugs_total": len(roster), "n_drugs_lincs_obs": int(roster.lincs_observed.sum()),
            "lincs_obs_frac": float(roster.lincs_observed.mean())}


def pairs_by_block(tag, track, archived, prior, extra):
    corrections = [(V3, ref) for ref in WITHIN[track]]
    if track == "T2":
        corrections.append((INSCREEN, SHARED))
    for arm, ref in corrections:
        table, origin = archived, "registered_e5_replay_verified"
        if ref == CHEM:
            table, origin = prior, "reused_E1_E4_E5_paired_audit"
        if track == "T1" and ref in (P1, SHARED):
            table, origin = extra, "newly_paired_missing_e5_contrast"
        screen, fold = tag["screen"], str(tag["fold"])
        if ref == CHEM and track == "T3":
            # The prior table has a single-block macro for each external panel.
            screen, fold = "macro", "all"
        row = tag | {"record_type": "paired_performance", "arm": arm, "reference": ref, "ci_source": origin}
        for metric, scope, label in (("ndcg_at_5", "all", "ndcg5"), ("precision_at_5", "all", "precision5"),
                                     ("spearman", "lincs_observed", "obs_rho"), ("spearman", "all", "all_rho")):
            prefix = (tag["cohort"], scope, screen, fold, metric)
            vals = lookup(table, prefix, arm, ref)
            row.update({f"{label}_{field}": val for field, val in zip(("delta", "lo95", "hi95"), vals)})
        yield row


def top_scores(layout, columns):
    values = np.argsort(-np.where(np.isfinite(columns), columns, -np.inf), axis=1, kind="stable")[:, :5]
    valid = layout.cell_eligible
    scores = np.take_along_axis(layout.relevance, values, axis=1) @ layout.discount
    assert np.isfinite(scores[valid]).all() and (layout.ideal[valid] > 0).all()
    return values[valid], scores[valid] / layout.ideal[valid]


def fitted_views(layout, panel, arm):
    x = panel[arm]
    drug_mean = panel.groupby(KEY)[arm].mean().reindex(layout.drugs).to_numpy()
    wide = layout.wide(x.to_numpy())
    residual = wide - drug_mean
    means = np.where(np.isfinite(wide), drug_mean, np.nan)
    assert np.isfinite(drug_mean).all()
    return wide, residual, means, drug_mean


def ndcg_swap(layout, candidate, baseline, weights, tag):
    p3, r3, m3, _ = candidate
    p0, r0, m0, _ = baseline
    _, y00 = top_scores(layout, p0)
    _, y11 = top_scores(layout, p3)
    _, y10 = top_scores(layout, m3 + r0)
    _, y01 = top_scores(layout, m0 + r3)
    _, pure_v3 = top_scores(layout, m3)
    _, pure_base = top_scores(layout, m0)
    additive = {
        "total": y11 - y00,
        "intercept_only_no_personalization": pure_v3 - pure_base,
        "intercept_on_shared_baseline_residual": y10 - y00,
        "personalization_on_common_baseline_mean": y01 - y00,
        "nonlinear_interaction": y11 - y10 - y01 + y00,
        "intercept_shapley": (y10 - y00 + y11 - y01) / 2,
        "personalization_shapley": (y01 - y00 + y11 - y10) / 2,
    }
    np.testing.assert_allclose(additive["total"], additive["intercept_shapley"] + additive["personalization_shapley"],
                               rtol=0, atol=1e-14)
    den = weights.sum(axis=1)
    for term, d in additive.items():
        lo, hi = np.quantile((weights @ d) / den, [.025, .975])
        yield tag | {"record_type": "ndcg_frozen_swap", "metric": term, "value": float(d.mean()),
                     "lo95": float(lo), "hi95": float(hi), "draws": DRAWS, "base_ndcg": float(y00.mean()),
                     "new_ndcg": float(y11.mean()), "intercept_only_base_ndcg": float(pure_base.mean()),
                     "intercept_only_new_ndcg": float(pure_v3.mean())}


def potency(layout, panel, tag, views):
    mean_truth = panel.groupby(KEY).truth.mean().reindex(layout.drugs).to_numpy()
    available = panel.groupby(KEY).lincs_observed.first().reindex(layout.drugs).to_numpy()
    assert np.isfinite(mean_truth).all()
    for name, (_, _, _, pred) in views.items():
        for sup in SCOPES:
            use = np.ones(len(available), bool) if sup == "all" else available == (sup == "lincs_observed")
            y, p = mean_truth[use], pred[use]
            assert len(y) and np.isfinite(p).all()
            cor = spearmanr(y, p).statistic if len(y) >= 2 and np.ptp(y) > 0 and np.ptp(p) > 0 else None
            yield tag | {"record_type": "drug_mean_alignment", "support": sup, "arm": name,
                         "n_drugs_alignment": len(y), "drug_mean_rho": cor, "drug_mean_mae": float(np.abs(y - p).mean()),
                         "undefined_reason": "fewer_than_two_or_constant_drug_means" if cor is None else None}


def highlight(cohort, screen, fold):
    if cohort == "DRP" and ((screen == "GDSC2" and fold in (1, 2)) or screen == "PRISM20Q2"):
        return V2
    if cohort == "LICOB":
        return V2
    if cohort == "CrossScreen" and screen in ("CTRPv2", "GDSC2"):
        return E4
    return None


def turnover(layout, panel, tag, candidate, baseline):
    t3, _ = top_scores(layout, candidate[0])
    t0, _ = top_scores(layout, baseline[0])
    n3, n0 = (np.bincount(t.ravel(), minlength=len(layout.drugs)) for t in (t3, t0))
    change = n3 - n0
    assert int(change.sum()) == 0
    truth = panel.groupby(KEY).truth.mean().reindex(layout.drugs).to_numpy()
    rank = rankdata(-truth)
    avail = panel.groupby(KEY).lincs_observed.first().reindex(layout.drugs).to_numpy()
    for kind, signed in (("gain", change), ("loss", -change)):
        for position, i in enumerate(np.argsort(-signed, kind="stable")[:5], 1):
            if signed[i] <= 0:
                break
            yield tag | {"direction": kind, "rank_in_turnover": position, KEY: layout.drugs[i],
                         "truth_potency_rank": float(rank[i]), "truth_mean_sensitivity": float(truth[i]),
                         "lincs_observed": bool(avail[i]), "top5_new": int(n3[i]), "top5_base": int(n0[i]),
                         "top5_count_delta": int(change[i]), "top5_freq_delta": float(change[i] / len(t0)),
                         "drug_mean_new": float(candidate[3][i]), "drug_mean_base": float(baseline[3][i]),
                         "drug_mean_shift": float(candidate[3][i] - baseline[3][i])}


def main():
    gate = require_replay()
    started = timestamp()
    cpu_threads()
    archived = indexed(ARCHIVE / "E5_PAIRED_95CI.tsv")
    prior = indexed(LEGACY / "E1_E4_E5_PAIRED_95CI.tsv")
    diag, shifts = [], []
    seen = set()
    for track, cohort, p, groups in panels(include_e1=True):
        extra = previously_unscored(p, groups) if track == "T1" else None
        random = Resampling(pd.concat([f[[KEY, "lineage_group"]] for _, f in p], ignore_index=True), groups)
        for fold, part in p:
            for screen, block in part.groupby("source_id", sort=True):
                block = block.reset_index(drop=True)
                layout = ScoreBlock(block, np.arange(len(block)), "all", fold, screen, groups, False)
                tag = {"track": track, "cohort": cohort, "screen": screen, "fold": fold} | supports(layout, block)
                seen.add((cohort, screen, fold))
                paired = list(pairs_by_block(tag, track, archived, prior, extra))
                diag.extend(paired)
                names = (V3, V2, E4, CHEM) if CHEM in block else (V3, V2, E4)
                views = {a: fitted_views(layout, block, a) for a in names}
                diag.extend(potency(layout, block, tag, views))
                weights, _ = random.panel(layout.lineages[layout.cell_eligible], layout.clusters)
                for ref in (V2, E4):
                    t = tag | {"arm": V3, "reference": ref, "resampling": "991-lineage_conditioned_on_block"}
                    part = list(ndcg_swap(layout, views[V3], views[ref], weights, t))
                    assert any(d["metric"] == "total" for d in part)
                    for row in paired:
                        if row["arm"] == V3 and row["reference"] == ref:
                            total = next(d for d in part if d["metric"] == "total")
                            np.testing.assert_allclose([total[c] for c in ("value", "lo95", "hi95")],
                                                       [row["ndcg5_" + c] for c in ("delta", "lo95", "hi95")],
                                                       rtol=0, atol=1e-9)
                    diag.extend(part)
                selected = highlight(cohort, screen, fold)
                if selected:
                    shifts.extend(turnover(layout, block, tag | {"arm": V3, "reference": selected},
                                           views[V3], views[selected]))
    assert len(seen) == 16
    assert sum(r["record_type"] == "paired_performance" for r in diag) == 69
    assert sum(r["record_type"] == "ndcg_frozen_swap" for r in diag) == 16 * 2 * 7
    files = [outputs(pd.DataFrame(diag), "E5_SCREEN_FOLD_NDCG_DIAGNOSTIC.tsv"),
             outputs(pd.DataFrame(shifts), "E5_SCREEN_FOLD_TOP5_DRUG_SHIFTS.tsv")]
    publish_json(TABLES / "e5_trackb_screen_fold_receipt.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "started_at_utc": started, "finished_at_utc": timestamp(),
        "machine_replay_passed_at_utc": gate["passed_at_utc"],
        "blocks": len(seen), "diagnostic_rows": len(diag), "turnover_rows": len(shifts),
        "old_e1_audit_recomputed": False, "retrained_models": 0, "refits": 0, "reselected_policies": 0,
        "swap_interpretation": "Empirical frozen prediction drug means and residuals on each fixed test block; symmetric two-path Shapley attribution; not a causal or trained-intercept estimate.",
        "output_sha256": {p.name: sha256(p) for p in files},
    })


if __name__ == "__main__":
    main()
