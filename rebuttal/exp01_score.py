"""Score frozen joint holdouts with the registered E3 crossed resampling."""
import argparse
import os

import numpy as np
import pandas as pd

from shared import EXP01, MODEL_NAMES, receipt, table
from h3_closing_inputs import INPUTS, KEY, META, align, pin, read, read_frame
from followup_h2.common import native_rows, panel_hash
from followup_h2.e3 import ARMS, REFERENCES, column
from followup_h2.inference import measure, summarize
from followup_h2.score import OBSERVED, e3_validate
from followup_h2_e4.data import cpu_threads, internal_only
from vc_build.external import native_sensitivity

from e5_adapters import per_screen_intervals
from exp01_fit import CONTROLS, E3, FIXED, KNOWN, NESTED, SELECTION, SHARED, contract, output_column

POLICIES = {NESTED: "E3-Nested", FIXED: "E3-Fixed"}
METHODS = [SHARED, KNOWN] + [f"Hier-MTK-{arm}-{mode}" for arm in CONTROLS for mode in ("Shared", "Known")]


def verified_panels(split, cells):
    orig_split, _, historical, _ = e3_validate(E3)
    assert orig_split == split
    loaded, evidence = [], {}
    for f, old in enumerate(historical):
        folder = EXP01 / "forecasts" / str(f)
        lock = read(folder / "receipt.json")
        assert lock["selection_sha256"] == pin(SELECTION) and lock["fold"] == f
        assert lock["outer_query_outcomes_loaded"] == lock["external_cohort_access"] == 0
        assert not any(lock["role"]["overlap"].values())
        assert all(s["relative_residual"] <= 5e-5 for v in lock["fits"].values() for s in v.values())
        new = read_frame(folder / "predictions.parquet", lock["predictions_sha256"])
        assert new[META].equals(old[META])
        fallback = {}
        for ref in REFERENCES:
            measured = new[ref + "/observed"]
            np.testing.assert_array_equal(measured, old[ref + "/observed"])
            c1 = new[ref + "/C1-fallback"]
            error = float(np.abs(c1 - old[column("E3-Nested", ref, "C1")]).max())
            assert error == 0., error
            for policy in POLICIES:
                for model in METHODS:
                    np.testing.assert_array_equal(new.loc[~measured, output_column(policy, ref, model)], c1.loc[~measured])
            fallback[ref] = error
        new_values = [output_column(p, r, a) for p in POLICIES for r in REFERENCES for a in METHODS]
        assert np.isfinite(new[new_values]).all().all()
        evidence[str(f)] = lock | {"receipt_sha256": pin(folder / "receipt.json"),
                                   "C1_fallback_vs_archived_max_abs_diff": fallback}
        loaded.append(old.assign(**{k: new[k].to_numpy() for k in new_values}))
    return loaded, evidence


def contrasts():
    for policy, base_policy in POLICIES.items():
        for reference in REFERENCES:
            def m(a):
                return output_column(policy, reference, a)
            pairs = [(m(a), column(base_policy, reference, b)) for a in (SHARED, KNOWN) for b in ("C1", "H2-v2")]
            pairs += [(m(KNOWN), m(SHARED))]
            pairs += [(m(model), m(f"Hier-MTK-{a}-{mode}")) for model, mode in ((SHARED, "Shared"), (KNOWN, "Known"))
                      for a in CONTROLS]
            yield {"policy": policy, "reference": reference, "comparison": "within_policy"}, pairs
        yield {"policy": policy, "reference": "EXCLUDED vs INCLUDED", "comparison": "reference_sensitivity"}, [
            (output_column(policy, REFERENCES[0], a), output_column(policy, REFERENCES[1], a)) for a in METHODS]
    for reference in REFERENCES:
        yield {"policy": "Nested vs Fixed", "reference": reference, "comparison": "policy_sensitivity"}, [
            (output_column(NESTED, reference, a), output_column(FIXED, reference, a)) for a in (SHARED, KNOWN)]


def metadata():
    new = {output_column(p, r, a): {"policy": p, "reference": r, "model": a}
           for p in POLICIES for r in REFERENCES for a in METHODS}
    old = {column(p, r, a): {"policy": p, "reference": r, "model": a}
           for p in POLICIES.values() for r in REFERENCES for a in ARMS}
    return new | old


def score(index):
    name, support = [("DRP", "all"), ("DRP", OBSERVED), ("Liver", "all"), ("Liver", OBSERVED)][index]
    split, _, cells, reg = contract()
    frozen, seals = verified_panels(split, cells)
    panels = []
    for f, (role, old) in enumerate(zip(split["outer"], frozen)):
        truth = native_rows(role["query_drugs"], role["query_cells"], labels=True)
        assert panel_hash(truth) == role["query_roster_sha256"]
        truth = align(old, truth)
        full = old.assign(truth=native_sensitivity(truth).to_numpy(), tissue=old.cell_id.map(cells.tissue),
                          lineage_group=old.cell_id.map(cells.family))
        if name == "Liver":
            full = full.loc[full.tissue.eq(name)]
        if support == OBSERVED:
            full = full.loc[full["REF-EXCLUDED/observed"]]
        panels.append((f, full))
    group = reg.scaffold_block
    pooled = pd.concat([p for _, p in panels], ignore_index=True)
    if name == "DRP" and support == OBSERVED:
        assert (len(pooled), pooled[KEY].nunique(), pooled.lineage_group.nunique()) == (139353, 699, 980)
    tags = {"cohort": name, "support": support}
    arms = metadata()
    blocks = measure(panels, group, arms, crossed=True)
    points, _ = summarize(blocks, tags, arms, [], crossed=True)
    points = [p for p in points if p["metric"] != "unique_top5_sets"]
    for row in points:
        if row["screen"] == "macro":
            row.update(rows=len(pooled), parents=pooled[KEY].nunique(), cells=pooled.cell_id.nunique(),
                       lineages=pooled.lineage_group.nunique())
    for screen in sorted({b.screen for b in blocks}):
        screen_blocks = [b for b in blocks if b.screen == screen]
        by_screen, _ = summarize(screen_blocks, tags, arms, [], crossed=True)
        panel = pooled.loc[pooled.source_id.eq(screen)]
        for item in by_screen:
            if item["screen"] == "macro" and item["metric"] != "unique_top5_sets":
                points.append(item | {"screen": screen, "rows": len(panel), "parents": panel[KEY].nunique(),
                                      "cells": panel.cell_id.nunique(), "lineages": panel.lineage_group.nunique()})
    intervals = []
    for tag, pairs in contrasts():
        for item in per_screen_intervals(blocks, tags | tag, pairs, crossed=True):
            candidate, baseline = arms[item["model"]], arms[item["baseline"]]
            item["model"], item["baseline"] = candidate["model"], baseline["model"]
            item["model_paper"] = MODEL_NAMES[item["model"]]
            item["baseline_paper"] = MODEL_NAMES[item["baseline"]]
            item["model_policy"], item["baseline_policy"] = candidate["policy"], baseline["policy"]
            item["model_reference"], item["baseline_reference"] = candidate["reference"], baseline["reference"]
            sample = pooled
            if item["screen"] != "macro":
                fs = [p for f, p in panels if item["fold"] == "all" or f == item["fold"]]
                sample = pd.concat([p.loc[p.source_id.eq(item["screen"])] for p in fs])
            item.update(rows=len(sample), parents=sample[KEY].nunique(), cells=sample.cell_id.nunique(),
                        families=sample.lineage_group.nunique(),
                        resampling_axis={"lineage": "family980", "scaffold_x_lineage": "scaffold_x_family980",
                                         "scaffold": "scaffold"}[item["resampling"]])
            intervals.append(item)
    folder = EXP01 / "score_shards" / str(index)
    files = {"points.tsv": table(folder / "points.tsv", points), "intervals.tsv": table(folder / "intervals.tsv", intervals)}
    receipt(folder / "receipt.json", {"status": "PASS", "files": files, "cohort": name, "support": support,
        "forecast_receipts": seals, "input_sha256": INPUTS})


def finish():
    frames = {n: [] for n in ("points.tsv", "intervals.tsv")}
    refs = {}
    forecasts = None
    for index in range(4):
        folder = EXP01 / "score_shards" / str(index)
        note = read(folder / "receipt.json")
        refs[str(index)] = pin(folder / "receipt.json")
        if forecasts is None:
            forecasts = note["forecast_receipts"]
        assert note["forecast_receipts"] == forecasts and note["status"] == "PASS"
        for name, digest in note["files"].items():
            pin(folder / name, digest)
            frames[name].append(pd.read_csv(folder / name, sep="\t", float_precision="round_trip"))
    p, d = (pd.concat(frames[x], ignore_index=True) for x in frames)
    decision = []
    primary = d.loc[d.cohort.eq("DRP") & d.support.eq(OBSERVED) & d.screen.eq("macro")
                    & d.comparison.eq("within_policy") & d.reference.eq("REF-EXCLUDED")]
    for (policy, model), view in primary.loc[primary.model.isin((SHARED, KNOWN))].groupby(["policy", "model"]):
        def get(b, m, r):
            selected = view.loc[view.baseline.eq(b) & view.metric.eq(m) & view.resampling_axis.eq(r)]
            assert len(selected) == 1 and selected.iloc[0].eligible_screen_folds == 9
            return selected.iloc[0]
        y = get("C1", "spearman", "scaffold_x_family980")
        ndcg = get("C1", "ndcg_at_5", "family980")
        mode = "Shared" if model == SHARED else "Known"
        checks = {"rho_delta_ge_002": bool(y.delta >= .020), "rho_crossed_ci_lower_positive": bool(y.lo95 > 0),
                  "C2_crossed_ci_lower_positive": bool(get(f"Hier-MTK-C2-{mode}", "spearman", "scaffold_x_family980").lo95 > 0),
                  "C3_crossed_ci_lower_positive": bool(get(f"Hier-MTK-C3-{mode}", "spearman", "scaffold_x_family980").lo95 > 0),
                  "NDCG_family_ci_lower_ge_minus_001": bool(ndcg.lo95 >= -.010)}
        decision.append({"policy": policy, "model": model, "model_paper": MODEL_NAMES[model],
            "delta_vs_C1": y.delta, "lo95": y.lo95, "hi95": y.hi95, "gates": checks,
            "decision": "GO-DOUBLE-COLD" if all(checks.values()) else "NO-GO-NEW-CELL"})
    assert len(decision) == 4
    out = {"E3_HIER_MTK_METRICS.tsv": table(EXP01 / "E3_HIER_MTK_METRICS.tsv", p),
           "E3_HIER_MTK_PAIRED_95CI.tsv": table(EXP01 / "E3_HIER_MTK_PAIRED_95CI.tsv", d)}
    lock = read(SELECTION)
    receipt(EXP01 / "e3_hier_mtk_selection_receipt.json", {"status": "PASS", "choices": lock["choices"],
        "fixed": lock["fixed"], "forecasts": forecasts, "gate_results": decision, "draws": 2000, "seed": 495123,
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0, "output_sha256": out,
        "score_shard_receipts": refs, "input_sha256": INPUTS})


if __name__ == "__main__":
    cpu_threads()
    internal_only()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score", "finish"))
    cli.add_argument("index", nargs="?", type=int)
    args = cli.parse_args()
    if args.stage == "finish":
        finish()
    else:
        score(args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]))
