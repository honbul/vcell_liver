"""Compare the Held/core68 frozen predictions under both evaluation contracts."""
from time import perf_counter

import numpy as np
import pandas as pd

from shared import EXP02, ci_category, receipt, table
from h3_closing_inputs import INPUTS, pin, read, registry, require_slurm
from h3_closing_native import H3_MODELS, SEEDS, local_roster, split_overlap
from exp02_replay import ARCHIVE, ARCHIVE_SHA256, inputs
from native import CLAMP, DRAWS, SEED, stats

MODELS = {a: [f"{a}__{s}" for s in SEEDS] for a in H3_MODELS} | {
    "H2 held": ["H2 held"], "C1": ["C1"], "drug_mean": ["drug_mean"]}
PAIRS = [(a, b) for a in H3_MODELS for b in ("H2 held", "C1", "drug_mean")]


def panels(frames, masks=None):
    return [(int(name.rsplit("-", 1)[1]),
             (p if masks is None else p.loc[p.row_id.map(masks[name]).to_numpy()]).rename(columns={"H2": "H2 held"}))
            for name, p in frames.items()]


def main():
    start = perf_counter()
    require_slurm()
    gate = EXP02 / "core68_machine_replay_receipt.json"
    assert read(gate)["comparison"]["max_abs_diff"] == 0.
    frames, manifest, _ = inputs()
    roster, groups = local_roster(), registry()
    just_held = {"split_support": {s: manifest["split_support"][s] for s in frames}}
    overlaps, masks = split_overlap(frames, just_held, roster)
    assert overlaps.query_rows_crossing.sum() == 668
    before, before_ci = stats(panels(frames), groups, roster, "Held/core68", "core68", MODELS, PAIRS)
    after, after_ci = stats(panels(frames, masks), groups, roster, "Held/core68", "exclude_crossing_980",
                            MODELS, PAIRS)
    before_ci["interval_sign"] = ci_category(before_ci.lo95, before_ci.hi95)
    after_ci["interval_sign"] = ci_category(after_ci.lo95, after_ci.hi95)
    files = {}

    def write(name, data):
        files[name] = table(EXP02 / name, data)

    write("HELD68_NATIVE_METRICS.tsv", before)
    keys = ["screen", "fold", "metric", "model", "baseline", "cluster_axis"]
    compare_cols = ["delta", "lo95", "hi95", "interval_sign", "rows", "parents", "cells"]
    parallel = before_ci[before_ci.cluster_axis.isin(("global_lineage_991", "strengthened_family_980"))]
    ci_fields = ["delta", "lo95", "hi95", "interval_sign", "clusters_in_panel"]
    legacy = parallel.loc[parallel.cluster_axis.eq("global_lineage_991"), keys[:-1] + ci_fields]
    revised = parallel.loc[parallel.cluster_axis.eq("strengthened_family_980"), keys[:-1] + ci_fields]
    cluster = legacy.merge(revised, on=keys[:-1], suffixes=("_991", "_980"), validate="one_to_one")
    np.testing.assert_array_equal(cluster.delta_991, cluster.delta_980)
    width = cluster.hi95_991 - cluster.lo95_991
    cluster["width_980_over_991"] = (cluster.hi95_980 - cluster.lo95_980).div(width.where(width > 0))
    cluster["interval_sign_preserved"] = cluster.interval_sign_991.eq(cluster.interval_sign_980)
    write("HELD68_NATIVE_CLUSTER_WIDTH_SENSITIVITY.tsv", cluster)
    write("HELD68_NATIVE_PAIRED_95CI.tsv", before_ci)
    sensitivity = before_ci[keys + compare_cols].merge(after_ci[keys + compare_cols], on=keys,
        suffixes=("_full", "_excluded"), validate="one_to_one")
    sensitivity["analysis"] = "exclude_668_training_family_crossing_rows"
    sensitivity["delta_change"] = sensitivity.delta_excluded - sensitivity.delta_full
    sensitivity["point_sign_preserved"] = np.sign(sensitivity.delta_excluded) == np.sign(sensitivity.delta_full)
    raw = before_ci.loc[before_ci.metric.isin(["interaction_spearman", "interaction_pearson"])]
    clamped = before_ci.loc[before_ci.metric.str.endswith("_clamped")].assign(
        metric=lambda f: f.metric.str.replace("_clamped$", "", regex=True))
    clamp = raw[keys + compare_cols].merge(clamped[keys + compare_cols], on=keys, validate="one_to_one",
        suffixes=("_raw", "_clamped"))
    clamp["analysis"] = "clamp_at_1e-9"
    clamp["delta_change"] = clamp.delta_clamped - clamp.delta_raw
    clamp["point_sign_preserved"] = np.sign(clamp.delta_clamped) == np.sign(clamp.delta_raw)
    write("HELD68_NATIVE_EXCLUSION_SENSITIVITY.tsv", pd.concat([sensitivity, clamp], ignore_index=True))
    write("HELD68_NATIVE_EXCLUSION_METRICS.tsv", after)
    write("HELD68_NATIVE_EXCLUSION_ROSTER.tsv", overlaps)
    wrap = before_ci.loc[before_ci.model.eq("Champion") & before_ci.baseline.eq("H2 held")
                         & ~before_ci.cluster_axis.eq("strengthened_family_980")]
    old = pd.read_csv(ARCHIVE, sep="\t", float_precision="round_trip")
    pin(ARCHIVE, ARCHIVE_SHA256)
    old = old.loc[old.model.eq("Champion")]
    fields = ["screen", "metric", "model", "baseline", "delta", "lo95", "hi95",
              "delta_seed_sd", "rows", "parents", "evaluator"]
    comparison = wrap[fields + ["cluster_axis", "interval_sign"]].merge(old[fields],
        how="outer", on=["screen", "metric", "model", "baseline"],
        suffixes=("_native", "_core68"), validate="one_to_one")
    family = before_ci.loc[before_ci.model.eq("Champion") & before_ci.baseline.eq("H2 held")
                           & before_ci.cluster_axis.eq("strengthened_family_980")]
    comparison = comparison.merge(family[["screen", "metric", "lo95", "hi95", "interval_sign"]].rename(
        columns={"lo95": "lo95_native_980", "hi95": "hi95_native_980", "interval_sign": "interval_sign_native_980"}),
        on=["screen", "metric"], how="left", validate="one_to_one")
    comparison["native_980_over_991_ci_width"] = ((comparison.hi95_native_980 - comparison.lo95_native_980) /
        (comparison.hi95_native - comparison.lo95_native))
    comparison["native_980_ci_sign_preserved"] = np.where(comparison.lo95_native_980.notna(),
        comparison.interval_sign.eq(comparison.interval_sign_native_980), np.nan)
    comparison["core68_vs_native_point_sign_preserved"] = np.where(
        comparison.delta_native.notna() & comparison.delta_core68.notna(),
        np.sign(comparison.delta_native) == np.sign(comparison.delta_core68), np.nan)
    write("HELD68_NATIVE_VS_CORE68_COMPARISON.tsv", comparison)
    receipt(EXP02 / "exp02_receipt.json", {
        "status": "PASS", "models_retrained": 0, "core68_max_abs_diff": 0., "draws": DRAWS,
        "seed": SEED, "interaction_null_clamp": CLAMP, "elapsed_python_seconds": perf_counter() - start,
        "rows": 45428, "parents": 36, "family_crossing_rows_excluded": 668,
        "output_sha256": files, "input_sha256": INPUTS,
    })


if __name__ == "__main__":
    main()
