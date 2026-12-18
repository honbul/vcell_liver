"""Frozen family-cluster sensitivity and fixed-panel Top-5 diversity."""
from collections import Counter, defaultdict
import json
import os

import numpy as np
import pandas as pd

from followup_h2.common import sha256
from followup_h2.inference import DRAWS, Resampling, diversity_bundle, mean_across, measure, summarize
from followup_h2_e4.data import cpu_threads
from followup_h2_e4.forecast import PERSONAL as E4_PERSONAL
from followup_h2_e4.model import KERNEL_ONLY
from followup_h2_e5.score import ANCHOR_ONLY, TRACK_ARMS, adjudicate, planned_pairs
from nextgen_h2.assets import KEY
from nextgen_h2.metrics import ScoreBlock
from vc_build.io import publish_json

from trackb_blocks import (CHEM, E4, INSCREEN, SCOPES, SHARED, V2, V3, indexed, lookup, scoped, top_scores)
from trackb_provenance import ROSTER, ROSTER_SHA, outputs
from trackb_replay import ARCHIVE, E4_ROOT, LEGACY, TABLES, archived_inputs, panels, read, require_replay, timestamp

E4_NAMES = {"C2": "E4-C2", "C3": "E4-C3"}
EXTRA_E4 = (KERNEL_ONLY, *E4_NAMES.values())
EXTRA_E1 = (CHEM, "F01-only")
COMPONENTS = ANCHOR_ONLY | {CHEM: "rc", "F01-only": "e1_zero", KERNEL_ONLY: E4_PERSONAL}
GO = {
    ("CrossScreen", "lincs_observed", "spearman", "Sel-Pooled"),
    ("CrossScreen", "all", "ndcg_at_5", "Sel-Pooled"),
    ("CrossScreen", "lincs_observed", "spearman", "Sel-LOSO"),
    *(("DRP", "lincs_observed", "spearman", x) for x in ("C1", "C2", "C3", V2)),
    ("DRP", "all", "ndcg_at_5", V2),
    ("GDSC1", "all", "ndcg_at_5", V2),
    ("GDSC1", "lincs_observed", "spearman", V2),
    ("GDSC1", "lincs_observed", "spearman", E4),
    ("LIMORE", "lincs_observed", "spearman", V2),
}


def roster_and_merges(runs):
    assert sha256(ROSTER) == ROSTER_SHA
    roster = pd.read_parquet(ROSTER)
    assert roster.index.is_unique and roster.index.name == "cell_id"
    assert set(roster.columns) == {"family", "lineage_group", "tissue"} and not roster.isna().any().any()
    assert (len(roster), roster.lineage_group.nunique(), roster.family.nunique(), roster.tissue.nunique()) == (1014, 991, 980, 28)
    assert roster.groupby("lineage_group").family.nunique().eq(1).all()
    counts = {}
    coverage = {}
    for track, cohort, parts, groups in runs:
        all_rows = pd.concat([f[["cell_id", "lineage_group"]] for _, f in parts], ignore_index=True)
        valid = all_rows.cell_id.isin(roster.index)
        mapped_ids = sorted(all_rows.loc[valid, "cell_id"].unique())
        old = all_rows.lineage_group.nunique()
        apply = cohort in ("CrossScreen", "DRP", "GDSC1")
        mapped = all_rows.cell_id.map(roster.family)
        new = mapped.fillna("unmapped_lineage:" + all_rows.lineage_group.astype(str)) if apply else all_rows.lineage_group
        if track in ("T1", "T2"):
            assert valid.all() and old == 991 and new.nunique() == 980
            assert all_rows.lineage_group.equals(all_rows.cell_id.map(roster.lineage_group))
        nids = all_rows.cell_id.nunique()
        counts[cohort] = all_rows.groupby("cell_id").size().to_dict()
        coverage[cohort] = {"rows": len(all_rows), "mapped_rows": int(valid.sum()), "row_coverage": float(valid.mean()),
                            "sample_ids": nids, "mapped_sample_ids": len(mapped_ids),
                            "sample_id_coverage": len(mapped_ids) / nids, "old_lineages": old,
                            "new_family_clusters": int(new.nunique()), "relabeled": apply,
                            "unmapped_sample_ids": sorted(set(all_rows.cell_id) - set(mapped_ids)),
                            "overlapping_ids_if_not_used": mapped_ids if not apply else []}
    merged = []
    for family, f in roster.groupby("family", sort=True):
        n = f.lineage_group.nunique()
        if n < 2:
            continue
        mapping = [{"cell_id": str(c), "lineage_group": q.lineage_group, "tissue": q.tissue}
                   for c, q in f.sort_index().iterrows()]
        merged.append({"family": family, "old_lineage_count": n, "net_merge": n - 1, "cell_ids": len(f),
                       "member_mapping_json": json.dumps(mapping, ensure_ascii=False),
                       "lineage_groups_json": json.dumps(sorted(f.lineage_group.unique())),
                       "tissues_json": json.dumps(sorted(f.tissue.unique())),
                       **{f"{c}_rows": sum(t.get(cell, 0) for cell in f.index) for c, t in counts.items()}})
    assert sum(d["net_merge"] for d in merged) == 11
    return roster, merged, coverage


def relabel(f, roster, apply):
    if not apply:
        return f
    labels = f.cell_id.map(roster.family)
    return f.assign(lineage_group=labels.fillna("unmapped_lineage:" + f.lineage_group.astype(str)))


class Baselines:
    def __init__(self):
        self.e5 = indexed(ARCHIVE / "E5_PAIRED_95CI.tsv")
        self.e1 = indexed(LEGACY / "E1_E4_E5_PAIRED_95CI.tsv")
        registered_e4 = read(E4_ROOT / "score/score_receipt.json")
        assert registered_e4["test_sha256"] == sha256(E4_ROOT / "tests/test_receipt.json")
        self.e4_files = {}
        for filename in ("E4_METRICS.tsv", "E4_PAIRED_95CI.tsv"):
            p = E4_ROOT / "score" / filename
            d = sha256(p)
            assert registered_e4["outputs"][filename] == d
            self.e4_files[str(p)] = d
        raw = pd.read_csv(E4_ROOT / "score/E4_PAIRED_95CI.tsv", sep="\t", dtype={"fold": str})
        raw["contrast"] = raw.contrast.map(lambda s: " - ".join(E4_NAMES.get(a, a) for a in s.split(" - ")))
        self.e4 = raw.set_index(self.e5.index.names, verify_integrity=True)
        paths = [ARCHIVE / "E5_METRICS.tsv", LEGACY / "E1_E4_E5_METRICS.tsv", E4_ROOT / "score/E4_METRICS.tsv"]
        self.metric = []
        for i, p in enumerate(paths):
            df = pd.read_csv(p, sep="\t", dtype={"fold": str}, float_precision="round_trip")
            if i == 2:
                df["arm"] = df.arm.replace(E4_NAMES)
            self.metric.append(df.set_index(["cohort", "support", "screen", "fold", "metric", "arm"],
                                            verify_integrity=True))

    def pairs(self, track, cohort, arms):
        catalog = dict(planned_pairs(track))
        origins = dict.fromkeys(catalog, "E5")
        for base, origin, extra in ((self.e1, "E1-E4-E5 prior audit", EXTRA_E1), (self.e4, "E4", EXTRA_E4)):
            if not set(extra).intersection(arms):
                continue
            names = base.xs((cohort, "all", "macro", "all", "spearman"),
                            level=base.index.names[:-1]).index
            for pair in names:
                a, b = pair.split(" - ", 1)
                if a in arms and b in arms and (a in extra or b in extra) and pair not in catalog:
                    catalog[pair] = {a: 1., b: -1.}
                    origins[pair] = origin
        return list(catalog.items()), origins

    def ci(self, row, origin):
        a, b = row["contrast"].split(" - ", 1)
        prefix = tuple(str(row[k]) for k in self.e5.index.names[:-1])
        table = {"E5": self.e5, "E1-E4-E5 prior audit": self.e1, "E4": self.e4}[origin]
        if origin == "E1-E4-E5 prior audit" and row["track"] == "T3":
            prefix = (*prefix[:2], "macro", "all", prefix[4])
        return lookup(table, prefix, a, b)

    def point(self, row):
        arm = row["arm"]
        i = 1 if arm in EXTRA_E1 else 2 if arm in EXTRA_E4 else 0
        tab = self.metric[i]
        prefix = tuple(str(row[k]) for k in tab.index.names)
        if i == 1 and row["track"] == "T3":
            prefix = (*prefix[:2], "macro", "all", *prefix[4:])
        v = float(tab.loc[prefix, "value"])
        assert np.isfinite(v)
        return v


def sign(lo, hi):
    return "positive" if lo > 0 else "negative" if hi < 0 else "includes_zero"


def assess(row, old, origin, gate):
    d, lo, hi = old
    delta = row["delta"]
    assert abs(delta - d) < (1e-8 if origin != "E5" and row["metric"] == "interaction_spearman" else 1e-9)
    c0, c1 = sign(lo, hi), sign(row["lo95"], row["hi95"])
    a, b = row["contrast"].split(" - ", 1)
    primary = ((a == V3 and b in (V2, E4, CHEM, "F01-only", "C1", "C2", "C3", "Sel-Pooled", "Sel-LOSO"))
               or (a == INSCREEN and b == SHARED))
    width = hi - lo
    relation = "opposite_signed" if {c0, c1} == {"positive", "negative"} else "same" if c0 == c1 else "changed_zero_crossing"
    return row | {"source_991": origin, "delta_991": d, "lo95_991": lo, "hi95_991": hi,
                  "delta_980": delta, "lo95_980": row["lo95"], "hi95_980": row["hi95"],
                  "width_980_over_991": (row["hi95"] - row["lo95"]) / width if width > 0 else None,
                  "width_ratio_na_reason": "zero_width_991" if width <= 0 else None,
                  "ci_sign_991": c0, "ci_sign_980": c1, "ci_sign_preserved": c0 == c1,
                  "ci_sign_change": relation, "point_sign_preserved": bool(np.sign(delta) == np.sign(d)),
                  "primary": primary, "registered_go_contrast": gate}


def weighted_distance(members, weights, n_drugs):
    sets, membership = np.unique(np.sort(members, axis=1), return_inverse=True, axis=0)
    incidence = np.zeros((len(sets), n_drugs), dtype=np.float64)
    incidence[np.arange(len(sets))[:, None], sets] = 1
    overlap = incidence @ incidence.T
    distance = 1 - overlap / (10 - overlap)
    compressed = np.zeros((len(sets), len(weights)))
    np.add.at(compressed, membership, weights.T)
    counts = np.bincount(membership, minlength=len(sets))
    assert len(members) > 1
    denom = weights.sum(axis=1) ** 2 - np.square(weights).sum(axis=1)
    assert (denom > 0).all()
    point = (counts @ distance @ counts) / (len(members) * (len(members) - 1))
    draws = np.einsum("ij,ij->i", compressed.T @ distance, compressed.T) / denom
    return point, draws, len(sets)


def jaccard_blocks(old, new, groups, arms, tag):
    seed_blocks = [Resampling(pd.concat([p[[KEY, "lineage_group"]] for _, p in seq], ignore_index=True), groups)
                   for seq in (old, new)]
    pooled = defaultdict(list)
    for (fold, p_991), (new_fold, p_980) in zip(old, new):
        assert fold == new_fold and len(p_991) == len(p_980)
        for screen, part in p_991.groupby("source_id", sort=True):
            layout = ScoreBlock(part, np.arange(len(part)), "all", fold, screen, groups, False)
            valid = layout.cell_eligible
            if not valid.any():
                continue
            family = (p_980.loc[part.index, ["cell_id", "lineage_group"]].drop_duplicates()
                      .set_index("cell_id", verify_integrity=True).lineage_group)
            groupings = (layout.lineages[valid], family.loc[layout.cells].to_numpy()[valid])
            weights = [r.panel(g, layout.clusters)[0] for r, g in zip(seed_blocks, groupings)]
            truth = layout.actual_top[valid]
            stamped = tag | {"screen": screen, "fold": str(fold), "n_samples_top5": int(valid.sum()),
                             "n_candidate_drugs": len(layout.drugs)}
            for arm in arms:
                forecast = layout.wide(part[arm].to_numpy())
                top, _ = top_scores(layout, forecast)
                matched = (top[:, :, None] == truth[:, None, :]).sum(axis=(1, 2))
                overlap = matched / (10 - matched)
                old_unique, old_boot = diversity_bundle(top, groupings[0])
                old_upper = float(np.quantile(old_boot, .975))
                yield "bias", stamped | {"arm": arm, "observed_richness": int(old_unique), "historical_upper95": old_upper}
                coverage = int(len(np.unique(top)))
                yield "table", stamped | {"arm": arm, "metric": "observed_unique_top5_sets",
                                          "scheme": "descriptive_fixed_panel", "value": int(old_unique),
                                          "n_drugs_ever_recommended": coverage,
                                          "observed_drug_coverage": coverage / len(layout.drugs),
                                          "ci_status": "descriptive_no_ci"}
                for scheme, w, cluster in zip(("991-lineage", "980-family"), weights, groupings):
                    dist, sample, unique = weighted_distance(top, w, len(layout.drugs))
                    assert unique == old_unique
                    accuracy = (w @ overlap) / w.sum(axis=1)
                    records = (("top5_jaccard_vs_truth", float(overlap.mean()), accuracy),
                               ("inter_sample_top5_jaccard_distance", float(dist), sample))
                    for metric, value, draws in records:
                        assert np.isfinite(draws).all() and (draws >= -1e-12).all() and (draws <= 1 + 1e-12).all()
                        lo, hi = np.quantile(draws, [.025, .975])
                        yield "table", stamped | {"arm": arm, "metric": metric, "scheme": scheme, "value": value,
                                                  "lo95": float(lo), "hi95": float(hi), "draws": DRAWS,
                                                  "cluster_count": len(set(cluster)), "ci_status": "paired_cluster_weights"}
                        pooled[arm, metric, scheme].append((screen, value, draws))
    for (arm, metric, scheme), parts in pooled.items():
        value = float(mean_across((screen, v) for screen, v, _ in parts))
        draws = mean_across((screen, sample) for screen, _, sample in parts)
        lo, hi = np.quantile(draws, [.025, .975])
        yield "table", tag | {"screen": "macro", "fold": "all", "arm": arm, "metric": metric, "scheme": scheme,
                              "value": value, "lo95": float(lo), "hi95": float(hi), "draws": DRAWS,
                              "ci_status": "paired_cluster_weights", "n_blocks": len(parts)}


def interval_summary(rows):
    c = Counter(r["ci_sign_change"] for r in rows)
    return {"rows": len(rows), "same": c["same"], "changed_zero_crossing": c["changed_zero_crossing"],
            "opposite_signed": c["opposite_signed"], "point_sign_preserved": sum(r["point_sign_preserved"] for r in rows)}


def main():
    cpu_threads()
    gate = require_replay()
    start = timestamp()
    runs = panels(include_e1=True, include_e4_details=True)
    roster, merges, coverage = roster_and_merges(runs)
    print("family_roster", len(merges), "multi-lineage families, net reduction", sum(r["net_merge"] for r in merges), flush=True)
    baselines = Baselines()
    metrics, contrasts, redos, diversity, bias = [], [], [], [], []
    for track, cohort, p, groups in runs:
        arms = (*TRACK_ARMS[track], *(a for a in (*EXTRA_E1, *EXTRA_E4) if a in p[0][1]))
        pairs, origins = baselines.pairs(track, cohort, arms)
        replaced = [(f, relabel(frame, roster, coverage[cohort]["relabeled"])) for f, frame in p]
        for scope in SCOPES:
            subset = [(f, scoped(frame, scope)) for f, frame in replaced]
            baseline = [(f, scoped(frame, scope)) for f, frame in p]
            tag = {"track": track, "cohort": cohort, "support": scope, "layer": "posthoc_family_sensitivity"}
            blocks = measure(subset, groups, arms, components=COMPONENTS)
            bookkeeping = {a: {"arm": a} for a in arms}
            points, intervals = summarize(blocks, tag, bookkeeping, pairs)
            as_rows = [row | {"screen": "macro", "fold": "all"} for row in intervals]
            for block in blocks:
                _, by_block = summarize([block], tag, bookkeeping, pairs)
                as_rows.extend(row | {"screen": block.screen, "fold": str(block.fold)} for row in by_block)
            for row in points:
                if row["metric"] == "unique_top5_sets":
                    continue
                v = baselines.point(row)
                limits = 1e-8 if row["metric"] == "interaction_spearman" and row["arm"] in (*EXTRA_E1, *EXTRA_E4) else 1e-9
                assert abs(row["value"] - v) < limits, (row, v)
                metrics.append(row | {"value_991": v, "value_980": row["value"],
                                      "same_points_abs_diff": abs(row["value"] - v)})
            for row in as_rows:
                origin = origins[row["contrast"]]
                if origin == "E5":
                    redos.append(row)
                if row["metric"] == "unique_top5_sets":
                    continue
                a, b = row["contrast"].split(" - ", 1)
                go = a == V3 and row["screen"] == "macro" and (cohort, scope, row["metric"], b) in GO
                contrasts.append(assess(row, baselines.ci(row, origin), origin, go))
            for kind, row in jaccard_blocks(baseline, subset, groups, arms, tag):
                (diversity if kind == "table" else bias).append(row)
        print(cohort, len(arms), len(pairs), {k: v for k, v in coverage[cohort].items() if isinstance(v, (int, float))},
              flush=True)
    e5_receipt, _ = archived_inputs()
    rerun = adjudicate(pd.DataFrame(redos))
    assert len([r for r in contrasts if r["registered_go_contrast"]]) == len(GO)
    files = [outputs(pd.DataFrame(merges), "E5_FAMILY980_MERGED_CLUSTERS.tsv"),
             outputs(pd.DataFrame(metrics), "E5_FAMILY980_METRICS.tsv"),
             outputs(pd.DataFrame(contrasts), "E5_FAMILY980_PAIRED_95CI.tsv"),
             outputs(pd.DataFrame(diversity), "E5_TOP5_DIVERSITY_JACCARD.tsv")]
    missing = [x for x in bias if x["historical_upper95"] + 1e-9 < x["observed_richness"]]
    assert missing
    book = {
        "job_id": os.environ["SLURM_JOB_ID"], "started_at_utc": start, "finished_at_utc": timestamp(),
        "machine_replay_passed_at_utc": gate["passed_at_utc"], "roster_sha256": ROSTER_SHA,
        "draws": DRAWS, "seed": 495123, "retrained_models": 0, "refits": 0, "reselected_policies": 0,
        "coverage": coverage, "merged_families": len(merges), "net_lineage_reduction": sum(r["net_merge"] for r in merges),
        "ci_signs": {k: interval_summary(v) for k, v in (
            ("all", contrasts), ("primary", [r for r in contrasts if r["primary"]]),
            ("registered_go", [r for r in contrasts if r["registered_go_contrast"]]))},
        "registered_decision": e5_receipt["comparison"]["decision"], "family_sensitivity_decision": rerun,
        "roster_rule": "Use exact roster cell ID for CrossScreen, DRP and GDSC1. Group unmatched IDs by original lineage in a separate namespace. Leave LIMORE and LICOB lineage/donor units untouched.",
        "bootstrap_rule": "Same Resampling implementation. The RNG constructs lineage weights before scaffold weights, so varying lineage cardinality also changes the Monte Carlo scaffold draws.",
        "jaccard_rule": "Stable rank-5 sets by compound_id on finite observed candidates. Positive cluster weights; pair product weights for the off-diagonal normalized U-statistic.",
        "richness_bias": {"checks": len(bias), "observed_above_historical_upper95": len(missing),
                          "example": max(missing, key=lambda x: x["observed_richness"] - x["historical_upper95"]),
                          "historical_draws_seed": 961007},
        "e4_input_sha256": baselines.e4_files,
        "output_sha256": {f.name: sha256(f) for f in files},
    }
    publish_json(TABLES / "e5_trackb_family_receipt.json", book)


if __name__ == "__main__":
    main()
