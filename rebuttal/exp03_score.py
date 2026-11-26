"""Score the complete CrossScreen panels with paired 991-lineage and 980-family intervals."""
import numpy as np
import pandas as pd

from shared import EXP03, receipt, table
from h3_closing_inputs import E5, E5_SCORE, INPUTS, KEY, META, align, pin, read, read_frame
from h3_closing_native import load_e5, local_roster
from followup_h2.common import panel_hash
from followup_h2.inference import measure, summarize
from followup_h2_e4.data import cpu_threads, internal_only, registry, source_rows
from followup_h2_e4.model import LOSO, POOLED
from followup_h2_e5.forecast import E4_ARM, V2
from followup_h2_e5.score import ANCHOR_ONLY
from followup_h2_e5.select import COMBINED, P1, SHARED
from vc_build.external import native_sensitivity

from e5_adapters import per_screen_intervals
from exp03_fit import CHEM, CHEM_POOL, HIER, MINIMAX, MINIMAX_POOL, MODELS, split_lock

ARCHIVE_MODELS = ("C1", "H2-v1", V2, E4_ARM, POOLED, LOSO, P1, SHARED, COMBINED)
CHEM_PAIRS = [(CHEM, r) for r in ARCHIVE_MODELS] + [(CHEM_POOL, CHEM), (CHEM_POOL, COMBINED)]
SENSITIVITY_PAIRS = [(HIER, r) for r in (COMBINED, SHARED, CHEM, "C1", "H2-v1", E4_ARM, LOSO, POOLED, V2, P1)]
SENSITIVITY_PAIRS += [(MINIMAX, r) for r in (P1, COMBINED, CHEM, MINIMAX_POOL)] + [(MINIMAX_POOL, P1)]
COMPONENTS = ANCHOR_ONLY | {CHEM: "__cchem_personal", CHEM_POOL: "__cchem_personal",
                             MINIMAX: f"__personal_{MINIMAX}", MINIMAX_POOL: f"__personal_{MINIMAX_POOL}"}


def main():
    cpu_threads()
    internal_only()
    split, _ = split_lock()
    score = read(E5 / "score/score_receipt.json", E5_SCORE)
    panels, verified = [], {}
    combined_receipts = {}
    # Validate all three prediction seals before opening any held-screen labels.
    for f in range(3):
        area = EXP03 / "forecasts" / str(f)
        evidence = read(area / "receipt.json")
        selected = EXP03 / "selection" / str(f) / "receipt.json"
        config = read(selected, evidence["selection_sha256"])
        assert config["kernel_base_allowlist"] == ["v1_base"]
        for proof in (config, evidence):
            assert proof["outer_query_outcomes_loaded"] == proof["external_cohort_access"] == 0
        fresh = read_frame(area / "predictions.parquet", evidence["predictions_sha256"])
        original = align(fresh, load_e5(f, score))
        np.testing.assert_array_equal(fresh.lincs_observed, original.lincs_observed)
        assert panel_hash(fresh) == evidence["query_roster_sha256"]
        assert evidence["C1_max_abs_diff"] < 1e-6 and evidence["C1_forward_max_abs_diff"] == 0.
        entry = evidence | {"receipt_sha256": pin(area / "receipt.json"), "policies": config["policies"],
                            "chemistry": config["chemistry"]}
        combined_receipts[str(f)] = entry
        verified[f] = fresh.assign(**{a: original[a].to_numpy() for a in (*ARCHIVE_MODELS, "__p1_personal")})
    receipt(EXP03 / "exp03_selection_receipt.json", {"status": "PASS", "folds": combined_receipts,
        "kernel_base_allowlist": ["v1_base"], "outer_query_outcomes_loaded": 0, "external_cohort_access": 0,
        "input_sha256": INPUTS})
    roster = local_roster()
    groups = registry().scaffold_block
    for f, fresh in verified.items():
        role = split["roles"][f"T1/{f}/outer"]
        truth = source_rows(role["query_parents"], role["query_screens"], labels=True)
        truth = align(fresh, truth)
        assert panel_hash(truth) == role["query_roster_sha256"]
        np.testing.assert_array_equal(fresh.lineage_group, fresh.cell_id.map(roster.lineage_group))
        panels.append((f, fresh.assign(truth=native_sensitivity(truth).to_numpy())))
    points, intervals = [], []
    all_models = (*ARCHIVE_MODELS, *MODELS)
    for support in ("all", "lincs_observed", "lincs_unobserved"):
        current = [(f, d if support == "all" else d.loc[d.lincs_observed.eq(support == "lincs_observed")])
                   for f, d in panels]
        pooled = pd.concat([d for _, d in current], ignore_index=True)
        common = {"cohort": "CrossScreen", "support": support}
        for axis, column in (("global_lineage_991", "lineage_group"), ("strengthened_family_980", "family")):
            relabelled = [(f, d.assign(lineage_group=d.cell_id.map(roster[column]))) for f, d in current]
            blocks = measure(relabelled, groups, all_models, components=COMPONENTS)
            models = {a: {"model": a} for a in all_models}
            if column == "lineage_group":
                p, _ = summarize(blocks, common, models, [])
                for row in p:
                    if row["metric"] == "unique_top5_sets":
                        continue
                    if row["screen"] == "macro":
                        row.update(rows=len(pooled), parents=pooled[KEY].nunique(), cells=pooled.cell_id.nunique(),
                                   lineages=pooled.lineage_group.nunique())
                    points.append(row)
            for item in per_screen_intervals(blocks, common | {"lineage_scheme": axis},
                                             CHEM_PAIRS + SENSITIVITY_PAIRS):
                part = pooled
                if item["screen"] != "macro":
                    part = pooled.loc[pooled.source_id.eq(item["screen"])]
                item.update(rows=len(part), parents=part[KEY].nunique(), cells=part.cell_id.nunique(),
                            lineage_clusters=part.cell_id.map(roster[column]).nunique())
                intervals.append(item)
    p, d = pd.DataFrame(points), pd.DataFrame(intervals)
    keys = CHEM, CHEM_POOL
    chem = d.model.isin(keys)
    files = {}
    for name, frame in (
        ("CROSSSCREEN_CCHEM_INT_METRICS.tsv", p.loc[p.model.isin((*keys, *ARCHIVE_MODELS))]),
        ("CROSSSCREEN_CCHEM_INT_PAIRED_95CI.tsv", d.loc[chem]),
        ("CROSSSCREEN_V1BASE_NESTED_METRICS.tsv", p),
        ("CROSSSCREEN_V1BASE_VS_V2BASE_PAIRED_95CI.tsv", d.loc[~chem]),
    ):
        files[name] = table(EXP03 / name, frame)
    receipt(EXP03 / "exp03_score_receipt.json", {"status": "PASS", "output_sha256": files,
        "input_sha256": INPUTS, "seed": 495123, "draws": 2000, "outer_query_outcomes_loaded_after_seal": True})


if __name__ == "__main__":
    main()
