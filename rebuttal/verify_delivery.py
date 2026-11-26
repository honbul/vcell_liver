"""Independently check experiment coverage, immutable seals and the two G1 delivery copies."""
from collections import Counter
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from shared import BASE, ROOT, EXP01, EXP02, EXP03, EXP04, sha256
from h3_closing_inputs import read

DELIVERY = ROOT / "delivery"
PAPER = BASE / "paper_b_h2_posthoc/tables_rebuttal_v6"
MASTER = "rebuttal_experiments_receipt.json"
REQUIRED = {
    "EXP01_E3_HIER_MTK_TABLE4_PATCH.tsv", "EXP02_HELD68_NATIVE_TABLE_S8.tsv",
    "EXP03_CROSSSCREEN_TABLE2_AND_V1BASE_PATCH.tsv", "EXP04_H3V2_PARTS_FIX_TABLE_S4_PATCH.tsv",
    "REBUTTAL_EXPERIMENTS_SUMMARY.md", "SLURM_REBUTTAL_JOBS.tsv", MASTER,
}


def tsv(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def verify_e3():
    evidence = read(EXP01 / "e3_hier_mtk_selection_receipt.json")
    assert evidence["outer_query_outcomes_loaded"] == evidence["external_cohort_access"] == 0
    assert (evidence["draws"], evidence["seed"], len(evidence["choices"])) == (2000, 495123, 3)
    assert len(evidence["gate_results"]) == 4 and set(evidence["forecasts"]) == {"0", "1", "2"}
    for outcome in evidence["forecasts"].values():
        assert set(outcome["C1_fallback_vs_archived_max_abs_diff"].values()) == {0.}
        assert set(outcome["role"]["overlap"].values()) == {0}
        assert outcome["role"]["overlap_used_excluded_references"] == 0
        assert all(x["relative_residual"] <= 5e-5 for result in outcome["fits"].values() for x in result.values())
    data = tsv(EXP01 / "E3_HIER_MTK_METRICS.tsv")
    macro = data.loc[data.screen.eq("macro") & data.cohort.eq("DRP")]
    observed = macro.loc[macro.support.eq("common_REF-EXCLUDED_LINCS")]
    assert set(observed.rows) == {139353} and set(observed.parents) == {699}
    assert set(observed.lineages) == {980} and set(observed.reference) == {"REF-EXCLUDED", "REF-INCLUDED"}
    assert set(observed.metric) == {"spearman", "interaction_spearman", "ndcg_at_5", "precision_at_5"}
    assert observed.eligible_screen_folds.eq(9).all()


def verify_held():
    evidence = read(EXP02 / "exp02_receipt.json")
    assert evidence["models_retrained"] == evidence["core68_max_abs_diff"] == 0
    assert (evidence["rows"], evidence["parents"], evidence["family_crossing_rows_excluded"]) == (45428, 36, 668)
    assert (evidence["draws"], evidence["seed"], evidence["interaction_null_clamp"]) == (2000, 318743, 1e-9)
    frame = tsv(EXP02 / "HELD68_NATIVE_METRICS.tsv")
    assert set(frame.model) == {"Champion", "attention", "film", "gbdt", "gnn", "hybrid", "H2 held", "C1", "drug_mean"}
    assert set(frame.screen) == {"macro", "CTRPv2", "GDSC2", "PRISM20Q2"}
    assert set(frame.seed) == {"mean", "11711", "11729", "11743", "fixed"}
    assert set(tsv(EXP02 / "HELD68_NATIVE_PAIRED_95CI.tsv").cluster_axis) == {
        "transitive_scaffold", "global_lineage_991", "strengthened_family_980"}


def verify_cross():
    evidence = read(EXP03 / "exp03_selection_receipt.json")
    assert evidence["kernel_base_allowlist"] == ["v1_base"]
    assert evidence["external_cohort_access"] == evidence["outer_query_outcomes_loaded"] == 0
    assert set(evidence["folds"]) == {"0", "1", "2"}
    for fold in evidence["folds"].values():
        assert set(fold["chemistry"]) == {"Sel-LOSO", "Sel-Pooled"}
        assert fold["C1_forward_max_abs_diff"] == 0. and fold["C1_max_abs_diff"] < 1e-6
        assert not set(fold["fit_screens"]) & set(fold["query_screens"])
        assert all(x["base"] == "v1_base" for x in fold["policies"].values())
        assert all(x["relative_residual"] <= 5e-5 for x in fold["diagnostics"].values())
    for filename in ("CROSSSCREEN_CCHEM_INT_PAIRED_95CI.tsv", "CROSSSCREEN_V1BASE_VS_V2BASE_PAIRED_95CI.tsv"):
        frame = tsv(EXP03 / filename)
        assert frame.draws.eq(2000).all()
        assert set(frame.support) == {"all", "lincs_observed", "lincs_unobserved"}
        assert set(frame.lineage_scheme) == {"global_lineage_991", "strengthened_family_980"}
        assert np.isfinite(frame[["delta", "lo95", "hi95"]]).all().all()


def verify_h3():
    unit = read(EXP04 / "PARTS_FIX_UNIT_TEST_RECEIPT.json")
    assert len(unit["training_masks"]) == 8 and len(unit["architectures"]) == 4
    assert all(c["nonparts_initial_state_output_loss_gradient_bit_equal"] for c in unit["architectures"].values())
    assert max(x["repaired_max_abs_reconstruction_error"] for x in unit["training_masks"].values()) < 1e-6
    trial = tsv(EXP04 / "PARTS_FIX_INNER_SUBFOLDS.tsv")
    assert trial.tier.value_counts().to_dict() == {1: 132, 2: 81}
    assert len(tsv(EXP04 / "PARTS_FIX_INNER_LEDGER.tsv")) == 71
    picks = tsv(EXP04 / "PARTS_FIX_SELECTION_DIFF.tsv")
    assert len(picks) == 75 and picks.tier.value_counts().to_dict() == {0: 44, 2: 27, 1: 4}
    locked = read(EXP04 / "parts_fix_selection_receipt.json")
    # Verify every scheduled seed at its canonical address and expose the actual device.
    actual = set()
    for source in (EXP04 / "final_repaired").glob("*/*/*/receipt.json"):
        entry = read(source)
        assert entry["device"] == "NVIDIA A40"
        assert entry["outer_query_outcomes_loaded"] == entry["external_cohort_access"] == 0
        triple = entry["split"], entry["family"], entry["seed"]
        assert triple not in actual
        actual.add(triple)
        assert sha256(source.with_name("forecast.parquet")) == entry["forecast_sha256"]
    expected = {(r["split"], r["family"], r["seed"]) for r in locked["final_tasks"]}
    assert actual == expected and all(n == 3 for n in Counter((s, f) for s, f, _ in expected).values())
    assert len(actual) == 12 + 3 * len(locked["tier2_winner_changes"])
    for key in ("CORE68", "NATIVE"):
        data = tsv(EXP04 / f"HELD68_REPAIRED_{key}_PAIRED_95CI.tsv")
        assert set(data.screen) == {"macro", "CTRPv2", "GDSC2", "PRISM20Q2"}
        assert set(data.fold) == {"all", "0", "1", "2"}
        assert set(data.model) == {f"{f} {a}" for f in ("film", "gnn", "Champion") for a in ("archived", "repaired")}
    return len(trial), len(actual)


def main():
    assert {p.name for p in DELIVERY.iterdir()} == {p.name for p in PAPER.iterdir()} == REQUIRED
    assert all(sha256(DELIVERY / n) == sha256(PAPER / n) for n in REQUIRED)
    manifest = read(DELIVERY / MASTER)
    assert manifest["status"] == "PASS" and set(manifest["machine_replay"].values()) == {0.}
    for relative, expected in manifest["complete_experiment_and_delivery_output_sha256"].items():
        assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
        assert sha256(ROOT / relative) == expected, relative
    for key in ("archives", "worktrees"):
        x = manifest["protected_archives"][key]
        assert x["exact_snapshot_match"]
        for suffix in ("before", "after"):
            assert sha256(ROOT / "integrity" / f"{key}.{suffix}.tsv") == x["sha256"]
    jobs = tsv(DELIVERY / "SLURM_REBUTTAL_JOBS.tsv")
    assert jobs.state.notna().all()
    assert len(jobs) == manifest["job_ledger_rows"]
    assert set(jobs.exp_id) == {"exp01", "exp02", "exp03", "exp04"}
    active = subprocess.check_output(["squeue", "-h", "-u", "gssong", "-o", "%j"], text=True)
    assert not any(line.startswith("pb6-") for line in active.splitlines())
    verify_e3()
    verify_held()
    verify_cross()
    inner, final = verify_h3()
    print(f"Verified {len(REQUIRED)} mirrored deliverables, {len(jobs)} ledger rows, {inner} H3 inner and {final} final fits.")
    print(sha256(DELIVERY / MASTER))


if __name__ == "__main__":
    main()
