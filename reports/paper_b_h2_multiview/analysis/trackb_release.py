"""Validate and hash the read-only Paper B post-hoc deliverables locally."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
REPORT = "PAPER_B_POSTHOC_AUDIT_AND_CLAIM_LEDGER.md"
RECEIPT = "e5_trackb_posthoc_audit_receipt.json"
SOURCES = ("e5_trackb_machine_replay_receipt.json", "e5_provenance_receipt.json",
           "e5_trackb_screen_fold_receipt.json", "e5_trackb_family_receipt.json",
           "e1_e4_e5_paired_audit_receipt.json", "trackb_project_status_snapshot.json",
           "e5_trackb_cross_family_receipt.json")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(name):
    with (TABLES / name).open() as f:
        out = list(csv.DictReader(f, delimiter="\t"))
    assert out and all(None not in r and None not in r.values() for r in out), name
    return out


def numeric(row, *fields):
    assert all(math.isfinite(float(row[k])) for k in fields), (fields, row)


def validate():
    gate, w1, w2, w3, prior, snapshot, supplement = (json.loads((TABLES / n).read_text()) for n in SOURCES)
    assert gate["status"] == "PASS" and gate["max_abs_diff"] <= 1e-9 and gate["lineage_groups"] == 991
    assert [x["rows"] for x in gate["comparison"].values()] == [4200, 12420]
    expected_lock = gate["passed_at_utc"]
    for r in (w1, w2, w3, supplement):
        assert r["retrained_models"] == r["refits"] == r["reselected_policies"] == 0
        assert r["machine_replay_passed_at_utc"] == expected_lock < r["started_at_utc"] < r["finished_at_utc"]
    for note in (w1, w2, w3, supplement, prior):
        assert all(sha(TABLES / name) == h for name, h in note["output_sha256"].items())
    assert w2["old_e1_audit_recomputed"] is False and w3["draws"] == 2000 and w3["seed"] == 495123
    assert w3["net_lineage_reduction"] == 11
    assert snapshot["h3_score_passes"] == 1 and len(snapshot["licob_molecular"]["frozen_seals"]) == 5
    assert not any(snapshot["licob_molecular"]["registered_score_outputs_present"].values())

    sens = table("E5_UPSTREAM_PROVENANCE_AND_V1_V2_SENSITIVITY.tsv")
    coef = table("E5_RESOLVED_KERNEL_COEFFICIENTS.tsv")
    roles = {f"T{t}/{f}" for t in (1, 2) for f in range(3)} | {"T3/0"}
    assert {r["role"] for r in sens} == {r["role"] for r in coef} == roles
    assert len(sens) == w1["comparison_rows"] == 42 and len(coef) == w1["resolved_rows"] == 55
    for r in sens:
        numeric(r, "v2_base_pooled", "v1_base_pooled", "v2_base_loso", "v1_base_loso",
                "v2_minus_v1_pooled", "v2_minus_v1_loso", "v2_minus_v1_absolute_regret")
    for r in coef:
        numeric(r, "tanimoto", "target", "properties", "identity", "lincs_weight", "penalty", "tau")

    diag = table("E5_SCREEN_FOLD_NDCG_DIAGNOSTIC.tsv")
    shifts = table("E5_SCREEN_FOLD_TOP5_DRUG_SHIFTS.tsv")
    assert len(diag) == w2["diagnostic_rows"] and len(shifts) == w2["turnover_rows"]
    paired = [r for r in diag if r["record_type"] == "paired_performance"]
    seen = Counter((r["cohort"], r["screen"], r["fold"]) for r in paired)
    assert len(seen) == w2["blocks"] == 16 and len(paired) == 69
    assert Counter(k[0] for k in seen) == {"DRP": 9, "CrossScreen": 3, "GDSC1": 1, "LIMORE": 1, "LICOB": 1, "LICOB18": 1}
    for r in paired:
        numeric(r, *[f"{metric}_{x}" for metric in ("ndcg5", "precision5", "obs_rho", "all_rho")
                     for x in ("delta", "lo95", "hi95")])
    for r in diag:
        if r["record_type"] == "ndcg_frozen_swap":
            numeric(r, "value", "lo95", "hi95")
        elif r["record_type"] == "drug_mean_alignment":
            numeric(r, "drug_mean_mae")
            if r["drug_mean_rho"] == "NA":
                assert r["undefined_reason"] == "fewer_than_two_or_constant_drug_means"
            else:
                numeric(r, "drug_mean_rho")
    for r in shifts:
        numeric(r, "truth_potency_rank", "drug_mean_shift", "top5_count_delta")

    families = table("E5_FAMILY980_MERGED_CLUSTERS.tsv")
    assert len(families) == w3["merged_families"] and sum(int(r["net_merge"]) for r in families) == 11
    points = table("E5_FAMILY980_METRICS.tsv")
    for r in points:
        numeric(r, "value_991", "value_980")
    ci = table("E5_FAMILY980_PAIRED_95CI.tsv")
    assert len(ci) == w3["ci_signs"]["all"]["rows"]
    keys = ("track", "cohort", "support", "screen", "fold", "contrast", "metric", "resampling")
    assert len({tuple(r[k] for k in keys) for r in ci}) == len(ci)
    extra = table("E5_FAMILY980_CROSSSCREEN_ADDITIONAL_CI.tsv")
    assert len(extra) == supplement["rows"] == 96
    assert len({tuple(r[k] for k in keys) for r in (*ci, *extra)}) == len(ci) + len(extra)
    assert {r["ci_sign_change"] for r in extra} == {"same"}
    assert {r["point_sign_preserved"] for r in extra} == {"True"}
    assert {r["primary"] for r in extra} == {"True"}
    for r in (*ci, *extra):
        numeric(r, "delta_991", "lo95_991", "hi95_991", "delta_980", "lo95_980", "hi95_980")
        assert r["draws"] == "2000"
        if r["width_980_over_991"] == "NA":
            assert r["width_ratio_na_reason"] == "zero_width_991"
        else:
            numeric(r, "width_980_over_991")
    for kind, rows in (("all", ci), ("primary", [r for r in ci if r["primary"] == "True"]),
                       ("registered_go", [r for r in ci if r["registered_go_contrast"] == "True"])):
        assert len(rows) == w3["ci_signs"][kind]["rows"]
        assert len([r for r in rows if r["ci_sign_change"] == "opposite_signed"]) == w3["ci_signs"][kind]["opposite_signed"]
    diversity = table("E5_TOP5_DIVERSITY_JACCARD.tsv")
    for r in diversity:
        numeric(r, "value")
        if r["metric"] == "observed_unique_top5_sets":
            assert r["lo95"] == r["hi95"] == "NA" and r["ci_status"] == "descriptive_no_ci"
            numeric(r, "observed_drug_coverage")
        else:
            numeric(r, "lo95", "hi95")
            assert float(r["draws"]) == 2000

    report = (ROOT / REPORT).read_text()
    labels = ("질문", "실제 바뀐 것", "주 비교 결과·구간", "판정", "다음 결정")
    assert all(l.startswith(k) for l, k in zip(report.splitlines()[:5], labels))
    assert all(x not in report for x in ("<!-- FAMILY_RESULTS -->", "<!-- SNAPSHOT_RESULTS -->", "<!-- CROSS_FAMILY_RESULTS -->"))
    for name in ("GO-V3-PARETO-UPGRADE", "NO-GO-NEW-CELL", "3 external datasets comprising 4 evaluation panels"):
        assert name in report
    jobs = table("TRACKB_SLURM_JOBS.tsv")
    assert {r["status"] for r in jobs} == {"COMPLETED", "FAILED_RECOVERED"}
    assert {r["job_id"] for r in jobs if r["status"] == "COMPLETED"} == {
        gate["slurm_job_id"], *(r["job_id"] for r in (w1, w2, w3, supplement))}
    return gate, w1, w2, w3, prior, snapshot, supplement


def main():
    gate, w1, w2, w3, prior, snap, supplement = validate()
    files = [file for folder in (ROOT / "analysis", TABLES, ROOT / "logs") for file in folder.rglob("*")
             if file.is_file() and file.name != RECEIPT and "__pycache__" not in file.parts]
    files.extend(ROOT / f for f in (REPORT, "E1_E4_E5_PAIRED_AUDIT.md"))
    assert all(f.is_file() for f in files)
    result = {
        "status": "PASS", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "retrained_models": 0, "refits": 0, "reselected_policies": 0, "old_e1_audit_recomputed": False,
        "machine_replay": gate,
        "recorded_decisions_preserved": {"E5": w3["registered_decision"], "E3": "NO-GO-NEW-CELL", "E4": "PARTIAL-DUAL-PROFILE"},
        "family_sensitivity": {k: w3[k] for k in ("merged_families", "net_lineage_reduction", "ci_signs", "family_sensitivity_decision")},
        "additional_primary_crossscreen_ci": {"rows": supplement["rows"], "sign_preserved": supplement["rows"]},
        "artifact_limitations": {
            "base_matched_inner_NDCG": "No matched snapshots in the frozen E5 anchor grid for both bases; NA is explicit.",
            "E1_in_CrossScreen": "No corresponding E1 frozen block forecast.",
            "CI": "Fixed-panel Bayesian cluster-weighted. Rank scaffold draws can differ because the original RNG generates lineage weights first."
        },
        "g1": "/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc",
        "local": str(ROOT), "slurm_jobs": {"replay": gate["slurm_job_id"], "W1": w1["job_id"],
                                           "W2": w2["job_id"], "W3": w3["job_id"],
                                           "W3_crossscreen_pairs": supplement["job_id"]},
        "project_snapshot_at": snap["g1_observed_at"],
        "artifact_sha256": {str(f.relative_to(ROOT)): sha(f) for f in sorted(files)},
    }
    p = TABLES / RECEIPT
    with p.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(p.name, sha(p), "hashed files", len(files))


if __name__ == "__main__":
    main()
