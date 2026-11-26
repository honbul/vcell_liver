"""Verify and assemble the Paper B v6 rebuttal delivery after all experiments finish."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from shared import BASE, ROOT, EXP01, EXP02, EXP03, EXP04, MODEL_NAMES, sha256, table
from h3_closing_inputs import H3, INPUTS, pin, read, publish_json
from followup_h2.score import OBSERVED
from h3v2.selection import best

from exp01_fit import FIXED, KNOWN, NESTED, SHARED
from exp03_fit import CHEM, CHEM_POOL, HIER, MINIMAX, MINIMAX_POOL
from jobs import TERMINAL, build_rows

ARCHIVE = BASE / "paper_b_h2_posthoc"
PLAN = ARCHIVE / "PAPER_B_V5_ADDITIONAL_EXPERIMENTS_PLAN.md"
MIRROR = ARCHIVE / "tables_rebuttal_v6"
NOTE = "95% conditional fixed-panel CI"


def frame(folder, name):
    path = folder / name
    pin(path)
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def one(data, **subset):
    part = data
    for key, value in subset.items():
        part = part.loc[part[key].eq(value)]
    if len(part) != 1:
        raise ValueError(f"Expected one table row for {subset}, found {len(part)}")
    return part.iloc[0]


def ci(row, precision=4):
    return f"{row.delta:+.{precision}f} [{row.lo95:+.{precision}f}, {row.hi95:+.{precision}f}]"


def commit_inputs(exp, receipt_name, field):
    lock = read(exp / receipt_name)
    assert lock["status"] == "PASS"
    for name, digest in lock[field].items():
        pin(exp / name, digest)
    return lock


def e3_patch(path, d, p, decisions):
    chosen = []
    for (policy, model) in [(NESTED, SHARED), (NESTED, KNOWN), (FIXED, SHARED), (FIXED, KNOWN)]:
        chosen.append((policy, model, "H2-v3-Combined"))
        mode = "Shared" if model == SHARED else "Known"
        chosen.extend((policy, f"Hier-MTK-{control}-{mode}", control) for control in ("C2", "C3"))
    rows = []
    for policy, model, archive in chosen:
        common = p.loc[p.screen.eq("macro") & p.cohort.eq("DRP") & p.policy.eq(policy)
                       & p.model.eq(model) & p.reference.eq("REF-EXCLUDED")]
        note = "Matched LINCS negative control"
        if model in (KNOWN, SHARED):
            item = one(d, policy=policy, screen="macro", cohort="DRP", support=OBSERVED, metric="spearman",
                       reference="REF-EXCLUDED", model=model, baseline="C1", resampling_axis="scaffold_x_family980")
            gate = next(x for x in decisions if x["policy"] == policy and x["model"] == model)
            note = f"vs. ChemTarget {ci(item)}; +0.020 advancement threshold; {gate['decision']}"
        rows.append({"Cohort / Boundary": f"Double-Cold ({policy}, query excl.)", "Model": common.model_paper.iloc[0],
                     "Obs ρ": one(common, support=OBSERVED, metric="spearman").value,
                     "All ρ": one(common, support="all", metric="spearman").value,
                     "Obs Int. ρ": one(common, support=OBSERVED, metric="interaction_spearman").value,
                     "All NDCG@5": one(common, support="all", metric="ndcg_at_5").value,
                     "Key Paired Contrast [95% Cond. CI] or Note": note.replace("; ", ". "),
                     "Archived ID": archive, "New model ID": model, "Observed parents": 699, "Observed rows": 139353})
    return table(path, rows)


def cross_patch(path, p, d):
    sel = p.loc[p.screen.eq("macro")]
    preferred = d.loc[d.screen.eq("macro") & d.lineage_scheme.eq("global_lineage_991")]
    rows = []
    retained = ["DRP Obs ρ (724)", "DRP Obs Int. ρ", "DRP All NDCG", "GDSC1 Obs ρ", "GDSC1 Int. ρ",
                "GDSC1 All NDCG", "GDSC1 Obs(48)/ Unobs(18)"]
    for arm in (CHEM, CHEM_POOL, HIER, MINIMAX, MINIMAX_POOL):
        xs = sel.loc[sel.model.eq(arm)]
        carry = dict.fromkeys(retained)
        if arm == CHEM:
            # Four-decimal values carried over from the immutable manuscript Table 2.
            carry = dict(zip(retained, (.3109, .1732, .6014, .1761, .0909, .5564, "0.5999 / 0.5039")))
        vs = "H2-v3-Combined" if arm in (CHEM, HIER) else CHEM if arm == CHEM_POOL else "P1-Minimax"
        selected_pairs = preferred.loc[preferred.model.eq(arm) & preferred.baseline.eq(vs)]
        rows.append({"Model": xs.model_paper.iloc[0], "Setting (DRP/Ext)": "Pool / Sh." if arm == CHEM else None,
            **{k: carry[k] for k in retained[:3]},
            "Cross Obs ρ": one(xs, support="lincs_observed", metric="spearman").value,
            "Cross All NDCG": one(xs, support="all", metric="ndcg_at_5").value,
            **{k: carry[k] for k in retained[3:]}, "Archived ID": arm, "CrossScreen inference": "Shared",
            "Cross Obs Int. ρ": one(xs, support="lincs_observed", metric="interaction_spearman").value,
            "Paired reference ID": vs,
            "Cross Obs Δρ [95% CI]": ci(one(selected_pairs, support="lincs_observed", metric="spearman")),
            "Cross All ΔNDCG [95% CI]": ci(one(selected_pairs, support="all", metric="ndcg_at_5")),
            "Cross Obs ΔInt. ρ [95% CI]": ci(one(selected_pairs, support="lincs_observed", metric="interaction_spearman")),
            "Non-CrossScreen provenance": "Paper B v5 Table 2" if arm == CHEM else None})
    return table(path, rows)


def s4_patch(path, rank_ledger, selection, core, native):
    history = read(H3 / "locks/boundary-1-selection.json")["points"]
    grouped = defaultdict(list)
    for entry in selection.to_dict("records"):
        name = entry["split"]
        group = ("Held68 Tier 1" if entry["tier"] == 1 else "Remaining arms" if entry["tier"] == 0
                 else "Drug-Cold" if name.startswith("drug-") else "Cell-Cold" if name.startswith("cell-")
                 else "Other Held68")
        sweep = history[name][entry["model"]]
        entry["n_configs"] = len(sweep)
        entry["nonparts_best"] = best([r for r in sweep if not r["config"].get("parts", False)])["utility"]
        grouped[group].append(entry)
    result = []
    for name, entries in grouped.items():
        pair_set = {(e["split"], e["model"]) for e in entries}
        relevant = rank_ledger.loc[[k in pair_set for k in zip(rank_ledger.split, rank_ledger.model)]]
        totals = f"{len(relevant)} / {sum(e['n_configs'] for e in entries)}"
        flips = sum(e["winner_flipped"] for e in entries)
        for stage in ("archived", "repaired"):
            if relevant.empty:
                rank, effect = None, None
            else:
                ranks = relevant[f"{stage}_rank"]
                offsets = [p[f"{stage}_utility"].max() - e["nonparts_best"] for e in entries
                           if not (p := relevant.loc[relevant.split.eq(e["split"]) & relevant.model.eq(e["model"])]).empty]
                rank, effect = f"{ranks.min()}–{ranks.max()}", f"{min(offsets):+.6f} to {max(offsets):+.6f}"
            result.append({"Split / Family Group": name, "Affected Arms": len(entries) if len(relevant) else 0,
               "parts=True / Total": totals, "Selected w/ parts": f"{sum(e[f'{stage}_parts'] for e in entries)} / {len(entries)}",
               "Inner Rank Range": rank, "Best parts − Best Non-parts": effect, "Version": stage,
               "Arm winner changes": flips, "Record": "candidate_pool"})
    result.append({"Split / Family Group": "Total ledger (15 splits × 5 families)", "Affected Arms": "31 / 75",
                   "parts=True / Total": "71 / 1,357", "Selected w/ parts":
                    f"{int(selection.repaired_parts.sum())} / 75", "Version": "repaired",
                    "Arm winner changes": int(selection.winner_flipped.sum()), "Record": "candidate_pool"})
    for part in (core, native):
        subset = part.loc[part.screen.eq("macro") & part.fold.eq("all")
                          & part.metric.isin(("spearman", "interaction_spearman", "ndcg_at_5"))
                          & ~part.cluster_axis.eq("strengthened_family_980")]
        for x in subset.itertuples():
            model = x.model.split()[0]
            name = {"Champion": "Selected Nonlinear", "film": "FiLM", "gnn": "GNN"}[model]
            version = x.model.split()[-1] if x.baseline == "H2 held" else "repaired minus archived"
            result.append({"Split / Family Group": "Held/core68 macro", "Record": "held_effect", "Model": name,
                           "Archived ID": model, "Reference": x.baseline_paper, "Reference ID": x.baseline,
                           "Version": version, "Evaluator": x.evaluator, "Metric": x.metric,
                           "Δ [95% CI]": ci(x), "Seed SD": x.delta_seed_sd})
    return table(path, result)


def summary(path, data):
    d1, d2, d3, d4core, d4native, selection, proof, unit, groups, overlap, widths, nonheld = data
    main = d1.loc[d1.screen.eq("macro") & d1.cohort.eq("DRP") & d1.support.eq(OBSERVED)
                  & d1.metric.eq("spearman") & d1.resampling_axis.eq("scaffold_x_family980")]
    parts = [
        "# Paper B v6 additional experiments",
        "",
        "Both archived replay gates passed at a maximum absolute error of **0.0**. All new policy selections "
        "and forecast fits were completed before their outer outcomes were opened. All reported intervals "
        "use 2,000 paired draws conditional on the fixed evaluation panels. H3-v2 intervals also condition "
        "on the three fitted seeds.",
        "",
        "## EXP-01 · Double-cold Hier-MTK",
        "",
        "The REF-EXCLUDED reference support contains 139,353 rows and 699 LINCS-observed drugs. "
        "The three outer folds jointly cover 980 Cellosaurus families with zero fitting–query overlap "
        "on families, scaffold blocks, parent drugs and exact cell IDs.",
        "",
        "| Policy | Inference | Δρ vs ChemTarget [95% CI] | Δρ vs Pooled-Tuned [95% CI] | E3 gate |",
        "|---|---|---:|---:|---|",
    ]
    for item in proof["gate_results"]:
        policy, a = item["policy"], item["model"]
        effects = [one(main, policy=policy, model=a, baseline=b, reference="REF-EXCLUDED") for b in ("C1", "H2-v2")]
        parts.append(f"| {policy} | {MODEL_NAMES[a]} | {ci(effects[0])} | {ci(effects[1])} | {item['decision']} |")
    row = one(main, policy=NESTED, model=KNOWN, baseline=SHARED, reference="REF-EXCLUDED")
    ref = one(main, policy=NESTED, model=KNOWN, baseline=KNOWN, comparison="reference_sensitivity")
    parts += ["", f"Nested Known minus Shared was {ci(row)}. Nested Known REF-EXCLUDED minus REF-INCLUDED "
               f"was {ci(ref)} on the same observed support. The fixed policy used the sealed full-source E5 "
               "geometry and intercept. Nested policies compared the archived v1 and v2 chemical bases on E3 "
               "inner splits. Mask and permutation controls shared each policy's locked operating point and "
               "anchor rule. Unobserved rows reuse the verified frozen ChemTarget forecasts exactly.", "", "## EXP-02 · Held/core68 evaluator sensitivity", "",
               "The comparison used all nine frozen splits, 45,428 rows and 36 observed parents. Native metrics "
               "used min–max NDCG@5 and within-drug interaction ranks. Core68 used rank-gain NDCG@5 and pooled "
               "orthogonal-residual ranks.", "",
               "| Selected Nonlinear − Split Kernel | Core68 [95% CI] | Native [95% CI] | Native excluding crossing rows [95% CI] |",
               "|---|---:|---:|---:|"]
    for metric in ("spearman", "interaction_spearman", "ndcg_at_5"):
        x = one(d2, screen="macro", metric=metric, model="Champion", baseline="H2 held")
        y = groups.loc[groups.analysis.eq("exclude_668_training_family_crossing_rows") & groups.screen.eq("macro")
                       & groups.model.eq("Champion") & groups.baseline.eq("H2 held") & groups.metric.eq(metric)
                       & ~groups.cluster_axis.eq("strengthened_family_980")].iloc[0]
        parts.append(f"| {metric} | {x.delta_core68:+.4f} [{x.lo95_core68:+.4f}, {x.hi95_core68:+.4f}] | "
                     f"{x.delta_native:+.4f} [{x.lo95_native:+.4f}, {x.hi95_native:+.4f}] | "
                     f"{y.delta_excluded:+.4f} [{y.lo95_excluded:+.4f}, {y.hi95_excluded:+.4f}] |")
    retained = 45428 - int(overlap.query_rows_crossing.sum())
    ratio = one(d2, screen="macro", metric="ndcg_at_5", model="Champion",
                baseline="H2 held").native_980_over_991_ci_width
    parts += ["", f"The 980-family exclusion retained {retained:,} rows after removing 668 (1.47%). "
              f"The 980-family/991-lineage Native macro NDCG@5 CI width ratio was {ratio:.3f}. "
              f"Across {len(widths)} paired retrieval comparisons, {int(widths.interval_sign_preserved.sum())} retained "
              "their interval sign category. The corresponding clamp results use a 1e-9 residual threshold.", "",
              "## EXP-03 · CrossScreen symmetry and unexposed base", "",
              "| Matched held-out macro contrast | Observed Δρ [95% CI] | Observed Δinteraction ρ [95% CI] | All ΔNDCG@5 [95% CI] |",
              "|---|---:|---:|---:|"]
    macro = d3.loc[d3.screen.eq("macro") & d3.lineage_scheme.eq("global_lineage_991")]
    for a, b in ((CHEM, "C1"), (CHEM, "H2-v3-Combined"), (HIER, "H2-v3-Combined"),
                 (HIER, CHEM), (HIER, "H2-LOSO-Full"), (MINIMAX_POOL, "P1-Minimax"), (MINIMAX, "P1-Minimax")):
        q = macro.loc[macro.model.eq(a) & macro.baseline.eq(b)]
        cells = [ci(one(q, support=s, metric=m)) for s, m in
                 (("lincs_observed", "spearman"), ("lincs_observed", "interaction_spearman"), ("all", "ndcg_at_5"))]
        parts.append(f"| {MODEL_NAMES.get(a, a)} − {MODEL_NAMES.get(b, b)} | " + " | ".join(cells) + " |")
    parts += ["", "The two training screens alone supplied the chemistry and unexposed-kernel inner selections. "
              "The pooled-anchor Minimax sensitivity preserves the original 16-candidate anchor contract. "
              "The LOSO Minimax sensitivity uses the requested 18-candidate grid. Held-screen results stratify "
              "LINCS support. The original numeric dependencies reproduced all three C1 forwards exactly under "
              "the commissioned interpreter. The archived E5 discovery and GO decision remain recorded under their original contract.",
              "", "## EXP-04 · H3-v2 drug component repair", ""]
    toy = unit["synthetic"]
    maximum = max(v["repaired_max_abs_reconstruction_error"] for v in unit["training_masks"].values())
    tier1 = selection.loc[selection.tier.eq(1)]
    tier2 = selection.loc[selection.tier.eq(2)]
    changed = selection.loc[selection.champion_flipped, ["split", "archived_champion", "repaired_champion"]].drop_duplicates()
    parts += [f"The repair reduced the synthetic reconstruction error from {toy['archived_max_abs_reconstruction_error']:.6f} "
              f"to {toy['repaired_max_abs_reconstruction_error']:.3g}. The worst error on eight real training masks was "
              f"{maximum:.3g}. Non-parts model initialization, predictions, objective and gradients matched bit for bit.",
              f"All 132 Tier 1 and 81 Tier 2 trials were rerun. Winners changed in {int(tier1.winner_flipped.sum())}/4 Tier 1 arms "
              f"and {int(tier2.winner_flipped.sum())}/27 Tier 2 arms. Split champion changes were {len(changed)}/15.",
              "", "| Held/core68 Selected Nonlinear − Split Kernel | Archived [95% CI] | Repaired [95% CI] "
              "| Paired Repaired − Archived [95% CI] |", "|---|---:|---:|---:|"]
    repaired = []
    for name, k in (("Core68", d4core), ("Native", d4native)):
        view = k.loc[k.screen.eq("macro") & k.fold.eq("all") & ~k.cluster_axis.eq("strengthened_family_980")]
        for metric in ("spearman", "interaction_spearman", "ndcg_at_5"):
            a = one(view, model="Champion archived", baseline="H2 held", metric=metric)
            b = one(view, model="Champion repaired", baseline="H2 held", metric=metric)
            c = one(view, model="Champion repaired", baseline="Champion archived", metric=metric)
            parts.append(f"| {name} {metric} | {ci(a)} | {ci(b)} | {ci(c)} |")
            repaired.append(b)
    parts += ["", "| Held/core68 macro | Core68 repaired − archived Δρ [95% CI] | Native repaired − archived Δρ [95% CI] | "
              "Core68 repaired − archived ΔNDCG [95% CI] | Native repaired − archived ΔNDCG [95% CI] |",
              "|---|---:|---:|---:|---:|"]
    for family, model in (("film", "FiLM"), ("gnn", "GNN")):
        metrics = [ci(one(scores.loc[~scores.cluster_axis.eq("strengthened_family_980")],
                          screen="macro", fold="all", model=f"{family} repaired", baseline=f"{family} archived", metric=metric))
                   for metric in ("spearman", "ndcg_at_5") for scores in (d4core, d4native)]
        parts.append(f"| {model} | " + " | ".join(metrics) + " |")
    parts.append("")
    if nonheld:
        for split, effects in nonheld.items():
            sub = effects.loc[effects.screen.eq("macro") & effects.fold.eq("all") & effects.support.eq("all")
                              & effects.model.eq("Champion repaired") & effects.baseline.eq("Champion archived")
                              & ~effects.cluster_axis.eq("strengthened_family_980")]
            r = ci(one(sub, metric="spearman"))
            n = ci(one(sub, metric="ndcg_at_5"))
            parts.append(f"- {split} was rescored after an arm switched winners. Repaired minus archived "
                         f"Champion Δρ was {r} and ΔNDCG@5 was {n}.")
    else:
        parts.append("Tier 2 preserved every Drug-Cold and Cell-Cold operating point.")
    parts += ["", "## Paper B v5 claim updates", ""]
    e3_go = [x for x in proof["gate_results"] if x["decision"] == "GO-DOUBLE-COLD"]
    if e3_go:
        names = ", ".join(f"{x['policy']} {x['model_paper']}" for x in e3_go)
        parts.append(f"- Replace the Hier-MTK untested statement with the E3 finding. {names} met all E3 advancement criteria.")
    else:
        parts.append("- Replace the Hier-MTK untested statement with measured E3 results. All four policy–inference "
                     "combinations fell short of the full E3 advancement rule.")
    r = one(macro, model=HIER, baseline="H2-LOSO-Full", support="lincs_observed", metric="spearman")
    n = one(macro, model=HIER, baseline="H2-LOSO-Full", support="all", metric="ndcg_at_5")
    direction = "supported" if r.lo95 > 0 and n.hi95 < 0 else "qualified by the paired intervals"
    parts.append(f"- Fill the two CrossScreen ChemTarget+Int cells. The CrossScreen personalization–retrieval trade-off "
                 f"against LOSO-Pooled is {direction} under the screen-unexposed base.")
    if all(b.hi95 < 0 for b in repaired):
        parts.append("- Keep the Held/core68 macro conclusion. Selected Nonlinear remained below Split Kernel on all "
                     "three metrics under both evaluators after repair. Update the methods and search-budget language "
                     "to reflect the completed counterfactual retraining.")
    else:
        parts.append("- Update the Held/core68 conclusion to the endpoint-specific archived and repaired estimates above. "
                     "At least one repaired interval reaches or exceeds zero.")
    parts += ["- Retain the factorial E1 potency attribution and the retrospective external transfer findings. "
              "These experiments address the double-cold, CrossScreen and Held/core68 boundaries.",
              "", "The original archives and registered decisions were preserved. The TSVs contain per-screen and "
              "per-fold outcomes, both Native clustering schemes, model seed dispersion, and the full before–after selection ledger.", ""]
    path.write_text("\n".join(parts))


def source_digests():
    archive_inputs = {str(PLAN): pin(PLAN, "dd40518788f52d000c38adc9328b9ed14d758ef48802a3ae4588bee0eff2df74")}
    for name in ("PaperB_NatureComms.tex", "PaperB_Supplementary_Information.tex"):
        p = ARCHIVE / "exports" / name
        archive_inputs[str(p)] = pin(p)
    for folder in (EXP01, EXP02, EXP03, EXP04):
        for file in folder.rglob("*.json"):
            evidence = json.loads(file.read_text())
            for filepath, digest in evidence.get("input_sha256", {}).items():
                p = Path(filepath)
                if p.is_absolute() and not p.is_relative_to(ROOT):
                    if filepath in archive_inputs:
                        assert archive_inputs[filepath] == digest, filepath
                    archive_inputs[filepath] = digest
    for path, digest in INPUTS.items():
        if not Path(path).is_relative_to(ROOT):
            assert archive_inputs.get(path, digest) == digest
            archive_inputs[path] = digest
    return archive_inputs


def make(delivery):
    p1 = commit_inputs(EXP01, "e3_hier_mtk_selection_receipt.json", "output_sha256")
    p2 = commit_inputs(EXP02, "exp02_receipt.json", "output_sha256")
    p3 = commit_inputs(EXP03, "exp03_score_receipt.json", "output_sha256")
    inner = read(EXP03 / "exp03_archive_p3best_objectives_receipt.json")
    assert inner["status"] == "PASS" and inner["kernel_base_allowlist"] == ["v1_base"]
    assert sum(r["candidate_rows"] for r in inner["folds"].values()) == 2160
    p4 = commit_inputs(EXP04, "parts_fix_selection_receipt.json", "output_sha256")
    stages = {t: commit_inputs(EXP04, f"parts_fix_{t}_score_receipt.json", "outputs_sha256")
              for t in ("native", "core", "nonheld")}
    assert p2["core68_max_abs_diff"] == p2["models_retrained"] == 0
    assert p4["tier1_inner_trials"] == 132 and p4["tier2_inner_trials"] == 81
    assert all(x["final_forecasts_verified"] == p4["total_final_fits"] for x in stages.values())
    assert p3["outer_query_outcomes_loaded_after_seal"]
    assert p1["outer_query_outcomes_loaded"] == p4["outer_query_outcomes_loaded"] == 0
    unit = read(EXP04 / "PARTS_FIX_UNIT_TEST_RECEIPT.json", p4["unit_test_sha256"])
    plan = read(EXP04 / "parts_fix_trial_plan.json", p4["trial_plan_sha256"])
    assert unit["status"] == plan["status"] == "PASS" and plan["trials"] == 213
    for group in (unit["synthetic"], *unit["training_masks"].values()):
        assert group["repaired_max_abs_reconstruction_error"] < 1e-6
    replay_e3 = read(EXP01 / "e3_baseline_replay_receipt.json")
    replay_core = read(EXP02 / "core68_machine_replay_receipt.json")
    assert replay_e3["max_abs_diff"] == replay_core["comparison"]["max_abs_diff"] == 0.
    d1 = frame(EXP01, "E3_HIER_MTK_PAIRED_95CI.tsv")
    p = frame(EXP01, "E3_HIER_MTK_METRICS.tsv")
    e3_patch(delivery / "EXP01_E3_HIER_MTK_TABLE4_PATCH.tsv", d1, p, p1["gate_results"])
    d2 = frame(EXP02, "HELD68_NATIVE_VS_CORE68_COMPARISON.tsv")
    table(delivery / "EXP02_HELD68_NATIVE_TABLE_S8.tsv", d2)
    groups = frame(EXP02, "HELD68_NATIVE_EXCLUSION_SENSITIVITY.tsv")
    overlap = frame(EXP02, "HELD68_NATIVE_EXCLUSION_ROSTER.tsv")
    widths = frame(EXP02, "HELD68_NATIVE_CLUSTER_WIDTH_SENSITIVITY.tsv")
    d3 = pd.concat([frame(EXP03, n) for n in ("CROSSSCREEN_CCHEM_INT_PAIRED_95CI.tsv", "CROSSSCREEN_V1BASE_VS_V2BASE_PAIRED_95CI.tsv")],
                   ignore_index=True)
    cross_patch(delivery / "EXP03_CROSSSCREEN_TABLE2_AND_V1BASE_PATCH.tsv",
                frame(EXP03, "CROSSSCREEN_V1BASE_NESTED_METRICS.tsv"), d3)
    core = frame(EXP04, "HELD68_REPAIRED_CORE68_PAIRED_95CI.tsv")
    native = frame(EXP04, "HELD68_REPAIRED_NATIVE_PAIRED_95CI.tsv")
    adjusted = frame(EXP04, "PARTS_FIX_SELECTION_DIFF.tsv")
    s4_patch(delivery / "EXP04_H3V2_PARTS_FIX_TABLE_S4_PATCH.tsv", frame(EXP04, "PARTS_FIX_INNER_LEDGER.tsv"),
             adjusted, core, native)
    nonheld = {k: frame(EXP04, f"{k}_REPAIRED_NATIVE_PAIRED_95CI.tsv")
               for k in stages["nonheld"]["affected_nonheld_split_rows"]}
    summary(delivery / "REBUTTAL_EXPERIMENTS_SUMMARY.md",
            (d1, d2, d3, core, native, adjusted, p1, unit, groups, overlap, widths, nonheld))
    jobs = build_rows()
    assert all(x["state"] and x["state"].split()[0] in TERMINAL for x in jobs)
    table(delivery / "SLURM_REBUTTAL_JOBS.tsv", jobs)
    return replay_e3, replay_core, p4, len(jobs)


def main(code_commit):
    assert len(code_commit) == 40 and all(c in "0123456789abcdef" for c in code_commit)
    integrity = ROOT / "integrity"
    preserved = {}
    for name in ("archives", "worktrees"):
        start, end = (integrity / f"{name}.{side}.tsv" for side in ("before", "after"))
        assert sha256(start) == sha256(end), f"{name} changed"
        preserved[name] = {"exact_snapshot_match": True, "sha256": pin(start)}
    stage = ROOT / "delivery_staging"
    stage.mkdir(exist_ok=True)
    a, b, p4, njobs = make(stage)
    inputs = source_digests()
    outputs = {}
    for folder in (EXP01, EXP02, EXP03, EXP04, stage):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                relative = str(path.relative_to(ROOT)).replace("delivery_staging/", "delivery/", 1)
                if not relative.endswith("rebuttal_experiments_receipt.json"):
                    outputs[relative] = sha256(path)
    code = {str(p.relative_to(ROOT / "code")): sha256(p)
            for p in sorted((ROOT / "code").rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    report = "rebuttal_experiments_receipt.json"
    publish_json(stage / report, {"status": "PASS", "rebuttal_code_git_commit": code_commit,
        "generated_utc": datetime.now(timezone.utc).isoformat(), "timezone": "Asia/Seoul",
        "machine_replay": {"EXP01_max_abs_diff": a["max_abs_diff"], "EXP02_max_abs_diff": b["comparison"]["max_abs_diff"]},
        "unit_test_receipt_sha256": p4["unit_test_sha256"], "tier1_inner_trials": 132, "tier2_inner_trials": 81,
        "final_model_fits": p4["total_final_fits"], "job_ledger_rows": njobs, "protected_archives": preserved,
        "integrity_evidence_sha256": {p.name: sha256(p) for p in sorted(integrity.glob("*.tsv"))},
        "archived_input_sha256": inputs, "complete_experiment_and_delivery_output_sha256": outputs, "source_sha256": code})
    destination = ROOT / "delivery"
    assert not destination.exists()
    assert not MIRROR.exists()
    stage.rename(destination)
    mirror_staging = ROOT / "mirror_staging"
    shutil.copytree(destination, mirror_staging)
    MIRROR.mkdir()
    for path in sorted(mirror_staging.iterdir()):
        shutil.copy2(path, MIRROR / path.name)
    for path in destination.iterdir():
        assert sha256(path) == sha256(MIRROR / path.name)
    print("Published receipt", sha256(destination / report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code_commit")
    args = parser.parse_args()
    main(args.code_commit)
