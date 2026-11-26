"""Replace each repaired inner trial in the frozen ledger and reapply H3-v2 selection."""
from collections import defaultdict
from statistics import mean, median

import numpy as np

from shared import EXP04, MODEL_NAMES, receipt, table
from h3_closing_inputs import H3, INPUTS, pin, read
from h3v2.grid import FAMILIES, SEEDS, identify
from h3v2.selection import best, branch_budgets

from exp04_plan import PLAN, TIER1, UNIT
from exp04_fit import SELECTION

MODEL_NAMES.update({"film": "FiLM", "gnn": "GNN", "attention": "Attention", "gbdt": "GBDT", "hybrid": "Hybrid"})


def ranks(rows):
    remaining = list(rows)
    ordered = {}
    while remaining:
        current = best(remaining)
        ordered[current["id"]] = len(ordered) + 1
        remaining.remove(current)
    return ordered


def read_repair(point, planned):
    folder = EXP04 / "inner_repaired" / point["stage"] / point["split"]
    fit = []
    for i in range(3):
        root = folder / f"inner-{i}" / point["family"] / point["id"]
        source = root / "receipt.json"
        data = read(source)
        assert (data["config_id"], identify(data["config"]), data["split"], data["family"], data["inner"],
                data["seed"], data["tier"]) == (point["id"], point["id"], point["split"], point["family"], i, SEEDS[0],
                                              point["tier"])
        assert data["outer_query_outcomes_loaded"] == data["external_cohort_access"] == 0
        assert data["trial_plan_sha256"] == pin(PLAN) and data["unit_sha256"] == planned["unit_sha256"]
        assert data["archived_receipt_sha256"] == point["receipt_sha256"][i]
        pin(root / "predictions.parquet", data["forecast_sha256"])
        pin(root / "curves.parquet", data["curve_sha256"])
        assert np.isfinite(list(data["score"].values())).all() and np.isfinite(data["utility"])
        fit.append(data | {"receipt_sha256": pin(source)})
    previous = point | {"folds": fit}
    trials = [h["training"]["best_iteration"] for h in fit]
    return {k: previous[k] for k in ("stage", "id", "config")} | {
        "point": {key: mean([f["score"][key] for f in fit]) for key in fit[0]["score"]},
        "utility": mean([f["utility"] for f in fit]),
        "selected_budget": int(median(trials)), "selected_branch_budgets": branch_budgets(point["config"], fit),
        "max_budget_pressure_iteration": max(trials), "receipt_sha256": [f["receipt_sha256"] for f in fit],
    }, fit


def main():
    plan = read(PLAN)
    assert plan["status"] == "PASS" and plan["trials"] == 213
    assert read(UNIT, plan["unit_sha256"])["status"] == "PASS"
    frozen = H3 / "locks/frozen.json"
    old = read(frozen, plan["input_sha256"][str(frozen)])
    original = read(H3 / "locks/boundary-1-selection.json", old["selection_ledger_sha256"])
    repaired, details = {}, {}
    for row in plan["parts"]:
        k = row["split"], row["family"], row["id"]
        assert k not in repaired
        repaired[k], details[k] = read_repair(row, plan)
    assert len(repaired) == 71
    config_rows, arm_rows, trial_rows, tasks, new_splits = [], [], [], [], {}
    for split, by_family in original["points"].items():
        new = {}
        arm_start = len(arm_rows)
        for family in FAMILIES:
            a = by_family[family]
            b = [repaired.get((split, family, entry["id"]), entry) for entry in a]
            old_best, new_best = best(a), best(b)
            assert old_best == old["splits"][split]["families"][family]
            new[family] = new_best
            before_rank, after_rank = ranks(a), ranks(b)
            switches = old_best["id"] != new_best["id"]
            parts_changed = old_best["config"].get("parts", False) != new_best["config"].get("parts", False)
            with_parts = [row for row in a if row["config"].get("parts", False)]
            tier = 1 if (split, family) in TIER1 else 2 if with_parts else 0
            retrain = tier == 1 or (tier == 2 and switches)
            if tier == 2 and switches:
                assert new_best["config"]["parts"] and not old_best["config"].get("parts", False)
            if retrain:
                tasks.extend({"split": split, "family": family, "seed": seed, "tier": tier} for seed in SEEDS)
            arm_rows.append({"split": split, "model": family, "tier": tier, "parts_candidates": len(with_parts),
                "archived_config_id": old_best["id"], "repaired_config_id": new_best["id"],
                "archived_parts": old_best["config"].get("parts", False),
                "repaired_parts": new_best["config"].get("parts", False), "winner_flipped": switches,
                "winner_parts_flag_changed": parts_changed, "archived_utility": old_best["utility"],
                "repaired_utility": new_best["utility"], "repaired_budget": new_best["selected_budget"],
                "final_retraining_scheduled": retrain})
            new_ids = {r["id"]: r for r in b}
            for row in with_parts:
                identity = row["id"]
                new_row = new_ids[identity]
                config_rows.append({"split": split, "model": family, "tier": tier, "stage": row["stage"],
                    "config_id": identity, "trials": len(new_row["receipt_sha256"]), "archived_rank": before_rank[identity],
                    "repaired_rank": after_rank[identity], "archived_utility": row["utility"],
                    "repaired_utility": new_row["utility"], "utility_delta": new_row["utility"] - row["utility"],
                    "archived_spearman": row["point"]["spearman"], "repaired_spearman": new_row["point"]["spearman"],
                    "archived_ndcg_at_5": row["point"]["ndcg_at_5"], "repaired_ndcg_at_5": new_row["point"]["ndcg_at_5"],
                    "archived_budget": row["selected_budget"], "repaired_budget": new_row["selected_budget"],
                    "archived_winner": row == old_best, "repaired_winner": new_row == new_best})
                for h in details[split, family, identity]:
                    trial_rows.append({"split": split, "model": family, "tier": tier, "stage": row["stage"],
                        "config_id": identity, "inner": h["inner"], "seed": h["seed"],
                        "utility": h["utility"], "best_iteration": h["training"]["best_iteration"],
                        "archived_trial_receipt_sha256": h["archived_receipt_sha256"],
                        "repaired_trial_receipt_sha256": h["receipt_sha256"], "slurm_job": h["slurm"]["id"]})
        old_champ = old["splits"][split]["champion"]
        new_champ = best(new.values())["config"]["family"]
        new_splits[split] = {"families": new, "champion": new_champ, "archived_champion": old_champ}
        for entry in arm_rows[arm_start:]:
            entry.update(archived_champion=old_champ, repaired_champion=new_champ, champion_flipped=old_champ != new_champ)
    assert (len(config_rows), len(trial_rows), len(arm_rows), sum(x["tier"] == 1 for x in tasks)) == (71, 213, 75, 12)
    assert sum(r["tier"] == 2 for r in arm_rows) == 27
    assert all(sum(t["split"] == s and t["family"] == f for t in tasks) == 3 for s, f in TIER1)
    output = {}
    for name, rows in (("PARTS_FIX_INNER_LEDGER.tsv", config_rows), ("PARTS_FIX_INNER_SUBFOLDS.tsv", trial_rows),
                       ("PARTS_FIX_SELECTION_DIFF.tsv", arm_rows)):
        output[name] = table(EXP04 / name, rows)
    receipt(SELECTION, {"status": "PASS", "splits": new_splits, "final_tasks": tasks, "total_final_fits": len(tasks),
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0, "archived_selection_sha256": pin(frozen),
        "trial_plan_sha256": pin(PLAN), "unit_test_sha256": pin(UNIT), "tier1_inner_trials": 132,
        "tier2_inner_trials": 81, "tier2_winner_changes": [r for r in arm_rows if r["tier"] == 2 and r["winner_flipped"]],
        "output_sha256": output, "input_sha256": INPUTS})


if __name__ == "__main__":
    main()
