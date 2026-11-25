"""Verify upstream inputs and describe the recorded search, without fitting a policy."""
from dataclasses import asdict
import json
import os

import pandas as pd

from followup_h2.common import sha256
from followup_h2.e3 import FIXED_V2, V1_RUN
from followup_h2_e4.model import Candidate, role_fold, settings, v2_policy
from vc_build.io import publish_json

from trackb_replay import ARCHIVE, BASE, E3, E5, E5_SCORE, E5_SELECTION, HOME, TABLES, read, require_replay, timestamp

ROSTER = E3 / "registration/cell_roster.parquet"
ROSTER_SHA = "44b53f6506360786a279f5b38d4dd12d648fc85063f0a74748b1b27ab24b1d52"
V2_SHA = "839ec38a0825824ab155785a8115a4f810fc8f4308ed95b38af3a21daaeaa415"
V1_SHA = "02d9c3e8cac5a1b6829e889286f12ad659fda3b8815735d9b4600c9bb30d7f91"
SELECTION = E5 / "selection/e5_selection_receipt.json"
OBJECTIVES = E5 / "kernels/kernel_objectives.tsv"
ANCHORS = E5 / "selection/anchor_grid.tsv"
GRID_SHA = E5 / "kernels/kernels.json"


def outputs(frame, name):
    file = TABLES / name
    with file.open("x") as h:
        frame.to_csv(h, sep="\t", index=False, na_rep="NA")
    return file


def role_name(role):
    return "T3/0" if role == "T3/3" else role


def coordinates(x):
    return x["family"], x["candidate"], float(x["tau"])


def search_comparison(policies, grid):
    """Stratify the stored objective at the registered tie band, for description only."""
    rows = []
    columns = ("pooled", "loso", "absolute_regret", "relative_regret", "penalty", "weight", "tau")
    for (role, comparison), g in grid.groupby(["outer", "comparison"], sort=True):
        assert set(g.base) == {"v1_base", "v2_base"}
        for objective in (("absolute_regret", "relative_regret") if comparison == "P1" else ("absolute_regret",)):
            pair = {}
            row = {"role": role_name(role), "selection_role": role, "comparison": comparison,
                   "objective": objective, "tie_band": .001}
            for base, pool in g.groupby("base", sort=True):
                near = pool[pool[objective] <= pool[objective].min() + .001]
                x = near.sort_values(["penalty", objective, "order"], ascending=[False, True, True]).iloc[0]
                pair[base] = x
                row.update({f"{base}_{c}": x[c] for c in (*columns, "candidate", "family", "shape")})
                for method in ("Sel-Pooled", "Sel-LOSO"):
                    matches = {arm: p["inner_ndcg_at_5"] for arm, p in policies[role].items()
                               if coordinates(p) == coordinates(x) and p["anchor_selection"] == method}
                    prefix = f"{base}_{method}"
                    # Anchors were evaluated only on actual locked geometries and method.
                    row[f"{prefix}_ndcg_at_5"] = max(matches.values()) if matches else None
                    row[f"{prefix}_ndcg_evidence"] = (json.dumps(matches, sort_keys=True) if matches
                                                      else "exact_geometry_not_in_archived_anchor_grid")
            for c in columns:
                row[f"v2_minus_v1_{c}"] = pair["v2_base"][c] - pair["v1_base"][c]
            for m in ("Sel-Pooled", "Sel-LOSO"):
                a, b = (row[f"{x}_{m}_ndcg_at_5"] for x in ("v2_base", "v1_base"))
                row[f"v2_minus_v1_{m}_ndcg_at_5"] = a - b if a is not None and b is not None else None
            rows.append(row)
    return pd.DataFrame(rows)


def resolved_coefficients(policies):
    out = []
    for role, models in sorted(policies.items()):
        role_src = role + "/outer"
        fold = role_fold(role_src)
        assert fold == (int(role.split("/")[1]) if role.startswith("T2/") else 3)
        old = asdict(v2_policy(role_src))
        variants = [(a, p, "real") for a, p in models.items()]
        if role.startswith("T2/"):
            variants += [("C2", models["H2-v3-Combined"], "mask"), ("C3", models["H2-v3-Combined"], "shuffle")]
        for arm, policy, control in variants:
            d = asdict(settings(role_src, Candidate(*(policy[k] for k in ("base", "shape", "weight", "penalty"))),
                                control=control))
            assert d["lincs"]["kernel"] == policy["shape"] and d["penalty"] == policy["penalty"]
            inherited = policy["base"] == "v2_base"
            out.append({"role": role_name(role), "selection_role": role, "arm": arm, "base": policy["base"],
                        "role_fold_upstream": fold, "inherits_v2_champion": inherited,
                        "upstream_selection_excluded_held_screen": False if role.startswith("T1/") and inherited else None,
                        "e5_inner_selection_and_refit_excluded_held_screen": role.startswith("T1/"),
                        "source": "v2_external_policy_3" if inherited and fold == 3 else
                                  ("v2_fold_policy" if inherited else "Design_defaults"),
                        "tau": policy["tau"], "kernel_family": policy["family"],
                        "intercept_family": policy["intercept"]["family"],
                        "intercept_parameters_json": json.dumps(policy["intercept"], sort_keys=True),
                        "anchor_selection": policy["anchor_selection"], "inner_ndcg_at_5": policy["inner_ndcg_at_5"],
                        **{k: v for k, v in d.items() if k not in {"lincs", "cell_views", "drug_views"}},
                        **{f"lincs_{k}": v for k, v in d["lincs"].items()},
                        "cell_views_json": json.dumps(d["cell_views"]),
                        "drug_views_json": json.dumps(d["drug_views"]),
                        "upstream_v2_design_json": json.dumps(old, sort_keys=True)})
    return pd.DataFrame(out)


def main():
    gate = require_replay()
    started = timestamp()
    git_pin = HOME / "analysis/pins/v2_final_selection.json"
    assert sha256(git_pin) == sha256(FIXED_V2) == V2_SHA
    score = read(ARCHIVE / "score_receipt.json")
    selection = read(SELECTION)
    assert selection["external_cohort_access"] == selection["external_score_access"] == 0
    inputs = {FIXED_V2: V2_SHA, V1_RUN / "champion.json": V1_SHA, git_pin: V2_SHA,
              ROSTER: ROSTER_SHA, SELECTION: E5_SELECTION, ARCHIVE / "score_receipt.json": E5_SCORE,
              OBJECTIVES: selection["kernel_objectives_sha256"], ANCHORS: selection["anchor_grid_sha256"],
              GRID_SHA: selection["kernel_selection_sha256"]}
    for i in range(7):
        p = E5 / "forecasts" / str(i) / "receipt.json"
        inputs[p] = score["forecast_receipt_sha256"][str(i)]
        assert read(p)["selection_sha256"] == E5_SELECTION
    for p, h in inputs.items():
        assert sha256(p) == h, p
    policies = selection["policies"]
    grid = pd.read_csv(OBJECTIVES, sep="\t", float_precision="round_trip")
    assert len(grid) == 19040 and set(grid.outer) == set(policies)
    sensitivity = search_comparison(policies, grid)
    resolved = resolved_coefficients(policies)
    files = [outputs(sensitivity, "E5_UPSTREAM_PROVENANCE_AND_V1_V2_SENSITIVITY.tsv"),
             outputs(resolved, "E5_RESOLVED_KERNEL_COEFFICIENTS.tsv")]
    publish_json(TABLES / "e5_provenance_receipt.json", {
        "started_at_utc": started, "finished_at_utc": timestamp(), "job_id": os.environ["SLURM_JOB_ID"],
        "machine_replay_passed_at_utc": gate["passed_at_utc"], "input_sha256": {str(p): h for p, h in inputs.items()},
        "pinned_v2_git_commit": "dafa4d82ff5e568ace6a58b4275620b34a4061c0",
        "pinned_v2_git_path": "reports/nextgen_h2_v2/final_selection.json",
        "source_objective_rows": len(grid), "comparison_rows": len(sensitivity), "resolved_rows": len(resolved),
        "retrained_models": 0, "refits": 0, "reselected_policies": 0,
        "ndcg_rule": "Exact family, tau, base, shape, weight and lambda match to an archived anchor input, separately by selection regime. Missing base-matched scores are unidentifiable from frozen tables.",
        "comparison_rule": "Archived regret relative to overall maxima. Describe candidates in each base within 0.001 of its minimum, then largest lambda, smaller regret, archived order. No policy changed.",
        "output_sha256": {p.name: sha256(p) for p in files},
    })


if __name__ == "__main__":
    main()
