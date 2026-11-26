"""Freeze symmetric CrossScreen chemical anchors and strictly unexposed v1_base policies."""
import argparse
import os

import numpy as np
import pandas as pd

from shared import EXP03, MODEL_NAMES, receipt, table
from h3_closing_inputs import E5, E5_SCORE, INPUTS, KEY, META, pin
from h3_closing_inputs import read
from h3_closing_native import load_e5
from followup_h2.common import panel_hash
from followup_h2.e1 import CHEM_GRID, chem_anchors, label
from followup_h2_e4.data import OUTCOMES, cpu_threads, internal_only, registry
from followup_h2_e4.model import GRID, LOSO, POOLED
from followup_h2_e4.selection import InnerMetrics, macros, role_data
from followup_h2_e5.anchors import fit_personal, predict_anchor, select_anchors
from followup_h2_e5.kernel import BASELINE, STRUCTURES, TASK, TAUS, ScreenKernel
from followup_h2_e5.registration import read_split, source_only
from followup_h2_e5.select import COMBINED, P1, SHARED, regrets, winner
from vc_build.external import native_sensitivity

from e5_adapters import anchor_panel

SPLIT = E5 / "preflight/split.json"
SEAL = E5 / "selection/e5_selection_receipt.json"
KERNELS = E5 / "kernels/kernels.json"
C1 = "C1"
CHEM, CHEM_POOL = "Cchem-int", "Cchem-int-pooled"
HIER, MINIMAX, MINIMAX_POOL = "Hier-MTK-v1base", "Minimax-v1base", "Minimax-v1base-pooled16"
MODELS = (CHEM, CHEM_POOL, HIER, MINIMAX, MINIMAX_POOL)
HELD_SCREENS = ("CTRPv2", "GDSC2", "PRISM20Q2")
MODEL_NAMES.update({CHEM_POOL: "ChemTarget+Int (Sel-Pooled)",
                    HIER: "Hier-MTK (unexposed v1 base)", MINIMAX: "Minimax-Base (unexposed v1 base, LOSO anchor)",
                    MINIMAX_POOL: "Minimax-Base (unexposed v1 base, pooled anchor)"})


def split_lock():
    lock = read(SEAL, "2422af579a1a9c6a04cdec721bc6a58c1aa92a18b088b6c75a6a760dc3cc6b86")
    pin(SPLIT, lock["split_sha256"])
    assert lock["external_cohort_access"] == lock["external_score_access"] == 0
    return read_split(SPLIT.parent), lock


def inner_geometry(fold, split, lock):
    original = read(KERNELS, lock["kernel_selection_sha256"])
    path = KERNELS.with_name("kernel_objectives.tsv")
    pin(path, original["kernel_objectives_sha256"])
    assert original["external_cohort_access"] == 0
    assert original["registration_sha256"] == pin(SPLIT)
    part = pd.read_csv(path, sep="\t", float_precision="round_trip")
    part = part.loc[part.outer.eq(f"T1/{fold}")]
    if part.empty:
        raise ValueError("No registered CrossScreen kernel objective")
    order = {config.key: i for i, config in enumerate(GRID)}
    choices, tables = {}, []
    for model, label, family, old_model, n in (
        (HIER, "P3-Best", TASK, COMBINED, 80 * (len(TAUS) + 2)), (MINIMAX, "P1", BASELINE, P1, 80)
    ):
        q = part.loc[part.comparison.eq(label) & part.base.eq("v1_base")].copy()
        assert len(q) == n and q.candidate.str.startswith("v1_base/").all()
        family_order = {name: i for i, name in enumerate((BASELINE, *STRUCTURES))}
        q["order"] = (q.family.map(family_order) * len(GRID) * len(TAUS)
                      + q.tau.map(TAUS.index) * len(GRID) + q.candidate.map(order))
        q = regrets(q)
        choice = winner(q, "absolute_regret")
        assert choice["base"] == "v1_base" and choice["family"] == family
        choices[model] = choice
        chosen = q.candidate.eq(choice["candidate"]) & q.tau.eq(choice["tau"]) & q.family.eq(choice["family"])
        tables.append(q.assign(model=model, chosen=chosen))
        assert lock["policies"][f"T1/{fold}"][old_model]["base"] == "v2_base"
        assert lock["policies"][f"T1/{fold}"][old_model]["family"] == family
    return choices, pd.concat(tables, ignore_index=True)


def input_role(split, fold, name, reg, *, inner):
    role = split["roles"][name]
    outer = split["roles"][f"T1/{fold}/outer"]
    held = HELD_SCREENS[fold]
    assert outer["query_screens"] == [held]
    assert set(role["overlap"].values()) == {0}
    assert held not in role["fit_screens"] and (not inner or held not in role["query_screens"])
    if inner:
        from followup_h2_e4.split import overlaps
        assert not any(overlaps(reg, set(role["fit_parents"]) | set(role["query_parents"]),
                                outer["query_parents"]).values())
    data, fit, query = role_data(role, reg, inner=inner)
    assert held not in fit.source_id.unique() and not set(fit.row_id) & set(query.row_id)
    assert not set(query.source_id) & {held} if inner else set(query.source_id) == {held}
    assert inner or not set(OUTCOMES) & set(query)
    proof = {"role": name, "fit_rows": len(fit), "query_rows": len(query), "held_screen": held,
             "fit_screens": list(fit.source_id.unique()), "query_screens": list(query.source_id.unique()),
             "scaffold_family_alias_overlap": role["overlap"], "fit_roster_sha256": panel_hash(fit),
             "query_roster_sha256": panel_hash(query), "outer_query_outcomes_loaded": 0}
    return ScreenKernel(data, fit, query, reg, name), query, proof


def chem_parts(engine):
    a = engine.baseline_anchor[engine.selector[1]]
    rc = engine.baseline_residual[engine.selector]
    original = engine.extract_rows(engine._c1)
    error = float(np.abs(original - a - rc).max())
    assert error < 1e-6
    return rc, a, error


def numeric_stack():
    import scipy
    import sklearn
    import torch
    return {m.__name__: m.__version__ for m in (np, pd, scipy, sklearn, torch)}


def collect(fold):
    source_only()
    split, old = split_lock()
    choices, kernels = inner_geometry(fold, split, old)
    reg = registry()
    chemistry, anchor_roles, evidence = {}, {}, []
    anchor_rows = []
    for kind in (POOLED, LOSO):
        chem_rows = []
        anchors = {m: [] for m in (HIER, MINIMAX)}
        for role in split["selections"][f"T1/{fold}/{kind}"]:
            engine, query, proof = input_role(split, fold, role, reg, inner=True)
            rc, _, delta = chem_parts(engine)
            scorer = InnerMetrics(query[META].assign(truth=native_sensitivity(query).to_numpy()), reg.scaffold_block)
            for cfg in CHEM_GRID:
                v = chem_anchors(engine, cfg).numpy()[engine.selector[1]]
                for screen, point, n in scorer.ndcg(rc + v):
                    chem_rows.append({"candidate": label(cfg), "role": role, "screen": screen,
                                      "value": point, "eligible_cells": n})
            for model in ((MINIMAX,) if kind == POOLED else (HIER, MINIMAX)):
                scoring, meta, check = anchor_panel(engine, query, choices[model])
                anchors[model].append((role, scoring, meta))
                proof[model] = check
            evidence.append(proof | {"max_abs_c1_decomposition_error": delta})
        data = pd.DataFrame(chem_rows)
        scores = macros(data)
        cfg = max(CHEM_GRID, key=lambda v: scores[label(v)])
        chemistry[kind] = {"spec": list(cfg), "inner_ndcg_at_5": float(scores[label(cfg)])}
        anchor_rows.append(data.assign(kind=kind, model=CHEM, tier="screen", chosen=data.candidate.eq(label(cfg))))
        anchor_rows.append(scores.rename("value").reset_index().assign(kind=kind, model=CHEM, tier="macro",
            chosen=lambda a: a.candidate.eq(label(cfg))))
        for model, sample in anchors.items():
            if not sample:
                continue
            pick, ledger = select_anchors(sample, extras=kind == LOSO)
            method = MINIMAX_POOL if model == MINIMAX and kind == POOLED else model
            anchor_roles[method] = choices[model] | pick | {"anchor_selection": kind}
            anchor_rows.append(ledger.assign(model=method, kind=kind,
                 chosen=lambda a: a.candidate.eq(pick["intercept_candidate"])))
    dest = EXP03 / "selection" / str(fold)
    hashes = {"v1base_kernel_grid.tsv": table(dest / "v1base_kernel_grid.tsv", kernels),
              "chem_and_v1base_anchor_grid.tsv": table(dest / "chem_and_v1base_anchor_grid.tsv", pd.concat(anchor_rows))}
    receipt(dest / "receipt.json", {"fold": fold, "held_screen": HELD_SCREENS[fold], "selection_inputs": evidence,
        "chemistry": chemistry, "chemistry_primary": LOSO, "chemistry_grid_size": len(CHEM_GRID),
        "kernel_base_allowlist": ["v1_base"], "hierarchy_objective": "restricted_P3-Best",
        "numeric_stack": numeric_stack(), "policies": anchor_roles, "files": hashes,
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0, "input_sha256": INPUTS})


def exact_reseal(fold):
    source_only()
    split, old = split_lock()
    choices, kernels = inner_geometry(fold, split, old)
    dest = EXP03 / "selection" / str(fold)
    prior = EXP03 / "selection_task_only" / str(fold)
    prior.parent.mkdir(parents=True, exist_ok=True)
    current = read((dest if dest.exists() else prior) / "receipt.json")
    if current.get("hierarchy_objective") == "restricted_P3-Best":
        return
    if not prior.exists():
        dest.rename(prior)
    previous = read(prior / "receipt.json")
    assert previous["outer_query_outcomes_loaded"] == previous["external_cohort_access"] == 0
    for name, digest in previous["files"].items():
        pin(prior / name, digest)
    u = pd.read_csv(prior / "chem_and_v1base_anchor_grid.tsv", sep="\t", float_precision="round_trip")
    evidence = previous["selection_inputs"]
    policies = previous["policies"]
    earlier = policies[HIER]
    updated = choices[HIER]
    same = all(earlier[k] == updated[k] for k in ("base", "family", "shape", "weight", "penalty", "tau"))
    if same:
        policies[HIER] = earlier | updated
    else:
        reg, evs = registry(), []
        proofs = {d["role"]: d for d in evidence}
        for role in split["selections"][f"T1/{fold}/{LOSO}"]:
            engine, query, evidence_this = input_role(split, fold, role, reg, inner=True)
            scorer, info, solved = anchor_panel(engine, query, updated)
            evs.append((role, scorer, info))
            assert proofs[role]["query_roster_sha256"] == evidence_this["query_roster_sha256"]
            proofs[role][HIER] = solved
        selected, anchor_grid = select_anchors(evs, extras=True)
        policies[HIER] = updated | selected | {"anchor_selection": LOSO}
        revised = anchor_grid.assign(model=HIER, kind=LOSO,
                                     chosen=lambda a: a.candidate.eq(selected["intercept_candidate"]))
        u = pd.concat([u.loc[~u.model.eq(HIER)], revised], ignore_index=True)
    files = {"v1base_kernel_grid.tsv": table(dest / "v1base_kernel_grid.tsv", kernels),
             "chem_and_v1base_anchor_grid.tsv": table(dest / "chem_and_v1base_anchor_grid.tsv", u)}
    fields = {k: v for k, v in previous.items() if k not in ("slurm", "input_sha256", "files")}
    receipt(dest / "receipt.json", fields | {"hierarchy_objective": "restricted_P3-Best", "files": files,
        "policies": policies, "selection_inputs": evidence, "task_only_preliminary_receipt_sha256": pin(prior / "receipt.json"),
        "task_only_and_p3best_selected_same_geometry": same, "input_sha256": previous["input_sha256"] | INPUTS})


def frozen(fold):
    internal_only()
    split, old = split_lock()
    lock = EXP03 / "selection" / str(fold) / "receipt.json"
    choices = read(lock)
    assert choices["fold"] == fold and choices["chemistry_grid_size"] == 9
    assert choices["kernel_base_allowlist"] == ["v1_base"]
    assert choices["hierarchy_objective"] == "restricted_P3-Best"
    gate_path = EXP03 / "c1_forward_probe" / "40275" / f"{fold}.json"
    gate = read(gate_path)
    assert gate["status"] == "PASS" and gate["C1_max_abs_diff"] == 0.
    assert gate["software"] == numeric_stack() == choices["numeric_stack"]
    assert choices["outer_query_outcomes_loaded"] == choices["external_cohort_access"] == 0
    for name, sha in choices["files"].items():
        pin(lock.with_name(name), sha)
    reg = registry()
    engine, query, proof = input_role(split, fold, f"T1/{fold}/outer", reg, inner=False)
    # An outer forecast artifact can be opened only after the inner decisions are sealed.
    score = read(E5 / "score/score_receipt.json", E5_SCORE)
    old_forecast = load_e5(fold, score)
    assert old_forecast[META].equals(query[META])
    residual, baseline_anchor, component_error = chem_parts(engine)
    archived = old_forecast.C1.to_numpy(dtype=float)
    c1_error = float(np.abs(archived - baseline_anchor - residual).max())
    assert c1_error < 1e-6, c1_error
    forward_error = float(np.abs(engine.extract_rows(engine._c1) - archived).max())
    assert forward_error == 0., forward_error
    assert proof["query_roster_sha256"] == gate["fit"]["query_roster_sha256"]
    # Subtract from the archived score to preserve the original FP32 C1 rounding.
    rc = archived - baseline_anchor
    forecast = {"__cchem_personal": rc}
    for name, mode in ((CHEM, LOSO), (CHEM_POOL, POOLED)):
        cfg = choices["chemistry"][mode]["spec"]
        value = chem_anchors(engine, cfg).numpy()[engine.selector[1]]
        forecast[name] = rc + value
    diagnostics, cache = {}, {}
    for name, policy in choices["policies"].items():
        assert policy["base"] == "v1_base"
        key = policy["family"], policy["candidate"], policy["tau"]
        if key not in cache:
            cache[key] = fit_personal(engine, policy, mode="shared")
        person, gram, observed, diag = cache[key]
        assert 0 <= diag["relative_residual"] <= 5e-5
        np.testing.assert_array_equal(observed[engine.selector[1]], old_forecast.lincs_observed)
        anchor = predict_anchor(engine, policy["intercept"], gram, observed)[engine.selector[1]]
        forecast[f"__personal_{name}"] = person
        forecast[name] = person + anchor
        diagnostics[name] = diag
    assert set(MODELS) <= set(forecast) and np.isfinite(np.column_stack(list(forecast.values()))).all()
    folder = EXP03 / "forecasts" / str(fold)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "predictions.parquet"
    query[META].assign(lincs_observed=old_forecast.lincs_observed, **forecast).to_parquet(path, index=False)
    receipt(folder / "receipt.json", {"fold": fold, **proof, "selection_sha256": pin(lock),
        "external_cohort_access": 0, "outer_query_outcomes_loaded": 0, "predictions_sha256": pin(path),
        "C1_max_abs_diff": c1_error, "C1_decomposition_error": component_error,
        "C1_forward_max_abs_diff": forward_error, "C1_parity_receipt_sha256": pin(gate_path),
        "numeric_stack": numeric_stack(), "diagnostics": diagnostics, "input_sha256": INPUTS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "exactselect", "freeze"))
    p.add_argument("index", type=int, nargs="?")
    a = p.parse_args()
    cpu_threads()
    {"select": collect, "exactselect": exact_reseal, "freeze": frozen}[a.stage](a.index if a.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]))
