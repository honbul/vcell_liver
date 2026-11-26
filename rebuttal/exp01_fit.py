"""Response-blind E3 hierarchy search and fixed/nested inference on new-cell scaffolds."""
import argparse
from dataclasses import asdict
import os

import numpy as np
import pandas as pd

from shared import BASE, EXP01, MODEL_NAMES, receipt, table
from h3_closing_inputs import INPUTS, KEY, META, pin, read, read_frame
from followup_h2.common import keys_hash, panel_hash
from followup_h2.e3 import REFERENCES, column, read_contract, reference_excluded, role_rows
from followup_h2_e4.data import OUTCOMES, cpu_threads, internal_only, registry, source_context
from followup_h2_e4.model import GRID, GRID_PARTS, PENALTIES, WEIGHTS, Candidate, settings
from followup_h2_e4.selection import InnerMetrics
from followup_h2_e5.anchors import fit_personal, predict_anchor, select_anchors
from followup_h2_e5.kernel import TASK, TAUS, ScreenKernel
from vc_build.external import native_sensitivity
from e5_adapters import anchor_panel

E3 = BASE / "followup_20261124/h2_e1e3"
E5_ROOT = BASE / "followup_20261124/h2_e5_upgrade"
GATE = EXP01 / "e3_baseline_replay_receipt.json"
SELECTION = EXP01 / "e3_hier_mtk_inner_lock.json"
NESTED, FIXED = "E3-Nested-HierMTK", "E3-Fixed-HierMTK"
SHARED, KNOWN = "P3B-Shared", "P3B-InScreen"
CONTROLS = {"C2": "mask", "C3": "shuffle"}
TAU = tuple(t for t in TAUS if t > 0)
ROSTER_SHA256 = "44b53f6506360786a279f5b38d4dd12d648fc85063f0a74748b1b27ab24b1d52"
E5_SELECTION = "2422af579a1a9c6a04cdec721bc6a58c1aa92a18b088b6c75a6a760dc3cc6b86"
REGISTRATION = E3 / "registration"
PROFILES = E3 / "profiles"
UPSTREAM = E5_ROOT / "selection/e5_selection_receipt.json"
MODEL_NAMES.update({f"Hier-MTK-{arm}-{mode}": f"Hier-MTK ({mode}) — {MODEL_NAMES[arm]}"
                    for arm in CONTROLS for mode in ("Shared", "Known")})


def contract():
    gate = read(GATE)
    assert gate["status"] == "PASS" and gate["max_abs_diff"] == 0.
    original = read(E3 / "e3-score/score_receipt.json", gate["archived_sha256"]["score_receipt.json"])
    split, profiles = read_contract(REGISTRATION, PROFILES)
    assert original["split_sha256"] == pin(REGISTRATION / "split_manifest.json")
    assert original["profiles_sha256"] == pin(PROFILES / "receipt.json")
    assert not split["source_outcome_columns_read"] and len(split["inner"]) == 9 and len(split["outer"]) == 3
    cells = read_frame(REGISTRATION / "cell_roster.parquet", ROSTER_SHA256)
    assert (split["cell_roster_sha256"], len(cells), cells.lineage_group.nunique(), cells.family.nunique()) == (
        ROSTER_SHA256, 1014, 991, 980)
    return split, profiles, cells, registry()


def role_engine(role, profiles, cells, reg, *, inner, reference="REF-EXCLUDED"):
    fit, query = role_rows(role, inner=inner)
    f, q = set(fit.cell_id), set(query.cell_id)
    overlap = {"cell": len(f & q), "family980": len(set(cells.loc[list(f)].family) & set(cells.loc[list(q)].family)),
               "parent": len(set(fit[KEY]) & set(query[KEY])),
               "scaffold": len(set(fit[KEY].map(reg.scaffold_block)) & set(query[KEY].map(reg.scaffold_block)))}
    for label, frame in (("fit", fit), ("query", query)):
        assert frame[KEY].map(reg.scaffold_block).notna().all()
        assert keys_hash(frame[KEY].map(reg.scaffold_block).unique()) == role[label + "_scaffolds_sha256"]
    assert set(overlap.values()) == {0} and len(role["zero_overlap_axes"]) == len(overlap)
    assert len(query) == role["query_rows"] and len(fit) == role["fit_rows"]
    assert inner or not set(OUTCOMES) & set(query)
    ids = pd.Index(sorted(set(fit[KEY]) | set(query[KEY])))
    registered_cells = pd.Index(sorted(f | q))
    data = source_context(reg, registered_cells, ids)
    note = profiles["roles"][role["name"]]
    excluded = set(note["used_24h_references"]) & set(note["excluded_references"])
    assert not excluded
    if reference == "REF-EXCLUDED":
        pin(PROFILES / (role["name"] + ".parquet"), note["profile_sha256"])
        data.profiles = reference_excluded(PROFILES, profiles["roles"], role)
    # The v2_base quadrant uses the same sealed full-source chemical coefficients as the E5 fixed policy.
    # Role selection is performed only on E3 inner blocks.
    engine = ScreenKernel(data, fit, query, reg, f"E3/{role['name']}/roles")
    assert not set(engine.fit_cells) & set(engine.query_cells) and engine.stop == fit[KEY].nunique()
    from exp03_fit import numeric_stack
    metadata = {"overlap": overlap, "overlap_used_excluded_references": len(excluded), "role": role["name"],
                "numeric_stack": numeric_stack(),
                "fit_roster_sha256": panel_hash(fit), "query_roster_sha256": panel_hash(query),
                "fit_rows": len(fit), "query_rows": len(query), "fit_cells": len(engine.fit_cells),
                "fit_drugs": len(engine.fit_drugs), "cell_weights": [0.7, 0.2, 0.1]}
    return engine, query, metadata


def measure_grid(index):
    split, profiles, cells, reg = contract()
    pos, part = divmod(index, len(GRID_PARTS))
    role = split["inner"][pos]
    assert role["name"] == f"{pos // 3}-{pos % 3}"
    outer = split["outer"][pos // 3]
    assert (set(role["fit_cells"]) | set(role["query_cells"])) <= set(outer["fit_cells"])
    assert (set(role["fit_drugs"]) | set(role["query_drugs"])) <= set(outer["fit_drugs"])
    model, query, proof = role_engine(role, profiles, cells, reg, inner=True)
    scope = query[META].assign(truth=native_sensitivity(query).to_numpy())
    mask = model.support("lincs", "landmark_mean")
    ev = InnerMetrics(scope, reg.scaffold_block, mask)
    base, shape = GRID_PARTS[part]
    folder = EXP01 / "inner_grid" / f"{index:03d}"
    all_points, files = [], {}
    for w in WEIGHTS:
        path = folder / f"w-{w:g}.tsv"
        previous = path.with_suffix(".json")
        if previous.exists():
            note = read(previous)
            assert note["role"] == role["name"] and note["baseline_replay_sha256"] == pin(GATE)
            assert pin(path, note["tsv_sha256"])
            all_points.append(pd.read_csv(path, sep="\t", float_precision="round_trip"))
            files[path.name] = pin(path)
            continue
        cfg = Candidate(base, shape, w, PENALTIES[0])
        params = settings(model.role, cfg)
        records = []
        for tau in TAU:
            fits, _, covered, _ = model.solutions(params, TASK, tau, PENALTIES, mode="shared")
            np.testing.assert_array_equal(covered[model.selector[1]], mask)
            for p, (pred, iterations, error, solver) in fits.items():
                assert 0 <= error <= 5e-5 and np.isfinite(pred).all()
                actual = Candidate(base, shape, w, p)
                for screen, rho, n in ev.rank(pred):
                    records.append(asdict(actual) | {"candidate": actual.key, "tau": tau,
                        "role": role["name"], "screen": screen, "value": rho, "eligible_drugs": n,
                        "relative_residual": error, "iterations": iterations, "solver": solver})
            print(role["name"], base, shape, w, tau, max(x[2] for x in fits.values()), flush=True)
        assert len(records) == len(TAU) * len(PENALTIES) * 3
        files[path.name] = table(path, records)
        receipt(previous, {"role": role["name"], "baseline_replay_sha256": pin(GATE), "tsv_sha256": files[path.name]})
        all_points.append(pd.DataFrame(records))
    frame = pd.concat(all_points)
    assert len(frame) == len(WEIGHTS) * len(TAU) * len(PENALTIES) * 3
    files["scores.tsv"] = table(folder / "scores.tsv", frame)
    receipt(folder / "receipt.json", {"role_evidence": proof, "quadrant": [base, shape],
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0,
        "baseline_replay_sha256": pin(GATE), "max_relative_residual": frame.relative_residual.max(),
        "files": files, "input_sha256": INPUTS})


def seal_kernels():
    split, _, _, _ = contract()
    frames, sources = [], {}
    for index in range(9 * len(GRID_PARTS)):
        folder = EXP01 / "inner_grid" / f"{index:03d}"
        path = folder / "receipt.json"
        lock = read(path)
        assert lock["baseline_replay_sha256"] == pin(GATE) and lock["max_relative_residual"] <= 5e-5
        assert lock["outer_query_outcomes_loaded"] == lock["external_cohort_access"] == 0
        pos, part = divmod(index, len(GRID_PARTS))
        assert lock["role_evidence"]["role"] == split["inner"][pos]["name"]
        assert lock["quadrant"] == list(GRID_PARTS[part])
        src = folder / "scores.tsv"
        pin(src, lock["files"]["scores.tsv"])
        frames.append(pd.read_csv(src, sep="\t", float_precision="round_trip").assign(outer=pos//3))
        sources[str(path)] = pin(path)
    keys = ["outer", "base", "shape", "weight", "penalty", "tau", "candidate"]
    all_scores = pd.concat(frames, ignore_index=True)
    assert not all_scores.duplicated(keys + ["role", "screen"]).any()
    objective = (all_scores.groupby(keys + ["screen"]).value.mean().groupby(level=keys)
                 .mean().rename("inner_spearman").reset_index())
    order = {v.key: i for i, v in enumerate(GRID)}
    objective["order"] = objective.candidate.map(order) * len(TAU) + objective.tau.map(TAU.index)
    chosen = {}
    for k, part in objective.groupby("outer"):
        assert len(part) == 800
        pick = part.sort_values(["inner_spearman", "order"], ascending=[False, True]).iloc[0].to_dict()
        chosen[str(k)] = {x: y for x, y in pick.items() if x not in ("order", "outer")} | {"family": TASK}
    fixed = read(UPSTREAM, E5_SELECTION)["policies"]["T3/3"]["H2-v3-Combined"]
    assert (fixed["base"], fixed["family"], fixed["weight"], fixed["penalty"], fixed["tau"],
            fixed["intercept_candidate"]) == ("v2_base", TASK, 1., 2., 4., "screen_median_centered_shrinkage")
    source = EXP01 / "e3_kernel_lock.json"
    digest = table(EXP01 / "E3_HIER_MTK_INNER_KERNEL_GRID.tsv", objective)
    receipt(source, {"choices": chosen, "fixed": fixed, "kernel_grid_sha256": digest,
        "objective": "maximum equal-screen within-drug Spearman on REF-EXCLUDED inner support, Shared inference; E5 grid order breaks ties",
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0, "grid_receipts": sources, "input_sha256": INPUTS})


def select_fold(fold):
    split, profiles, cells, reg = contract()
    kernels = EXP01 / "e3_kernel_lock.json"
    lock = read(kernels)
    policy = lock["choices"][str(fold)]
    evs, checks = [], []
    for role in split["inner"][fold * 3:fold * 3 + 3]:
        engine, q, evidence = role_engine(role, profiles, cells, reg, inner=True)
        ev, meta, solver = anchor_panel(engine, q, policy, complete_c1_fallback=True)
        evs.append((role["name"], ev, meta))
        checks.append(evidence | {"solver": solver})
    choice, scores = select_anchors(evs, extras=True)
    output = EXP01 / "fold_selection" / str(fold)
    digest = table(output / "anchor_grid.tsv", scores)
    receipt(output / "receipt.json", {"fold": fold, "policy": policy | choice, "evidence": checks,
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0, "complete_C1_fallback_on_unobserved": True,
        "anchor_grid_sha256": digest, "e3_kernel_lock_sha256": pin(kernels), "input_sha256": INPUTS})


def lock_final():
    kernels = EXP01 / "e3_kernel_lock.json"
    prior = read(kernels)
    chosen, files = {}, {}
    for fold in range(3):
        p = EXP01 / "fold_selection" / str(fold) / "receipt.json"
        row = read(p)
        assert row["fold"] == fold and row["e3_kernel_lock_sha256"] == pin(kernels)
        assert not row["outer_query_outcomes_loaded"] and not row["external_cohort_access"]
        assert row["complete_C1_fallback_on_unobserved"]
        pin(p.with_name("anchor_grid.tsv"), row["anchor_grid_sha256"])
        chosen[str(fold)], files[str(p)] = row["policy"], pin(p)
    receipt(SELECTION, {"choices": chosen, "fixed": prior["fixed"], "fold_receipts": files,
        "outer_query_outcomes_loaded": 0, "external_cohort_access": 0, "input_sha256": INPUTS})


def output_column(policy, reference, model):
    return f"{policy}/{reference}/{model}"


def freeze(fold):
    split, profiles, cells, reg = contract()
    lock = read(SELECTION)
    assert not lock["outer_query_outcomes_loaded"] and not lock["external_cohort_access"]
    role = split["outer"][fold]
    archived_dir = E3 / "e3-forecast" / str(fold)
    archive_seal = read(archived_dir / "receipt.json")
    assert archive_seal["outer_query_outcomes_loaded"] == 0
    assert archive_seal["query_roster_sha256"] == role["query_roster_sha256"]
    archive = read_frame(archived_dir / "forecast.parquet", archive_seal["forecast_sha256"])
    assert panel_hash(archive) == role["query_roster_sha256"]
    forecasts, fits, fallback_audit = {}, {}, {}
    for ref in REFERENCES:
        engine, q, proof = role_engine(role, profiles, cells, reg, inner=False, reference=ref)
        measured = engine.support("lincs", "landmark_mean")
        forecasts[ref + "/observed"] = measured
        # Fallback retains both the chemistry/target residual and its original C1 anchor.
        assert archive[META].equals(q[META])
        np.testing.assert_array_equal(measured, archive[ref + "/observed"])
        computed = engine.extract_rows(engine._c1)
        c1 = archive[column("E3-Nested", ref, "C1")].to_numpy()
        fallback_audit[ref] = {"cpu_forward_vs_frozen_C1_max_abs_diff": float(np.abs(computed-c1).max()),
                               "frozen_C1_reused_for_unobserved_rows": int((~measured).sum())}
        forecasts[ref + "/C1-fallback"] = c1
        for key, policy in ((NESTED, lock["choices"][str(fold)]), (FIXED, lock["fixed"])):
            fits[key, ref] = {}
            for arm, control in (("real", "real"), *CONTROLS.items()):
                pred, gram, available, solve = fit_personal(engine, policy, mode="both", control=control)
                np.testing.assert_array_equal(available[engine.selector[1]], measured)
                assert solve["relative_residual"] <= 5e-5
                # Match the E5 controls by locking the anchor rule and applying the arm-specific Gram.
                offset = predict_anchor(engine, policy["intercept"], gram, available)[engine.selector[1]]
                for mode, code in (("shared", SHARED), ("in_screen", KNOWN)):
                    if arm != "real":
                        code = f"Hier-MTK-{arm}-{'Shared' if mode == 'shared' else 'Known'}"
                    forecasts[output_column(key, ref, code)] = np.where(measured, pred[mode] + offset, c1)
                fits[key, ref][arm] = solve
    assert not (forecasts["REF-EXCLUDED/observed"] & ~forecasts["REF-INCLUDED/observed"]).any()
    panel = q[META].assign(**forecasts)
    assert np.isfinite(panel[list(forecasts)]).all().all()
    dest = EXP01 / "forecasts" / str(fold)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "predictions.parquet"
    panel.to_parquet(path, index=False)
    receipt(dest / "receipt.json", {"fold": fold, "role": proof, "outer_query_outcomes_loaded": 0,
        "external_cohort_access": 0, "selection_sha256": pin(SELECTION),
        "predictions_sha256": pin(path), "fits": {"/".join(k): v for k, v in fits.items()},
        "unobserved_frozen_C1_fallback": fallback_audit, "input_sha256": INPUTS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("grid", "kernels", "anchors", "lock", "freeze"))
    p.add_argument("index", nargs="?", type=int)
    a = p.parse_args()
    cpu_threads()
    internal_only()
    if a.operation in ("kernels", "lock"):
        {"kernels": seal_kernels, "lock": lock_final}[a.operation]()
    else:
        index = a.index if a.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        {"grid": measure_grid, "anchors": select_fold, "freeze": freeze}[a.operation](index)
