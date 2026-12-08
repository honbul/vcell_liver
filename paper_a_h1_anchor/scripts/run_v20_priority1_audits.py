"""Reaggregate archived H1-v2 and E2 scores, and run frozen-model sensitivities."""
from pathlib import Path

import numpy as np
import pandas as pd

from followup_h1_e2 import forecast as raw
from followup_h1_e2 import score as e2_score
from nextgen_h1_anchor.cli import bundle as v1_package
from nextgen_h1_anchor.metrics import NAMES, Retrieval, mean_valid
from nextgen_h1_anchor.models import assay_prior
from nextgen_h1_v2.data import partitions, source
from nextgen_h1_v2.freeze import read_package
from nextgen_h1_v2.predict import anchors_v1, old_receipts
from vc_build.v0plus_score import correlations

from v20_common import (
    ABSOLUTE, ANCHOR, BASE, DRAWS, DUAL, E2, H1, KEY_METRICS, PAIRED, PAN, RHO006, RNA_TASKS,
    STUDY, TASKS, V1, checked, contrasts, freeze_path, h1_score_tasks, parallel, prediction, registry,
    quantiles, ranks, read_json, receipt, replay, supported_task, task_files, write_table,
)
from v20_prior_aliases import AliasIndex, ID_SOURCES

A, D = f"{ANCHOR}/5", f"{DUAL}/5"
A0, D0 = f"{ANCHOR}/0", f"{DUAL}/0"
S8 = {
    "LIMORE": [(D, ref) for ref in ("B1/5", D0, A, "B2/5", "B3/5", "N1-Dual/5", "N2/5")]
    + [(A, "B1/5")],
    "LICOB": [(A, ref) for ref in ("B1/5", A0, "Bsimple/5", "B2/5", "B3/5", "N1/5")]
    + [(D, ref) for ref in ("B1/5", D0, A, "N1-Dual/5", "B2/5", "B3/5", "Bsimple/5", "N2/5")],
    "LIMORE_to_LICOB": [(A, ref) for ref in ("Bsimple/5", A0, "B2/5", "B3/5", "N1/5")],
}
FAMILIES = [f"Family-{family}/5" for family in "ABCD"]
H1_KEYS = ["study", "candidate", "comparator", "metric"]
VALUES = ["delta", "lo95", "hi95"]


def packet(task):
    old_stamp, old = v1_package(V1 / f"freeze-v1/{task}")
    assert len(old_stamp["anchors"]) == len(old.anchors) == 8
    archived = anchors_v1(task, old_receipts()[0])
    return old, archived


def h1_task(task):
    study = task.rsplit("-", 1)[0]
    manifest = read_json(freeze_path(task))
    keys = set(k for pair in S8.get(study, ()) for k in pair)
    order_row = None
    if study != "LIMORE_to_LICOB":
        keys.update((D, "B2/5", "B3/5"))
    if study == "LIMORE":
        keys.update(FAMILIES)
    t = supported_task(task, keys)
    if study == "LIMORE_to_LICOB":
        return t, order_row
    old, original = packet(task)
    arch = prediction(task)
    order = {mode: np.asarray(manifest["orders"][mode][:5]) for mode in ("anchor", "dual")}
    a8 = np.asarray(old.anchors)
    assert read_json(V1 / f"freeze-v1/{task}/freeze.json")["anchors"] == manifest["a8"]
    assert np.array_equal(original["q"], arch["q"]) and np.array_equal(original["index"], arch["index"])
    assert np.array_equal(original["group"], arch["group"])
    assert set(order["anchor"]) <= set(a8) and set(order["dual"]) <= set(a8)
    lookup = {col: i for i, col in enumerate(a8)}
    error = {}
    for arm in ("B2", "B3"):
        cfg = manifest["simple"]["configs"][arm]
        for mode, selected in order.items():
            old.anchors = selected
            x = original["x"][:, [lookup[col] for col in selected]]
            p = old.predict(x, 5, cfg, rna_index=original["index"])[:, arch["q"]]
            key = f"{arm}/5"
            if mode == "anchor":
                error[arm] = float(np.max(np.abs(p - t.p[key])))
                assert error[arm] < 1e-11, (task, arm, error[arm])
            else:
                t.p[f"{arm}-Dual-order/5"] = p
    order_row = dict(task=task, study=study, scope="fold_anchor_overlap", independent_groups=len(t.group),
                     overlap_k5=len(set(order["anchor"]) & set(order["dual"])),
                     anchor_order="|".join(manifest["a8"][lookup[col]] for col in order["anchor"]),
                     dual_order="|".join(manifest["a8"][lookup[col]] for col in order["dual"]),
                     B2_replay_max_abs=error["B2"], B3_replay_max_abs=error["B3"])
    return t, order_row


def audit_h1():
    items = parallel(h1_task, TASKS)
    tasks = [t for t, _ in items]
    stats, groups = h1_score_tasks(tasks)
    rows = [r for s, pairs in S8.items() for r in contrasts(stats[s], groups[s], pairs, study=s)
            if r["metric"] in KEY_METRICS]
    assert len(rows) == 27 * 4
    archived = pd.read_csv(PAIRED, sep="\t").query("panel == 'Q8' and k == 5")
    hcc = replay(rows, archived, H1_KEYS, VALUES, 1e-9)
    orders = [r for _, r in items if r is not None]
    assert len(orders) == 15
    error = max(max(r["B2_replay_max_abs"], r["B3_replay_max_abs"]) for r in orders)
    for study, values in stats.items():
        if study == "LIMORE_to_LICOB":
            continue
        orders.extend(contrasts(values, groups[study], [(D, f"{arm}/5")
                     for arm in ("B2", "B3", "B2-Dual-order", "B3-Dual-order")],
                     study=study, scope="paired", bootstrap="H1 joint lineage by fold"))
    controls = replay([r for r in orders if r.get("comparator") in ("B2/5", "B3/5")],
                      archived, H1_KEYS, VALUES, 1e-9)
    limore = [t for t in tasks if t.study == "LIMORE"]
    nested = contrasts(stats["LIMORE"], limore, [(D, f) for f in FAMILIES],
                       study="LIMORE", task="all", scope="paired")
    absolute = pd.read_csv(ABSOLUTE, sep="\t").query("panel == 'Q8' and study == 'LIMORE' and k == 5")
    check = []
    for arm in [D, *FAMILIES]:
        for j, metric in enumerate(NAMES):
            block = stats["LIMORE"][arm][:, j]
            check.append(dict(arm=arm.rsplit("/", 1)[0], metric=metric, value=block[0],
                              lo95=quantiles(block[1:])[0], hi95=quantiles(block[1:])[1]))
    family = replay(check, absolute, ["arm", "metric"], ["value", "lo95", "hi95"], 1e-9)
    from v20_common import h1_fit
    for t in limore:
        manifest = read_json(freeze_path(t.task))
        champion = manifest["choices"]["dual"]["champion"]
        assert np.max(np.abs(t.p[D] - t.p[f"Family-{champion}/5"])) < 1e-11
        t.p = {arm: t.p[arm] for arm in [D, *FAMILIES]}
        _, (metrics, _, _) = h1_fit(t)
        for arm, value in metrics.items():
            for j, metric in enumerate(NAMES):
                lo, hi = quantiles(value[1:, j])
                nested.append(dict(task=t.task, study=t.study, scope="fold_absolute",
                                   selected_family=champion, candidate=arm, metric=metric, candidate_value=value[0, j],
                                   lo95=lo, hi95=hi, independent_groups=len(t.group), draws=DRAWS,
                                   observed_pairs=np.isfinite(t.y).sum(), min_q=t.y.shape[1], max_q=t.y.shape[1]))
    return [
        write_table("H1V2_LICOB_DUAL_COMPLETE_S8.tsv", rows),
        write_table("H1V2_B2_MATCHED_ORDER_AUDIT.tsv", orders),
        write_table("H1V2_LIMORE_NESTED_VS_FIXED_PAIRED.tsv", nested),
    ], dict(hcc_s8_max_abs=hcc, locked_paired_max_abs=controls, locked_prediction_max_abs=error,
            limore_family_absolute_replay_max_abs=family)


def prior_split(study, dev, train, evaluated, aliases):
    overlaps, matrices = [], []
    for peer in dev["prior_names"]:
        ids = dev[f"ids_{peer}"]
        mask = np.isin(ids, train) if study in PAN else ~np.isin(ids, evaluated)
        matrix = dev[f"prior_{peer}"][mask]
        finite = np.isfinite(matrix)
        use = finite.sum(0) >= 5
        eligible = len(matrix) >= 5 and use.sum() >= 2
        used = finite[:, use].any(1) if eligible else np.zeros(len(matrix), dtype=bool)
        effective = ids[mask][used]
        pair_counts = finite[:, use].astype(int).T @ finite[:, use]
        minimum = int(pair_counts[np.triu_indices(use.sum(), 1)].min()) if eligible else None
        overlap = aliases.compare(effective, evaluated)
        overlaps.append(dict(peer=peer, filtered_ids=mask.sum(), contribution_ids=len(effective),
                             eligible_peer=eligible, drugs_ge5=use.sum(),
                             min_pair_observations=minimum, **overlap))
        matrices.append(matrix)
    fallback = assay_prior(matrices, dev["y"].shape[1]) is None
    assert fallback == (not any(row["eligible_peer"] for row in overlaps))
    return overlaps, fallback


def audit_prior():
    aliases = AliasIndex()
    paths, summaries = [], []
    for task in TASKS:
        study, dev, _, query = source(task, query=True)
        train, evaluate = dev["groups"], query["groups"]
        outer, outer_fallback = prior_split(study, dev, train, evaluate, aliases)
        for split, rows, fallback in [("outer", outer, outer_fallback), *[
            (f"inner-{i}", *prior_split(study, dev, train[fit], train[val], aliases))
            for i, (fit, val) in enumerate(partitions(train, "h1v2-inner"))]]:
            paths.extend(dict(task=task, study=study, split=split, identity_fallback=fallback, **row) for row in rows)
        eligible = [r for r in outer if r["eligible_peer"]]
        for run in (("primary", "rho006") if study == "LICOB" else ("primary",)):
            frame = read_json(freeze_path(task, run))
            for name in (ANCHOR, DUAL):
                if name not in frame["configs"]:
                    continue
                cfg = frame["configs"][name]
                stage = cfg.get("stage", cfg if cfg["family"] == "A" and cfg["method"] == "eb" else {})
                summaries.append(dict(task=task, study=study, selection_run=run, modality=name, family=cfg["family"],
                                      selected_prior=stage.get("prior", "none"), alpha=stage.get("alpha", 0.),
                                      uses_selected_pan=stage.get("prior") == "pan" and stage.get("alpha", 0.) > 0,
                                      fixed_pan_eb_feature=cfg["family"] in ("B", "D"), fixed_feature_alpha=.25
                                      if cfg["family"] in ("B", "D") else 0.,
                                      eligible_peers=len(eligible), eligible_peer_names="|".join(r["peer"] for r in eligible),
                                      eligible_drugs_by_peer="|".join(f"{r['peer']}:{r['drugs_ge5']}" for r in eligible),
                                      min_pair_observations=min((r["min_pair_observations"] for r in eligible), default=None),
                                      identity_fallback=outer_fallback))
    assert len({(r["task"], r["split"]) for r in paths}) == 64
    return [write_table("H1V2_HCC_PRIOR_PATHWAY_AUDIT.tsv", summaries),
            write_table("H1V2_PRIOR_OVERLAP_AUDIT.tsv", paths)], dict(
                prior_splits=64, prior_peer_rows=len(paths), exact_overlap_rows=sum(r["exact_count"] > 0 for r in paths),
                biological_overlap_rows=sum(r["alias_count"] > 0 for r in paths))


def e2_scores(y, forecasts, seed):
    retrieval = Retrieval(y)
    oracle = np.sum(retrieval.truth_top * np.nan_to_num(y), axis=1) / 5
    p = {k: np.where(retrieval.mask, pred, np.nan) for k, pred in forecasts.items()}
    rows = {k: e2_score.row_summaries(y, pred, retrieval, oracle) for k, pred in p.items()}
    indices = np.vstack((np.arange(len(y)), np.random.default_rng(seed).integers(len(y), size=(DRAWS, len(y)))))
    vals = {k: [] for k in forecasts}
    for jj in np.array_split(indices, 1 + DRAWS // 40):
        yr = ranks(y[jj], 1)
        for k, pred in p.items():
            rho = mean_valid(correlations(yr, ranks(pred[jj], 1)), 1)
            sr = mean_valid(rows[k][jj], 1)
            vals[k].append(np.column_stack((sr[:, :2], rho, sr[:, 2:])))
    return {k: np.concatenate(parts) for k, parts in vals.items()}


def raw_packet(study):
    path = E2 / f"curves-{study.lower()}-a"
    files = read_json(path / "receipt.json")["files"]
    reg, curves = (pd.read_parquet(checked(path / filename, files[filename]))
                   for filename in ("registered.parquet", "curves.parquet"))
    return curves.merge(reg[[*raw.PAIR, "lineage"]], on=raw.PAIR, validate="many_to_one")


def e2_fold(job):
    task, digest, seed, mask_receipt = job
    root = E2 / "forecast-b"
    stamp = read_json(checked(root / task / "receipt.json", digest))
    scopes = e2_score.load_scopes(root, task, stamp)
    assert set(scopes) == {"primary"}, (task, scopes.keys())
    stored = scopes["primary"]
    index, q, group = (stored.pop(k) for k in ("index", "q", "group"))
    archive = prediction(task)
    positions = pd.Index(archive["group"]).get_indexer(group)
    assert (positions >= 0).all() and np.array_equal(index, archive["index"][positions])
    assert np.array_equal(q, archive["q"]) and len(set(group)) == len(group)
    original = supported_task(task, [D, D0, A, A0])
    y = original.y[positions]
    assert np.array_equal(group, original.group[positions]) and Retrieval(y).valid.all()
    mask = np.isfinite(y)
    assert mask_receipt["label_sha256"] == registry()[f"labels/{task}.npz"]
    assert mask_receipt["scopes"]["primary"] == dict(n=len(group), q=len(q), pairs=int(mask.sum()),
                                                   q8_mask_sha256=raw.axis_hash(mask.ravel()))
    forecasts = dict(stored)
    replay_error = {}
    for mode, key, key0 in (("AnchorOnly", A, A0), ("Dual", D, D0)):
        norm = np.max(np.abs(stored[f"{mode}/Published-anchor"] - archive[key][positions]))
        assert norm < 1e-11, (task, mode, norm)
        replay_error[f"{mode}_published"] = float(norm)
        forecasts[f"{mode}/K0"] = archive[key0][positions]
    manifest, pkg = read_package(freeze_path(task).parent)
    dual = pkg["models"][DUAL]
    selected = dual.order[:5]
    assert list(pkg["panel"][selected]) == stamp["k5_exact_parents"]["Dual"]
    old, original = packet(task)
    old.anchors = selected
    cfg = manifest["simple"]["configs"]["B2"]
    curves = raw_packet(stamp["study"])
    schedules = [key.split("/")[1] for key in stored if key.startswith("Dual/")]
    calibrated = {}
    for drug in pkg["panel"][selected]:
        ledger = stamp["a8_curve_support_audit"][drug]
        grid = ledger["dose_schedules_uM"]["Full-curve"]
        endpoints = raw.endpoint_table(curves[curves.compound_id.eq(drug) & curves.lineage.isin(group)],
                                       grid, stamp["primary_repeat_count"])
        for key in set(schedules) - {"Published-anchor"}:
            value = endpoints[key].reindex(group)
            if key == "Single-dose":
                value = raw.convert(value, ledger["single_to_full_fit_only"])
            value = raw.convert(value, ledger["native_calibration_fit_only"])
            calibrated.setdefault(key, []).append(value.to_numpy())
    for key, columns in calibrated.items():
        block = np.column_stack(columns)
        assert np.isfinite(block).all()
        pkt = np.broadcast_to(dual.ctx.mean[selected], (len(pkg["groups"]), 5)).copy()
        pkt[index] = block
        p = dual.predict(pkt, 5)[index][:, q]
        norm = np.max(np.abs(p - stored[f"Dual/{key}"]))
        assert norm < 1e-10, (task, key, norm)
        replay_error[key] = float(norm)
        forecasts[f"B2-Dual-order/{key}"] = old.predict(block, 5, cfg, rna_index=index)[:, q]
    cols = [manifest["a8"].index(drug) for drug in pkg["panel"][selected]]
    native = original["x"][positions][:, cols]
    forecasts["B2-Dual-order/Published-anchor"] = old.predict(native, 5, cfg, rna_index=index)[:, q]
    return stamp, dict(primary=dict(estimates=e2_scores(y, forecasts, seed), n=len(y), q=len(q),
                                    pairs=np.isfinite(y).sum())), replay_error


def audit_e2():
    gate_path = E2 / "e2_seal_a.json"
    gate = read_json(gate_path)
    plan = read_json(raw.CONTRACT)
    assert gate["contract_sha256"] == raw.sha256(raw.CONTRACT) and not gate["outer_q_outcomes_opened"]
    assert (plan["e2_seed"], plan["bootstrap_draws"]) == (765213, DRAWS)
    score_receipt = E2 / "e2-score-a/receipt.json"
    archive = read_json(score_receipt)
    results = dict(zip(e2_score.TASKS, parallel(e2_fold, [
        (t, gate["folds"][t], plan["e2_seed"] + i, archive["q8_label_masks"][t])
        for i, t in enumerate(e2_score.TASKS)])))
    reference_path = checked(E2 / "e2-score-a/E2_PAIRED_95CI.tsv", archive["files"]["E2_PAIRED_95CI.tsv"])
    reference = pd.read_csv(reference_path, sep="\t")
    official, added = [], []
    key = ["screen", "scope", "level", "model_condition", "reference", "metric"]
    for study in e2_score.SCREENS:
        items = [r for t, r in results.items() if t.startswith(study + "-")]
        for level, subset in [("study", items), *[(r[0]["task"], [r]) for r in items]]:
            original = [(s, {"primary": b["primary"] | {"estimates": {
                k: a for k, a in b["primary"]["estimates"].items()
                if not (k.endswith("/K0") or k.startswith("B2-Dual-order/"))}}}) for s, b, _ in subset]
            _, pairs, _ = e2_score.summary_rows(study, level, "primary", original, plan["minimum_held_lineages"])
            official.extend(pairs)
            if study == "GDSC2":
                # The signed archive had zero complete two-repeat held lines on the common K5 packet.
                assert set.intersection(*(set(x[1]) for x in original)) == {"primary"}
                _, impossible, _ = e2_score.summary_rows(study, level, "two_rep_subset", original,
                                                         plan["minimum_held_lineages"])
                assert all(r["status"] == "INFEASIBLE" and not r["lineages"] for r in impossible)
                official.extend(impossible)
            for mode in ("AnchorOnly", "Dual"):
                schedules = [*raw.CONDITIONS, raw.RAW_REP, "Published-anchor"]
                for schedule in schedules:
                    cand = f"{mode}/{schedule}"
                    refs = [f"{mode}/K0"] + ([f"B2-Dual-order/{schedule}"] if mode == "Dual" else [])
                    for comparator in refs:
                        folds = [d["primary"] for _, d, _ in subset
                                 if {cand, comparator} <= d["primary"]["estimates"].keys()]
                        diff = e2_score.fold_average([f["estimates"][cand] - f["estimates"][comparator]
                                                      for f in folds]) if folds else None
                        for j, metric in enumerate(e2_score.METRICS[:3]):
                            estimates = [np.nan] * 3 if diff is None else [diff[0, j], *quantiles(diff[1:, j])]
                            cost = [s["scopes"]["primary"]["well_cost"][mode].get(schedule) for s, _, _ in subset]
                            added.append(dict(screen=study, level=level, scope="primary", model_condition=cand,
                                              reference=comparator, metric=metric, delta=estimates[0], lo95=estimates[1],
                                              hi95=estimates[2], matched_folds=len(folds), required_folds=len(subset),
                                              lineages=sum(f["n"] for f in folds), observed_pairs=sum(f["pairs"] for f in folds),
                                              q=60, k_candidate=5, k_reference=0 if comparator.endswith("/K0") else 5,
                                              well_cost_records=str(cost), draws=DRAWS if folds else 0,
                                              status="ESTIMATED" if len(folds) == len(subset) else "INFEASIBLE"))
    assert len(official) == len(reference)
    err = replay(official, reference, key, VALUES, 1e-9)
    categorical = pd.DataFrame(official).merge(reference, on=key, suffixes=("", "_ref"), validate="one_to_one")
    assert all(categorical[x].eq(categorical[f"{x}_ref"]).all() for x in (
        "status", "lineages", "matched_folds", "required_folds", "bootstrap_nonmissing"))
    assert {r["screen"]: r["lineages"] for r in added if r["level"] == "study" and
            r["model_condition"] == "Dual/Full-curve"} == {"CTRPv2": 271, "GDSC2": 679}
    output = write_table("E2_RAW_VS_K0_PAIRED_95CI.tsv", added)
    inputs = [gate_path, raw.CONTRACT, reference_path, score_receipt]
    for t in results:
        inputs.extend((E2 / f"forecast-b/{t}/receipt.json", E2 / f"forecast-b/{t}/primary.npz"))
    for study in e2_score.SCREENS:
        inputs.extend(E2 / f"curves-{study.lower()}-a/{name}" for name in ("receipt.json", "registered.parquet", "curves.parquet"))
    return output, inputs, dict(e2_archived_paired_rows=len(official), e2_matched_query_masks=len(results), e2_archived_paired_max_abs=err,
                                e2_predictions_max_abs=max(max(errors.values()) for _, _, errors in results.values()))


def main():
    h1, checks = audit_h1()
    prior, prior_checks = audit_prior()
    e2, e2_inputs, e2_checks = audit_e2()
    inputs = [PAIRED, ABSOLUTE, STUDY / "receipt.json", *ID_SOURCES, Path(__file__),
              Path(__file__).with_name("v20_common.py"), Path(__file__).with_name("v20_prior_aliases.py"), *e2_inputs]
    for task in TASKS:
        inputs.extend(task_files(task))
        inputs.extend((V1 / f"freeze-v1/{task}/freeze.json", V1 / f"anchors-v1/{task}.npz"))
        if task.startswith("LICOB-"):
            inputs.append(freeze_path(task, "rho006"))
    result = receipt("v20_priority1_receipt.json", [*h1, *prior, e2], inputs,
                     **checks, **prior_checks, **e2_checks, new_model_fits=0)
    print(result["checks"], flush=True)


if __name__ == "__main__":
    main()
