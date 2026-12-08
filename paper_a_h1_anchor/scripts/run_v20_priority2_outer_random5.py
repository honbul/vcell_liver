"""Compare selected and fixed-seed random five-drug subsets of the frozen A8."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nextgen_h1_anchor.metrics import NAMES, Retrieval
from nextgen_h1_v2.data import build, drug_features, partitions, source, training_context, within_drug
from nextgen_h1_v2.kernels import KernelModel
from nextgen_h1_v2.predict import anchors_v1, old_receipts
from nextgen_h1_v2.search import extrapolate, key, seed_grid

from v20_common import (
    ABSOLUTE, ANCHOR, DRAWS, DUAL, H1, KEY_METRICS, PAN, PAN_TASKS, STUDY, V1, freeze_path,
    h1_score_tasks, prediction, quantiles, read_json, receipt, replay, parallel, supported_task,
    task_files, write_table,
)

SEEDS = tuple(range(2001, 2021))
STATES = {}


def prepare(task):
    study, dev, meta, held = source(task, query=True)
    original = anchors_v1(task, old_receipts()[0])
    frozen = read_json(freeze_path(task))
    a8 = pd.Index(dev["panel"]).get_indexer(frozen["a8"])
    q, index, groups = (original[k] for k in ("q", "index", "group"))
    arch = prediction(task)
    assert len(a8) == 8 and (a8 >= 0).all()
    assert np.array_equal(q, np.setdiff1d(np.arange(len(meta)), a8)) and len(q) == 60
    assert np.array_equal(held["groups"][index], groups)
    assert all(np.array_equal(original[k], arch[k]) for k in ("q", "index", "group"))
    assert read_json(V1 / f"freeze-v1/{task}/freeze.json")["anchors"] == frozen["a8"]
    drug = drug_features(meta)
    inner = []
    for fit, val in partitions(dev["groups"], "h1v2-inner"):
        ctx = training_context(study, dev, fit, val, drug, pca=False)
        good = np.isfinite(ctx.valid[:, a8]).all(1) & (np.isfinite(ctx.valid[:, q]).sum(1) >= 15)
        y = ctx.valid[good][:, q]
        assert len(y) and Retrieval(y).valid.all()
        inner.append((ctx, good, y, Retrieval(y)))
    outer = build(study, dev, np.ones(len(dev["groups"]), bool), held["x"], held["groups"], held["tissue"], drug, pca=False)
    measurements = np.full((len(held["groups"]), len(meta)), np.nan)
    measurements[np.ix_(index, a8)] = original["x"]
    return task, (inner, outer, q, index, a8, frozen["orders"], measurements, dev["panel"])


def train(job):
    task, mode, seed = job
    inner, outer, q, index, a8, orders, measurements, panel = STATES[task]
    selected = np.asarray(orders[mode][:5]) if seed == "selected" else np.random.default_rng(seed).choice(
        np.sort(a8), 5, replace=False)
    assert set(selected) <= set(a8)
    dual = mode == "dual"
    trials = {}

    def evaluate(cfg):
        if key(cfg) in trials:
            return
        rows = []
        for ctx, mask, y, retrieval in inner:
            result = KernelModel(ctx, selected, cfg, dual).predict(ctx.valid[:, selected], 5)[mask][:, q]
            rows.append((np.mean(retrieval(result)[:, 0]), within_drug(y, result)))
        ndcg, rho = np.mean(rows, axis=0)
        trials[key(cfg)] = (ndcg + .06 * rho, ndcg, rho, cfg)

    for config in seed_grid("A", dual):
        evaluate(config)
    for _ in range(3):
        best = max(trials.values(), key=lambda trial: trial[:2])
        expanded, _ = extrapolate(best[3], [entry[3] for entry in trials.values()], dual)
        before = len(trials)
        for config in expanded:
            evaluate(config)
        if len(trials) == before:
            break
    objective, ndcg, rho, config = max(trials.values(), key=lambda trial: trial[:2])
    p = KernelModel(outer, selected, config, dual).predict(measurements[:, selected], 5)[index][:, q]
    assert np.isfinite(p).all()
    row = dict(task=task, modality=mode, seed=seed, anchors="|".join(panel[selected]), configs_tested=len(trials),
               inner_utility=objective, inner_ndcg=ndcg, inner_rho=rho,
               inner_sample_counts="|".join(str(len(y)) for _, _, y, _ in inner),
               config=json.dumps(config, sort_keys=True))
    return row, p


def main():
    STATES.update(parallel(prepare, PAN_TASKS))
    jobs = [(task, mode, seed) for task in PAN_TASKS for mode in ("anchor", "dual")
            for seed in ("selected", *SEEDS)]
    fits = parallel(train, jobs)
    print(f"Completed {len(fits)} matched Family A policy fits and tuning runs", flush=True)
    models = ("Family-A/5", f"{DUAL}/5", f"{ANCHOR}/5")
    tasks = {t: supported_task(t, models) for t in PAN_TASKS}
    for row, p in fits:
        tasks[row["task"]].p[f'{row["modality"]}/{row["seed"]}'] = p
    axes, groups = h1_score_tasks(list(tasks.values()))
    rows, seed_rows, replay_rows = [], [], []
    for study, estimates in axes.items():
        n = len(set(np.concatenate([t.group for t in groups[study]])))
        pairs = sum(np.isfinite(t.y).sum() for t in groups[study])
        for j, metric in enumerate(NAMES):
            if metric not in KEY_METRICS:
                continue
            for arm in models:
                val = estimates[arm][:, j]
                replay_rows.append(dict(study=study, arm=arm.split("/")[0], metric=metric,
                                        value=val[0], lo95=quantiles(val[1:])[0], hi95=quantiles(val[1:])[1]))
            for mode in ("anchor", "dual"):
                selected = estimates[f"{mode}/selected"][:, j]
                random = np.stack([estimates[f"{mode}/{seed}"][:, j] for seed in SEEDS])
                diff = selected - random.mean(0)
                between = random[:, 0]
                base = dict(study=study, modality=mode, metric=metric, selected5=selected[0],
                            independent_groups=n, observed_pairs=pairs, q=60, k=5, draws=DRAWS)
                lo, hi = quantiles(diff[1:])
                rows.append(dict(**base, random5_mean=between.mean(), random5_seed_sd=between.std(ddof=1),
                                 random5_seed_min=between.min(), random5_seed_max=between.max(),
                                 selected_beats_seed=int((selected[0] > between).sum()),
                                 seeds=len(SEEDS), delta=diff[0], lo95=lo, hi95=hi))
                for seed, values in zip(SEEDS, random):
                    d = selected - values
                    lo, hi = quantiles(d[1:])
                    seed_rows.append(dict(**base, seed=seed, random5=values[0], delta=d[0], lo95=lo, hi95=hi))
    assert len(rows) == 4 * 2 * 4 and len(seed_rows) == len(rows) * 20
    ref = pd.read_csv(ABSOLUTE, sep="\t").query("panel == 'Q8' and k == 5")
    error = replay(replay_rows, ref, ["study", "arm", "metric"], ["value", "lo95", "hi95"], 1e-9)
    outputs = [
        write_table("H1V2_OUTER_RANDOM5_VS_SELECTED5_SUMMARY.tsv", rows),
        write_table("H1V2_OUTER_RANDOM5_BY_SEED.tsv", seed_rows),
        write_table("H1V2_OUTER_RANDOM5_FIT_LEDGER.tsv", [row for row, _ in fits]),
    ]
    inputs = [ABSOLUTE, STUDY / "receipt.json", Path(__file__), Path(__file__).with_name("v20_common.py"),
              *(p for task in PAN_TASKS for p in task_files(task)),
              *(V1 / f"anchors-v1/{task}.npz" for task in PAN_TASKS)]
    result = receipt("v20_priority2_receipt.json", outputs, inputs, archived_metrics_max_abs=error,
                     folds=len(PAN_TASKS), refit_policies=len(fits), seeds=SEEDS,
                     same_inner_masks="all 8 A8 complete, at least 15 observed Q8",
                     search="Family A seed grid and up to 3 boundary rounds with identical eligible samples; inner objective NDCG@5 + 0.06 rho",
                     bootstrap="H1 joint lineage by fold, equal screen macro")
    print(result["checks"], flush=True)


if __name__ == "__main__":
    main()
