"""Shared read-only archive access and scoring for Paper A v20 post-hoc analyses."""
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from nextgen_h1_anchor.metrics import NAMES, Retrieval, mean_valid
from nextgen_h1_anchor.score import DRAWS, Task, bootstrap, quantiles
from nextgen_h1_v2 import score as h1_score
from nextgen_h1_v2.data import BASE, PAN, ROOT as H1, STUDY, TASKS, V1
from nextgen_h1_v2.freeze import ANCHOR, DUAL
from vc_build.io import sha256
from vc_build.v0plus_score import correlations

PROJECT = Path(__file__).resolve().parents[1]
TABLES = PROJECT / "tables"
E2 = BASE / "followup_20261124/h1_e2"
RHO006 = BASE / "paper_a_h1_posthoc/licob_rho006_exact_r1a"
PAIRED = H1 / "score-a/H1V2_PAIRED_95CI.tsv"
ABSOLUTE = H1 / "score-a/H1V2_METRICS.tsv"
KEY_METRICS = ("ndcg_at_5", "within_drug_spearman", "interaction_spearman", "precision_at_5")
PAN_TASKS = TASKS[:9]
RNA_TASKS = TASKS[:15]


def read_json(path):
    return json.loads(path.read_text())


def checked(path, expected):
    assert sha256(path) == expected, path
    return path


def npz(path):
    with np.load(path, allow_pickle=False) as stored:
        return dict(stored)


@cache
def registry():
    return read_json(STUDY / "receipt.json")["files"]


def study_file(relative):
    return checked(STUDY / relative, registry()[relative])


def prediction(task, run="primary"):
    root = H1 if run == "primary" else RHO006
    directory = root / ("primary-a" if run == "primary" else "primary")
    path = directory / f"{task}.json"
    if run == "primary":
        checked(path, read_json(H1 / "prediction_receipt.json")["prediction_receipts"][task])
    stamp = read_json(path)
    assert not stamp["outer_labels_opened"] and stamp["task"] == task, path
    return npz(checked(directory / f"{task}.npz", stamp["sha256"]))


def freeze_path(task, run="primary"):
    root = H1 if run == "primary" else RHO006
    path = root / ("frozen-a" if run == "primary" else "frozen") / task / "freeze.json"
    checked(path, read_json(root / "frozen_receipt.json")["packages"][task])
    return path


def supported_task(task, kept=None, *, predictions=None):
    study, fold = task.rsplit("-", 1)
    p = prediction(task) if predictions is None else predictions.copy()
    index, q, group = (p.pop(key) for key in ("index", "q", "group"))
    labels = npz(study_file(f"labels/{task}.npz"))
    query = npz(study_file(f"{study}/{fold}-query.npz"))
    meta = pd.read_csv(study_file(f"{study}/chemistry.tsv"), sep="\t", index_col=0).fillna("")
    assert np.array_equal(group, labels["groups"][index]) and len(set(group)) == len(group)
    assert np.array_equal(labels["panel"][q], meta.index[q])
    y = labels["y"][np.ix_(index, q)]
    arms = p if kept is None else {name: p[name] for name in kept}
    assert all(a.shape == y.shape and np.isfinite(a).all() for a in arms.values())
    assert (np.isfinite(y).sum(1) >= 15).all()
    return Task(task, y, arms, group, query["tissue"][index], meta.iloc[q])


def parallel(function, items):
    items = list(items)
    workers = min(len(items), int(os.getenv("V20_CPUS", "80")))
    if workers == 1:
        return list(map(function, items))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


def ranks(values, axis):
    """Average tied ranks along one axis while leaving missing entries missing."""
    x = np.moveaxis(values, axis, -1)
    order = np.argsort(x, axis=-1)
    sorted_x = np.take_along_axis(x, order, axis=-1)
    n = x.shape[-1]
    positions = np.arange(n)
    boundary = sorted_x[..., 1:] != sorted_x[..., :-1]
    start = np.zeros(x.shape, dtype=np.int32)
    start[..., 1:] = np.where(boundary, positions[1:], 0)
    np.maximum.accumulate(start, axis=-1, out=start)
    stop = np.full(x.shape, n - 1, dtype=np.int32)
    stop[..., :-1] = np.where(boundary, positions[:-1], n - 1)
    stop = np.minimum.accumulate(stop[..., ::-1], axis=-1)[..., ::-1]
    result = np.empty(x.shape, dtype=float)
    np.put_along_axis(result, order, (1. + (start + stop) / 2.), axis=-1)
    result[np.isnan(x)] = np.nan
    return np.moveaxis(result, -1, axis)


def h1_fit(task):
    h1_score.ranks = ranks
    name, metrics, _, counts = h1_score.fit_metrics(task)
    return name, (metrics, {}, counts)


def h1_score_tasks(tasks):
    bootstrap(tasks)
    scored = dict(parallel(h1_fit, tasks))
    return h1_score.study_axes(tasks, scored)


def metric_scores(y, predictions, indices):
    """Only retrieval and per-drug ranks, on caller-supplied matched bootstrap draws."""
    retrieval = Retrieval(y)
    pad = lambda a: np.vstack((a, np.full((1, a.shape[1]), np.nan)))
    truth = pad(y)
    masks = np.isfinite(y)
    row = {key: pad(retrieval(pred)) for key, pred in predictions.items()}
    forecasts = {key: pad(np.where(masks, pred, np.nan)) for key, pred in predictions.items()}
    values = {key: [] for key in forecasts}
    for draw in np.array_split(indices, 1 + len(indices) // 30):
        truth_ranks = ranks(truth[draw], 1)
        for key, pred in forecasts.items():
            rho = mean_valid(correlations(truth_ranks, ranks(pred[draw], 1)), 1)
            values[key].append(np.column_stack((mean_valid(row[key][draw], 1), rho)))
    return {key: np.concatenate(blocks) for key, blocks in values.items()}


def contrasts(values, roster, arms, metrics=NAMES, **extra):
    rows = []
    n = len(np.unique(np.concatenate([t.group for t in roster])))
    n_response = sum(np.isfinite(t.y).sum() for t in roster)
    for a, b in arms:
        for i, metric in enumerate(metrics):
            delta = values[a][:, i] - values[b][:, i]
            lo, hi = quantiles(delta[1:])
            rows.append(dict(candidate=a, comparator=b, metric=metric, delta=delta[0], lo95=lo,
                             hi95=hi, candidate_value=values[a][0, i], reference_value=values[b][0, i],
                             draws=DRAWS, independent_groups=n, observed_pairs=n_response,
                             min_q=min(t.y.shape[1] for t in roster), max_q=max(t.y.shape[1] for t in roster),
                             **extra))
    return rows


def replay(rows, archive, keys, fields, tolerance):
    left = pd.DataFrame(rows)
    assert len(left) and not left.duplicated(keys).any()
    aligned = left.merge(archive, on=keys, how="left", suffixes=("", "_ref"), validate="one_to_one", indicator=True)
    assert aligned["_merge"].eq("both").all(), aligned.loc[aligned["_merge"] != "both", keys]
    a = aligned[fields].to_numpy(float)
    b = aligned[[f"{key}_ref" for key in fields]].to_numpy(float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    error = np.nanmax(np.abs(a - b), initial=0.)
    assert error < tolerance, error
    return float(error)


def write_table(name, rows):
    TABLES.mkdir(exist_ok=True)
    path = TABLES / name
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, float_format="%.12g")
    return path


def receipt(name, outputs, inputs, **checks):
    paths = sorted(set(map(Path, inputs)))
    record = dict(post_hoc=True, draws=DRAWS, checks=checks,
                  inputs={str(path): sha256(path) for path in paths},
                  outputs={path.name: sha256(path) for path in outputs})
    (TABLES / name).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def task_files(task, run="primary"):
    study, fold = task.rsplit("-", 1)
    path = freeze_path(task, run)
    return (path, path.with_name("package.pkl"),
            (H1 / "primary-a" if run == "primary" else RHO006 / "primary") / f"{task}.npz",
            *(STUDY / x for x in (f"{study}/{fold}-develop.npz", f"{study}/{fold}-query.npz",
                                  f"labels/{task}.npz", f"{study}/chemistry.tsv")))
