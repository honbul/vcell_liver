"""Training-only ridge sensitivity for the original separable RNA-only baseline."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nextgen_h1_anchor.cli import bundle as v1_package
from nextgen_h1_anchor.metrics import NAMES, Retrieval
from nextgen_h1_anchor.models import chemistry, rna_kernel
from nextgen_h1_v2.data import partitions, source, within_drug
from vc_build.structured_kernel import solve_residuals

from v20_common import (
    ANCHOR, DUAL, KEY_METRICS, PAIRED, RHO006, RNA_TASKS, STUDY, V1, contrasts, h1_score_tasks,
    parallel, prediction, receipt, replay, supported_task, task_files, write_table,
)

GRID = (.25, .5, 1., 2., 4., 8., 16., 32., 64.)
D, A, D0 = f"{DUAL}/5", f"{ANCHOR}/5", f"{DUAL}/0"
FIXED, TUNED = "B1/5", "B1-tuned/0"


def training_forecasts(y, ck, cq, chem, ridge):
    mean = np.nanmean(y, axis=0)
    available = np.isfinite(y)
    tensors = [torch.as_tensor(x, dtype=torch.float64) for x in (ck, chem, available, np.where(available, y - mean, 0.))]
    coefficient, _, _ = solve_residuals(*tensors, ridge)
    return mean + cq @ coefficient.numpy() @ chem


def work(task):
    study, dev, meta, held = source(task, query=True)
    chem, _ = chemistry(meta)
    arch = prediction(task)
    q, index = arch["q"], arch["index"]
    a8 = np.setdiff1d(np.arange(len(meta)), q)
    assert np.array_equal(held["groups"][index], arch["group"]) and len(a8) == 8
    trials = []
    for i, (fit, val) in enumerate(partitions(dev["groups"], "h1v2-inner")):
        y_train, y_val = dev["y"][fit], dev["y"][val]
        ck, cq = rna_kernel(dev["x"][fit], dev["x"][val])
        good = np.isfinite(y_val[:, a8]).all(1) & (np.isfinite(y_val[:, q]).sum(1) >= 15)
        y = y_val[good][:, q]
        retrieval = Retrieval(y)
        assert retrieval.valid.all()
        for ridge in GRID:
            p = training_forecasts(y_train, ck, cq, chem, ridge)[good][:, q]
            trials.append(dict(task=task, inner_fold=i, inner_n=len(y), ridge=ridge,
                               ndcg=np.mean(retrieval(p)[:, 0]), rho=within_drug(y, p)))
    means = pd.DataFrame(trials).groupby("ridge")[["ndcg", "rho"]].mean()
    # The fixed B1 archive came from the original v1 path. Its serialized kernel
    # is the exact float32 geometry used at fit time, including BLAS rounding.
    _, old = v1_package(V1 / f"freeze-v1/{task}")
    assert np.array_equal(old.y, dev["y"], equal_nan=True)
    ck, cq = old.rna_gram, old.rna_cross
    assert ck.shape == (len(dev["y"]), len(dev["y"])) and cq.shape == (len(held["groups"]), len(dev["y"]))
    fixed = training_forecasts(dev["y"], ck, cq, chem, 4.)[index][:, q]
    error = float(np.max(np.abs(fixed - arch[FIXED])))
    assert error < 1e-6, (task, error)
    t = supported_task(task, [D, D0, A, FIXED], predictions=arch)
    ledger = []
    for weight in ((.12, .06) if study == "LICOB" else (.06,)):
        scores = means.assign(utility=means.ndcg + weight * means.rho)
        ranked = scores.sort_values(["utility", "ndcg"], ascending=False, kind="stable")
        winner = float(ranked.index[0])
        planned = arch[FIXED] if winner == 4. else training_forecasts(dev["y"], ck, cq, chem, winner)[index][:, q]
        sensitivity = study == "LICOB" and weight == .06
        t.p["B1-tuned-rho006/0" if sensitivity else TUNED] = planned
        if sensitivity:
            archived = prediction(task, "rho006")
            assert all(np.array_equal(arch[k], archived[k]) for k in ("group", "q", "index"))
            assert max(np.max(np.abs(arch[k] - archived[k])) for k in (FIXED, A)) < 1e-11
            t.p["Dual-rho006/5"], t.p["Dual-rho006/0"] = archived[D], archived[D0]
        assert np.isfinite(planned).all()
        ledger.append(dict(study=study, task=task, selection_weight=weight, selected_ridge=winner,
                           n=len(index), q=len(q), fixed_prediction_max_abs=error,
                           inner_utility=ranked.iloc[0].utility, inner_ndcg=ranked.iloc[0].ndcg,
                           inner_rho=ranked.iloc[0].rho))
    print(task, [(r["selection_weight"], r["selected_ridge"]) for r in ledger], error, flush=True)
    return t, ledger, trials


def main():
    outcomes = parallel(work, RNA_TASKS)
    axes, groups = h1_score_tasks([t for t, _, _ in outcomes])
    rows = []
    for study, val in axes.items():
        arms = [(TUNED, FIXED), (D, FIXED), (D, TUNED), (D0, TUNED), (A, TUNED), (D, D0), (D, A)]
        if study == "LICOB":
            alt = "B1-tuned-rho006/0"
            arms.extend(((alt, FIXED), ("Dual-rho006/5", alt), ("Dual-rho006/0", alt), (A, alt),
                         ("Dual-rho006/5", FIXED), ("Dual-rho006/5", "Dual-rho006/0"), ("Dual-rho006/5", A)))
        rows.extend(r for r in contrasts(val, groups[study], arms, study=study,
                                         bootstrap="H1 joint lineage by fold") if r["metric"] in KEY_METRICS)
    archive = pd.read_csv(PAIRED, sep="\t").query("panel == 'Q8' and k == 5")
    error = replay([r for r in rows if r["candidate"] == D and r["comparator"] in {FIXED, D0, A}], archive,
                   ["study", "candidate", "comparator", "metric"], ["delta", "lo95", "hi95"], 1e-9)
    ledger = [r for _, ls, _ in outcomes for r in ls]
    outputs = [write_table("H1V2_TUNED_B1_PAIRED_95CI.tsv", rows),
               write_table("H1V2_TUNED_B1_FOLD_LAMBDAS.tsv", ledger),
               write_table("H1V2_TUNED_B1_INNER_GRID.tsv", [r for _, _, trials in outcomes for r in trials])]
    inputs = [PAIRED, STUDY / "receipt.json", Path(__file__), Path(__file__).with_name("v20_common.py"),
              *(p for t in RNA_TASKS for p in task_files(t)),
              *(V1 / f"freeze-v1/{t}/{name}" for t in RNA_TASKS for name in ("model.npz", "freeze.json")),
              *(RHO006 / f"primary/{t}.npz" for t in RNA_TASKS if t.startswith("LICOB-"))]
    result = receipt("v20_priority3_receipt.json", outputs, inputs, lambda_grid=GRID, folds=len(RNA_TASKS),
                     fixed4_max_abs=max(r["fixed_prediction_max_abs"] for r in ledger),
                     archived_paired_max_abs=error, inner_sample_rule="all 8 A8 and >=15 Q8 outcomes observed",
                     outer_kernel="signed v1 B1 serialized RNA Gram and held cross-kernel; frozen B1 reused if 4.0 wins")
    print(result["checks"], flush=True)


if __name__ == "__main__":
    main()
