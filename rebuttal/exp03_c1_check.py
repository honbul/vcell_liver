"""Verify CrossScreen C1 forward parity with the archived numeric stack."""
import os
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from shared import EXP03, receipt
from h3_closing_inputs import E5, E5_SCORE, INPUTS, read, pin
from h3_closing_native import load_e5
from followup_h2_e4.data import cpu_threads, internal_only, registry
from exp03_fit import chem_parts, input_role, split_lock


if __name__ == "__main__":
    internal_only()
    cpu_threads()
    fold = int(os.environ["SLURM_ARRAY_TASK_ID"])
    split, _ = split_lock()
    score = read(E5 / "score/score_receipt.json", E5_SCORE)
    old = load_e5(fold, score)
    engine, query, trace = input_role(split, fold, f"T1/{fold}/outer", registry(), inner=False)
    assert query.equals(old[query.columns])
    rc, ci, err = chem_parts(engine)
    replay = engine.extract_rows(engine._c1)
    delta = replay.astype(float) - old.C1.to_numpy(dtype=float)
    metrics = {"status": "PASS" if np.abs(delta).max() < 1e-6 else "PARITY_FAIL", "fit": trace,
        "C1_max_abs_diff": float(np.abs(delta).max()), "C1_mean_abs_diff": float(np.abs(delta).mean()),
        "parts_reconstruction_error": err, "software": {m.__name__: m.__version__ for m in (np, pd, sklearn, scipy, torch)},
        "python": sys.executable, "outer_query_outcomes_loaded": 0, "external_cohort_access": 0}
    print(metrics, flush=True)
    receipt(EXP03 / "c1_forward_probe" / os.environ["SLURM_ARRAY_JOB_ID"] / f"{fold}.json",
            metrics | {"input_sha256": INPUTS})
