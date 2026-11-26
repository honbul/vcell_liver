"""Machine replay of the protected original E3 baselines before new fits."""
import json

import numpy as np
import pandas as pd

from shared import BASE, EXP01, receipt, sha256
from h3_closing_inputs import compare
from followup_h2.score import e3_score


def main():
    root = BASE / "followup_20261124/h2_e1e3"
    original = root / "e3-score"
    authority = original / "score_receipt.json"
    lock = json.loads(authority.read_text())
    assert lock["score_passes"] == 1
    attempt = EXP01 / "replay" / __import__("os").environ["SLURM_JOB_ID"]
    e3_score(root, attempt)
    specs = {
        "E3_METRICS.tsv": (["cohort", "support", "mode", "reference", "arm", "metric", "screen", "fold"], ["value"]),
        "E3_PAIRED_95CI.tsv": (["cohort", "support", "mode", "reference", "context", "contrast", "metric", "resampling", "screen", "fold"], ["delta", "lo95", "hi95"]),
    }
    comparisons = {}
    for name, (keys, values) in specs.items():
        frame = pd.read_csv(attempt / name, sep="\t", float_precision="round_trip")
        keys = [k for k in keys if k in frame]
        values = [v for v in values if v in frame]
        comparisons[name] = compare(frame, original / name, keys, values, lock["scoring_files"][name])
    maximum = max(v["max_abs_diff"] for v in comparisons.values())
    assert maximum == 0.0, comparisons
    receipt(EXP01 / "e3_baseline_replay_receipt.json", {
        "status": "PASS", "max_abs_diff": maximum, "comparisons": comparisons,
        "archived_sha256": lock["scoring_files"] | {"score_receipt.json": sha256(authority)},
        "replay_dir": str(attempt), "replay_sha256": {name: sha256(attempt / name) for name in specs},
    })


if __name__ == "__main__":
    main()
