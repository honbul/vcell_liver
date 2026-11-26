"""Isolated audit outputs and lock verification."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from vc_build.io import publish_json, sha256

ROOT = Path(os.environ["REBUTTAL_ROOT"])
BASE = ROOT.parents[1]
EXP01 = ROOT / "exp01_e3_hier_mtk"
EXP02 = ROOT / "exp02_held68_native"
EXP03 = ROOT / "exp03_crossscreen_symmetry_and_nested"
EXP04 = ROOT / "exp04_h3v2_parts_fix"

MODEL_NAMES = {
    "C1": "ChemTarget", "C2": "Avail-Mask", "C3": "Perm-LINCS",
    "Cchem-int": "ChemTarget+Int", "H2-v1": "Pooled-Base", "H2-v2": "Pooled-Tuned",
    "H2-LOSO-Full": "LOSO-Pooled", "P1-Minimax": "Minimax-Base", "P3A-ScreenDebiased": "Screen-Std",
    "H2-v3-Combined": "Hier-MTK", "P3B-Shared": "Hier-MTK (Shared)",
    "P3B-InScreen": "Hier-MTK (Known)", "H2 held": "Split Kernel",
    "Champion": "Selected Nonlinear", "drug_mean": "Drug mean",
}


def table(path, rows):
    frame = pd.DataFrame(rows).copy()
    for field in ("model", "baseline", "arm"):
        if field in frame and field + "_paper" not in frame:
            frame[field + "_paper"] = frame[field].map(lambda model: MODEL_NAMES.get(model, model))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as out:
        frame.to_csv(out, sep="\t", index=False, na_rep="NA", float_format="%.17g")
    Path(out.name).replace(path)
    path.chmod(0o644)
    return sha256(path)


def job():
    return {"id": os.environ["SLURM_JOB_ID"], "partition": os.environ["SLURM_JOB_PARTITION"],
            "node": os.environ.get("SLURMD_NODENAME"),
            "array_id": os.environ.get("SLURM_ARRAY_JOB_ID"), "task": os.environ.get("SLURM_ARRAY_TASK_ID")}


def receipt(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    publish_json(path, {"slurm": job(), **fields})


def ci_category(low, high):
    return np.where(low > 0, "positive", np.where(high < 0, "negative", "crosses_zero"))
