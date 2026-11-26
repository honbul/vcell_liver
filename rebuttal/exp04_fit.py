"""Run exactly the preregistered inner trials or the locked final seeds on an A40."""
import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shared import EXP04, receipt
from h3_closing_inputs import H3, INPUTS, META, read, pin
from h3v2.atlas import read as read_atlas
from h3v2.data import AS_COLUMNS, ASSETS, read_data, register, store, table_hash
from h3v2.final_fit import final_output, fixed_kernel
from h3v2.fit import run_fit
from h3v2.grid import SEEDS, identify
from h3v2.kernel import read_bank
from h3v2.quality import quality, utility
from h3v2.selection import receipt as archived_receipt

from exp04_plan import PLAN, UNIT

SELECTION = EXP04 / "parts_fix_selection_receipt.json"


class FrozenSchema(pickle.Unpickler):
    """Read the archived NumPy 2 schema with the commissioned NumPy 1 runtime."""

    def find_class(self, module, name):
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) == 1:
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)



def checked_atlas(split, role, fit, query):
    folder = H3 / "features" / split / role
    expected = read(folder / "receipt.json")
    pin(folder / "atlas.npz", expected["atlas_sha256"])
    pin(folder / "schema.pkl", expected["schema_sha256"])
    assert not expected["held_endpoint_values_used"]
    atlas, info = read_atlas(folder, fit, query)
    with (folder / "schema.pkl").open("rb") as f:
        return atlas, info, FrozenSchema(f).load()


def split_data(split, role, manifest):
    source = H3 / "splits" / split / f"{role}.parquet"
    lock = manifest["split_support"][split]
    pin(source, lock[role + "_sha256"])
    frame = read_data(split, role)
    assert table_hash(frame) == lock[role + "_id_sha256"]
    return frame


def kernel_inputs(split, parts):
    root = H3 / "kernels" / split
    lock = read(root / "receipt.json")
    assert not lock["outer_query_outcomes_loaded"]
    for part in parts:
        pin(root / f"{part}.parquet", lock["parts"][part]["file_sha256"])


def provenance(plan):
    assert torch.cuda.is_available() and "A40" in torch.cuda.get_device_name(0)
    assert Path(plan["code"]).resolve() == Path(__file__).resolve().parents[1]
    unit = read(UNIT, plan["unit_sha256"])
    assert unit["status"] == "PASS"
    for path, digest in unit["input_sha256"].items():
        if path.startswith(str(Path(plan["code"]) / "src")):
            pin(path, digest)
    manifests = H3 / "splits/manifest.json"
    manifest = read(manifests, plan["input_sha256"][str(manifests)])
    features = read(ASSETS / "data_receipt.json")
    pin(ASSETS / "folds.parquet", features["files"]["folds.parquet"])
    return manifest


def show(*task):
    def progress(value):
        print(*task, {k: value[k] for k in ("iteration", "utility", "seconds") if k in value}, flush=True)
    return progress


def evidence(plan, meta):
    return {"outer_query_outcomes_loaded": 0, "external_cohort_access": 0,
            "trial_plan_sha256": pin(PLAN), "unit_sha256": plan["unit_sha256"],
            "atlas_sha256": meta["atlas_sha256"], "model_input_sha256": meta["model_input_sha256"],
            "schema_sha256": meta["schema_sha256"], "input_sha256": INPUTS,
            "torch_version": torch.__version__, "device": torch.cuda.get_device_name(0)}


def do_inner(index, plan, manifest):
    point, inner = plan["parts"][index // 3], index % 3
    stage, split, family, config, identity = (point[k] for k in ("stage", "split", "family", "config", "id"))
    assert config["parts"] and identify(config) == identity
    target = EXP04 / "inner_repaired" / stage / split / f"inner-{inner}" / family / identity
    if (target / "receipt.json").exists():
        old = read(target / "receipt.json")
        assert old["trial_plan_sha256"] == pin(PLAN) and old["config_id"] == identity
        pin(target / "predictions.parquet", old["forecast_sha256"])
        pin(target / "curves.parquet", old["curve_sha256"])
        return
    archived = archived_receipt(stage, split, family, config, inner)
    assert archived["receipt_sha256"] == point["receipt_sha256"][inner]
    pin(H3 / "fits" / stage / split / f"inner-{inner}" / family / identity / "receipt.json",
        archived["receipt_sha256"])
    all_rows = split_data(split, "fit", manifest)
    registry = register()
    # The published inner predictions carry the registered validation roster.
    # Reconstruct that exact partition and keep the atlas's original source-row order.
    archive_panel = H3 / "fits" / stage / split / f"inner-{inner}" / family / identity / "predictions.parquet"
    pin(archive_panel, archived["forecast_sha256"])
    wanted = pd.read_parquet(archive_panel, columns=["row_id"]).row_id
    assert wanted.is_unique
    take = all_rows.row_id.isin(wanted)
    train, validation = all_rows.loc[~take], all_rows.loc[take]
    np.testing.assert_array_equal(validation.row_id, wanted)
    assert len(train) + len(validation) == len(all_rows)
    assert not set(train.row_id) & set(validation.row_id)
    atlas, meta, schema = checked_atlas(split, f"inner-{inner}", train, validation)
    assert [meta[k] for k in ("atlas_sha256", "model_input_sha256")] == [
        archived[k] for k in ("atlas_sha256", "model_input_sha256")]
    x, y = None, None
    if family == "hybrid":
        other = [i for i in range(3) if i != inner]
        kernel_inputs(split, [*(f"two-{i}" for i in range(3)), *(f"one-{i}" for i in other)])
        chunks = {i: read_bank(split, f"two-{i}") for i in range(3)}
        assert set(chunks[inner].index) == set(validation.row_id)
        assert set(chunks[other[0]].index) | set(chunks[other[1]].index) == set(train.row_id)
        assembled = pd.concat([read_bank(split, f"one-{a}").loc[chunks[b].index]
                               for a, b in (other, other[::-1])], verify_integrity=True)
        x = assembled.loc[train.row_id, "H2"].to_numpy(np.float32)
        y = chunks[inner].loc[validation.row_id, "H2"].to_numpy(np.float32)
    pred, _, curve, training = run_fit(config, atlas, schema, train, validation, registry, SEEDS[0],
                                       base_fit=x, base_valid=y, progress=show(split, family, identity, inner))
    assert np.isfinite(pred).all()
    score = quality(validation, pred, registry)
    with final_output(target) as folder:
        store(pd.DataFrame(curve), folder / "curves.parquet")
        store(validation[["row_id"]].assign(predicted=pred), folder / "predictions.parquet")
        receipt(folder / "receipt.json", evidence(plan, meta) | {
            "stage": stage, "split": split, "family": family, "config": config, "config_id": identity,
            "inner": inner, "tier": point["tier"], "seed": SEEDS[0], "archived_receipt_sha256": archived["receipt_sha256"],
            "training": training, "score": score, "utility": utility(score),
            "curve_sha256": pin(folder / "curves.parquet"), "forecast_sha256": pin(folder / "predictions.parquet")})


def do_final(index, plan, manifest):
    lock = read(SELECTION)
    assert lock["trial_plan_sha256"] == pin(PLAN)
    task = lock["final_tasks"][index]
    split, family, seed = (task[k] for k in ("split", "family", "seed"))
    point = lock["splits"][split]["families"][family]
    config = point["config"]
    assert identify(config) == point["id"]
    target = EXP04 / "final_repaired" / split / family / str(seed)
    if (target / "receipt.json").exists():
        old = read(target / "receipt.json")
        assert old["selection_sha256"] == pin(SELECTION) and old["seed"] == seed
        for file, field in (("forecast.parquet", "forecast_sha256"), ("state.pkl", "checkpoint_sha256"),
                            ("curves.parquet", "curve_sha256")):
            pin(target / file, old[field])
        return
    fit, query = (split_data(split, role, manifest) for role in ("fit", "query"))
    assert not set(query.columns) & set(AS_COLUMNS)
    assert not set(fit.row_id) & set(query.row_id)
    atlas, meta, schema = checked_atlas(split, "outer", fit, query)
    archived = read(H3 / "final" / split / family / str(seed) / "receipt.json")
    assert [meta[k] for k in ("atlas_sha256", "model_input_sha256")] == [
        archived[k] for k in ("atlas_sha256", "model_input_sha256")]
    x = y = kernel_stamp = None
    if family == "hybrid":
        kernel_inputs(split, [*(f"two-{i}" for i in range(3)), "outer"])
        x, y, kernel_stamp = fixed_kernel(split, fit, query)
    budget = point["selected_branch_budgets"] or point["selected_budget"]
    pred, state, curve, training = run_fit(config, atlas, schema, fit, query, register(), seed, base_fit=x,
                                           base_valid=y, fixed=budget, progress=show(split, family, seed))
    assert len(pred) == len(query) and np.isfinite(pred).all()
    with final_output(target) as folder:
        store(query[META].assign(predicted=pred), folder / "forecast.parquet")
        store(pd.DataFrame(curve), folder / "curves.parquet")
        with (folder / "state.pkl").open("xb") as f:
            pickle.dump({"model": state, "config": config, "seed": seed, "scale": float(atlas["scale"]),
                         "model_input_sha256": meta["model_input_sha256"], "kernel_base_sha256": kernel_stamp}, f, protocol=5)
        receipt(folder / "receipt.json", evidence(plan, meta) | {
            "selection_sha256": pin(SELECTION), "split": split, "family": family, "seed": seed,
            "training": training, "operating_point": point["id"], "selected_budget": budget,
            "query_id_sha256": table_hash(query), "query_rows": len(query), "kernel_base_sha256": kernel_stamp,
            "forecast_sha256": pin(folder / "forecast.parquet"), "checkpoint_sha256": pin(folder / "state.pkl"),
            "curve_sha256": pin(folder / "curves.parquet")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inner", "final"))
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    plan = read(PLAN)
    task = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    {"inner": do_inner, "final": do_final}[args.stage](task, plan, provenance(plan))
