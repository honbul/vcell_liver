"""Replay the restricted T1 inner objective from the individual archived source shards."""
import numpy as np
import pandas as pd

from shared import EXP03, receipt
from h3_closing_inputs import E5, INPUTS, pin, read
from followup_h2_e4.model import GRID_PARTS, LOSO, POOLED
from followup_h2_e5.grid import all_roles
from followup_h2_e5.kernel import BASELINE, STRUCTURES, TASK
from followup_h2_e5.registration import E4, source_only
from followup_h2_e5.select import COLUMN_KEYS, objective, sealed_e4_grid
from exp03_fit import KERNELS, SPLIT, split_lock


def main():
    source_only()
    split, lock = split_lock()
    kernel = read(KERNELS, lock["kernel_selection_sha256"])
    archived = KERNELS.with_name("kernel_objectives.tsv")
    pin(archived, kernel["kernel_objectives_sha256"])
    recorded = pd.read_csv(archived, sep="\t", float_precision="round_trip")
    all_roles_ordered = all_roles(split)
    pin(E4 / "selection/e4_selection_receipt.json", kernel["E4_internal_selection_sha256"])
    e4_path = E4 / "selection/E4_INNER_GRID.tsv"
    pin(e4_path, read(e4_path.with_name("e4_selection_receipt.json"))["grid_sha256"])
    e4 = sealed_e4_grid()
    replay = {}
    for fold in range(3):
        outer = f"T1/{fold}"
        methods = {k: split["selections"][f"{outer}/{k}"] for k in (LOSO, POOLED)}
        roles = methods[LOSO] + methods[POOLED]
        used = [e4.loc[e4.role.isin(roles) & e4.base.eq("v1_base")]]
        used.append(used[0].assign(family=TASK))
        for name in roles:
            for index, coordinate in enumerate(GRID_PARTS):
                if coordinate[0] != "v1_base":
                    continue
                seq = all_roles_ordered.index(name) * len(GRID_PARTS) + index
                folder = E5 / "grid-final" / f"{seq:03d}"
                seal = read(folder / "receipt.json")
                assert seal["role"] == name and seal["registration_sha256"] == pin(SPLIT)
                assert not seal["external_cohort_access"] and seal["grid_part"] == list(coordinate)
                source = folder / "scores.tsv"
                pin(source, seal["scores_sha256"])
                # Use the archived parser contract to reproduce the recorded E5 objective.
                points = pd.read_csv(source, sep="\t")
                assert set(points.role) == {name} and set(points.screen) == set(split["roles"][name]["query_screens"])
                assert set(points.base) == {"v1_base"} and points.relative_residual.max() <= 5e-5
                used.append(points.loc[points.family.isin(STRUCTURES)])
        pool = pd.concat(used, ignore_index=True)
        assert not pool.duplicated(["role", "family", "screen", "tau", "candidate"]).any()
        actual = objective(pool, methods[POOLED], methods[LOSO])
        on = recorded.loc[recorded.outer.eq(outer) & recorded.base.eq("v1_base") &
            ((recorded.comparison.eq("P1") & recorded.family.eq(BASELINE)) |
             (recorded.comparison.eq("P3-Best") & recorded.family.isin(STRUCTURES)))]
        a, b = [x.set_index(COLUMN_KEYS, verify_integrity=True).sort_index()[["pooled", "loso"]] for x in (actual, on)]
        assert a.index.equals(b.index) and len(a) == 720
        width = float(np.abs(a - b).to_numpy().max())
        assert width <= 1e-14, width
        replay[outer] = {"roles": roles, "candidate_rows": len(a), "max_abs_diff": width}
    receipt(EXP03 / "exp03_archive_p3best_objectives_receipt.json", {"status": "PASS", "folds": replay,
        "kernel_base_allowlist": ["v1_base"], "outer_query_outcomes_loaded": 0,
        "external_cohort_access": 0, "input_sha256": INPUTS})


if __name__ == "__main__":
    main()
