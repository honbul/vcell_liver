"""Preserve preliminary CPU files before fitting with the original numeric dependencies."""
from shared import EXP01, receipt
from h3_closing_inputs import INPUTS, pin, read

from exp01_fit import GATE


if __name__ == "__main__":
    assert read(GATE)["max_abs_diff"] == 0.
    assert not (EXP01 / "score_shards").exists()
    preserve = EXP01 / "preliminary_default_numeric_stack"
    preserve.mkdir(exist_ok=True)
    paths = ("inner_grid", "E3_HIER_MTK_INNER_KERNEL_GRID.tsv", "e3_kernel_lock.json",
             "fold_selection", "e3_hier_mtk_inner_lock.json", "forecasts")
    for name in paths:
        source, saved = EXP01 / name, preserve / name
        if not saved.exists():
            source.rename(saved)
    for folder in ("inner_grid", "fold_selection", "forecasts"):
        paths = list((preserve / folder).rglob("receipt.json"))
        assert len(paths) == (36 if folder == "inner_grid" else 3)
        for p in paths:
            pin(p)
    receipt(EXP01 / "archived_numeric_stack_start_receipt.json", {
        "status": "PASS", "baseline_replay_sha256": pin(GATE), "new_outer_scores_computed_before_rerun": 0,
        "preserved_preliminary_root": str(preserve), "input_sha256": INPUTS})
