"""Read-only replay of the complete frozen Held/core68 table."""
from shared import EXP02, receipt
from h3_closing_inputs import HOME, INPUTS, KEY, compare, h3_frame, h3_metadata, require_slurm
from h3_closing_held import assemble, held_points_and_ci

ARCHIVE = HOME / "tables/H3V2_HELD68_VS_H2_PAIRED_95CI.tsv"
ARCHIVE_SHA256 = "32cac5a03d43d5e2e76001067549e0c5e286d4635dac00dd3ecd9830c1ecd5d1"
FLOATS = ["candidate_value", "baseline_value", "delta", "lo95", "hi95", "delta_seed_sd",
          "delta_seed_0", "delta_seed_1", "delta_seed_2"]
KEYS = ["scope", "support", "screen", "model", "baseline", "metric", "evaluator", "bootstrap"]


def inputs():
    score, manifest, lock = h3_metadata()
    splits = [s for s in manifest["split_support"] if not s.startswith(("drug-", "cell-"))]
    assert len(splits) == 9
    frames = {s: h3_frame(s, score, manifest, lock) for s in splits}
    return frames, manifest, lock


def replay(frames):
    core = assemble(frames)
    assert (len(core), core[KEY].nunique()) == (45428, 36)
    evidence = compare(held_points_and_ci(core), ARCHIVE, KEYS, FLOATS, ARCHIVE_SHA256)
    assert evidence["max_abs_diff"] == 0.0, evidence
    receipt(EXP02 / "core68_machine_replay_receipt.json", {
        "status": "PASS", "comparison": evidence, "input_sha256": INPUTS,
        "rows": len(core), "parents": core[KEY].nunique(),
    })


if __name__ == "__main__":
    require_slurm()
    frames, _, _ = inputs()
    replay(frames)
