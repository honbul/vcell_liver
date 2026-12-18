"""Extend W3 to the two CrossScreen contrasts first introduced in W2."""
import os

import pandas as pd

from followup_h2.common import sha256
from followup_h2.inference import measure, summarize
from followup_h2_e4.data import cpu_threads
from followup_h2_e5.score import ANCHOR_ONLY
from vc_build.io import publish_json

from trackb_blocks import P1, SCOPES, SHARED, V3, scoped
from trackb_family import assess, relabel
from trackb_provenance import ROSTER, ROSTER_SHA, outputs
from trackb_replay import TABLES, panels, require_replay, timestamp


def main():
    cpu_threads()
    gate = require_replay()
    started = timestamp()
    assert sha256(ROSTER) == ROSTER_SHA
    roster = pd.read_parquet(ROSTER)
    track, cohort, p, groups = panels()[0]
    assert (track, cohort) == ("T1", "CrossScreen")
    arms = (V3, P1, SHARED)
    metadata = {a: {"arm": a} for a in arms}
    pairs = [(f"{V3} - {b}", {V3: 1., b: -1.}) for b in arms[1:]]
    merged = [(fold, relabel(part, roster, True)) for fold, part in p]

    def view(scope, parts):
        blocks = measure([(f, scoped(d, scope)) for f, d in parts], groups, arms, components=ANCHOR_ONLY)
        tag = {"track": track, "cohort": cohort, "support": scope, "layer": "posthoc_family_sensitivity"}
        _, overall = summarize(blocks, tag, metadata, pairs)
        items = [r | {"screen": "macro", "fold": "all"} for r in overall]
        for block in blocks:
            _, rows = summarize([block], tag, metadata, pairs)
            items.extend(r | {"screen": block.screen, "fold": str(block.fold)} for r in rows)
        return {(r["screen"], r["fold"], r["metric"], r["contrast"]): r for r in items
                if r["metric"] != "unique_top5_sets"}

    comparison = []
    for scope in SCOPES:
        old, new = view(scope, p), view(scope, merged)
        assert old.keys() == new.keys()
        for k, r in new.items():
            fixed = tuple(old[k][c] for c in ("delta", "lo95", "hi95"))
            comparison.append(assess(r, fixed, "W2 new CrossScreen pair", False) | {"primary": True})
    assert len(comparison) == 2 * 3 * 4 * 4
    out = outputs(pd.DataFrame(comparison), "E5_FAMILY980_CROSSSCREEN_ADDITIONAL_CI.tsv")
    publish_json(TABLES / "e5_trackb_cross_family_receipt.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "started_at_utc": started, "finished_at_utc": timestamp(),
        "machine_replay_passed_at_utc": gate["passed_at_utc"],
        "retrained_models": 0, "refits": 0, "reselected_policies": 0,
        "rows": len(comparison), "output_sha256": {out.name: sha256(out)},
    })


if __name__ == "__main__":
    main()
