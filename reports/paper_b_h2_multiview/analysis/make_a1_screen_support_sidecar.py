#!/usr/bin/env python3
"""Read-only sidecar generator for A1 per-screen vs scope support denominators.

Zero model retraining, zero forecast modification, zero alteration of frozen
H3V2_VS_H2V2_E5_METRICS.tsv or H3V2_VS_H2V2_E5_PAIRED_95CI.tsv tables.
Clarifies screen-specific rows/parents/cells/eligible units alongside scope totals.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h3_v2/code/full-lincs-v32-capped/src")
sys.path.insert(0, "/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e5_upgrade/code/d9900bc/src")
sys.path.insert(0, "/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/analysis")

import pandas as pd
import h3_closing_inputs as hci
import h3_closing_native as hcn


def main() -> None:
    score, manifest, lock = hci.h3_metadata()
    external = hci.external_inputs()
    groups = hci.registry()
    frames = {
        s: hci.h3_frame(s, score, manifest, lock, external[0] if s == "external" else None)
        for s in ("drug-0", "drug-1", "drug-2", "external")
    }
    panels, _, ext_groups = hcn.a1_panels(frames, external)

    rows_out = []
    for scope, folds in panels.items():
        g = groups if scope == "Drug-Cold" else ext_groups
        for support in ("all", "lincs_obs", "lincs_unobs"):
            parts = [
                (i, p if support == "all" else p.loc[p.lincs_observed.eq(support == "lincs_obs")])
                for i, p in folds
            ]
            pooled = pd.concat([p for _, p in parts], ignore_index=True)
            scope_rows = int(len(pooled))
            scope_parents = int(pooled[hci.KEY].nunique())
            scope_cells = int(pooled.cell_id.nunique())
            drug_t, cell_t = hcn.native_tables(parts, g, scope, support, ["H2-v2"])
            screens = sorted(pooled.source_id.unique())
            for sc in screens:
                sub = pooled.loc[pooled.source_id == sc]
                d_sub = drug_t.loc[drug_t.screen == sc]
                c_sub = cell_t.loc[cell_t.screen == sc]
                rows_out.append({
                    "scope": scope,
                    "support": support,
                    "screen": sc,
                    "screen_rows": int(len(sub)),
                    "screen_parents": int(sub[hci.KEY].nunique()),
                    "screen_cells": int(sub.cell_id.nunique()),
                    "screen_eligible_drug_fold_units": int(len(d_sub)),
                    "screen_eligible_cell_fold_units": int(len(c_sub)),
                    "screen_scaffold_clusters": int(d_sub.cluster.nunique()),
                    "screen_lineage_clusters": int(c_sub.cluster.nunique()),
                    "scope_rows": scope_rows,
                    "scope_parents": scope_parents,
                    "scope_cells": scope_cells,
                    "scope_scaffold_clusters": int(drug_t.cluster.nunique()),
                    "scope_lineage_clusters": int(cell_t.cluster.nunique()),
                    "metadata_note": "screen-specific denominator; frozen H3V2_VS_H2V2_E5_*.tsv rows/parents/cells columns record scope totals",
                })
            rows_out.append({
                "scope": scope,
                "support": support,
                "screen": "macro",
                "screen_rows": scope_rows,
                "screen_parents": scope_parents,
                "screen_cells": scope_cells,
                "screen_eligible_drug_fold_units": int(len(drug_t)),
                "screen_eligible_cell_fold_units": int(len(cell_t)),
                "screen_scaffold_clusters": int(drug_t.cluster.nunique()),
                "screen_lineage_clusters": int(cell_t.cluster.nunique()),
                "scope_rows": scope_rows,
                "scope_parents": scope_parents,
                "scope_cells": scope_cells,
                "scope_scaffold_clusters": int(drug_t.cluster.nunique()),
                "scope_lineage_clusters": int(cell_t.cluster.nunique()),
                "metadata_note": "macro aggregate across screens (equals scope total)",
            })

    df_out = pd.DataFrame(rows_out)
    out_path = Path(os.environ.get(
        "SIDECAR_OUT",
        "/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc/tables/H3V2_A1_SCREEN_SUPPORT_SIDECAR.tsv",
    ))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, sep="\t", index=False)

    dc_all = df_out[(df_out.scope == "Drug-Cold") & (df_out.support == "all") & (df_out.screen != "macro")]
    assert int(dc_all.screen_rows.sum()) == 670830
    assert list(dc_all.sort_values("screen").screen_rows) == [285842, 83995, 300993]
    print(f"Wrote {out_path} ({len(df_out)} rows); Drug-Cold all screen sum = 670,830 verified.")


if __name__ == "__main__":
    main()
