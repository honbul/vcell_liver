"""Fit-only anchor panels and matched between-model inference for the H2 experiments."""
import numpy as np
import pandas as pd

from followup_h2_e4.model import ANCHORS, anchor_key
from followup_h2_e4.selection import InnerMetrics
from followup_h2_e5.anchors import EXTRA, custom_anchor, fit_personal, transformed_targets
from nextgen_h2.run import META
from vc_build.external import native_sensitivity


def anchor_panel(engine, query, policy, *, mode="shared", complete_c1_fallback=False):
    residual, gram, support, diagnostics = fit_personal(engine, policy, mode=mode)
    assert 0 <= diagnostics["relative_residual"] <= 5e-5
    panel = query[META].assign(truth=native_sensitivity(query).to_numpy(), residual=residual,
                               warm=engine.warm[engine.selector[1]])
    values = {anchor_key(*spec): engine.anchor_strategy(spec, gram, support) for spec in ANCHORS}
    means, median = transformed_targets(engine)
    for tag in EXTRA:
        for spec in ANCHORS:
            values[f"{tag}:{anchor_key(*spec)}"] = custom_anchor(engine, spec, means[tag], gram, support)
    row_offsets = {key: v[engine.selector[1]] for key, v in values.items()}
    if complete_c1_fallback:
        absent = ~support[engine.selector[1]]
        baseline_anchor = engine.baseline_anchor[engine.selector[1]]
        c1 = engine.extract_rows(engine._c1)
        panel.loc[absent, "residual"] = c1[absent] - baseline_anchor[absent]
        panel.loc[absent, "warm"] = True
        row_offsets = {key: np.where(absent, baseline_anchor, v) for key, v in row_offsets.items()}
    scoring = InnerMetrics(panel.assign(**row_offsets), engine.registry.scaffold_block)
    return scoring, {"grand": float(engine.target_mean.mean()), "median": median}, diagnostics


def contrast_label(a, b):
    return f"{a} - {b}"


def per_screen_intervals(blocks, tags, pairs, *, crossed=False):
    from followup_h2.inference import summarize
    from shared import MODEL_NAMES

    weights = [(contrast_label(a, b), {a: 1., b: -1.}) for a, b in pairs]
    models = {contrast_label(a, b): {"model": a, "baseline": b,
              "model_paper": MODEL_NAMES.get(a, a), "baseline_paper": MODEL_NAMES.get(b, b)} for a, b in pairs}

    def intervals(sample, screen, fold):
        _, cis = summarize(sample, tags, {}, weights, crossed=crossed)
        return [r | models[r["contrast"]] | {"screen": screen, "fold": fold}
                for r in cis if r["metric"] != "unique_top5_sets"]

    result = intervals(blocks, "macro", "all")
    for screen in sorted({block.screen for block in blocks}):
        result.extend(intervals([b for b in blocks if b.screen == screen], screen, "all"))
    for b in blocks:
        result.extend(intervals([b], b.screen, b.fold))
    return result
