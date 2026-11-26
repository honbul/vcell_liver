"""Compare archived and repaired forecasts under both fixed Held/core68 evaluators."""
from collections import defaultdict

import numpy as np
import pandas as pd

from shared import EXP02, EXP04, MODEL_NAMES, ci_category, receipt, table
from h3_closing_inputs import H3, INPUTS, KEY, align, h3_frame, h3_metadata, pin, read, read_frame, require_slurm, registry
from h3_closing_held import CORE, CORE_NAMES, assemble, residual_bootstrap
from h3_closing_native import local_roster
from h3v2 import core_score
from h3v2.grid import SEEDS

from exp02_native import panels
from exp02_replay import ARCHIVE, ARCHIVE_SHA256
from exp04_fit import SELECTION
from native import DRAWS, stats

MAIN = ("film", "gnn", "Champion")
HELD_BASE = "H2 held"
BASE = "H2"
CHECKS = {"archived": "", "repaired": "repaired__"}


def repair_manifest(lock):
    out = defaultdict(dict)
    for task in lock["final_tasks"]:
        s, f, seed = (task[k] for k in ("split", "family", "seed"))
        root = EXP04 / "final_repaired" / s / f / str(seed)
        proof = read(root / "receipt.json")
        assert (proof["split"], proof["family"], proof["seed"]) == (s, f, seed)
        assert proof["selection_sha256"] == pin(SELECTION) and proof["outer_query_outcomes_loaded"] == 0
        picked = lock["splits"][s]["families"][f]
        assert proof["operating_point"] == picked["id"] and proof["selected_budget"] == (
            picked["selected_branch_budgets"] or picked["selected_budget"])
        for name, key in (("forecast.parquet", "forecast_sha256"), ("state.pkl", "checkpoint_sha256"),
                          ("curves.parquet", "curve_sha256")):
            pin(root / name, proof[key])
        out[s][f"{f}__{seed}"] = (root, proof)
    assert sum(map(len, out.values())) == lock["total_final_fits"]
    return out


def paired_frame(s, old, lock, forecasts, models):
    status = lock["splits"][s]
    fixed = {}
    for model in models:
        for seed in SEEDS:
            family = status["champion"] if model == "Champion" else model
            arm = f"{family}__{seed}"
            if arm in forecasts:
                root, proof = forecasts[arm]
                pred = read_frame(root / "forecast.parquet", proof["forecast_sha256"])
                fixed[f"repaired__{model}__{seed}"] = align(old, pred).predicted.to_numpy()
            else:
                fixed[f"repaired__{model}__{seed}"] = old[arm].to_numpy()
    return old.assign(**fixed)


def model_specs(models, baseline):
    f = {f"{arm} {state}": [f"{prefix}{arm}__{seed}" for seed in SEEDS]
         for arm in models for state, prefix in CHECKS.items()}
    f[baseline] = [baseline]
    pairs = [(f"{arm} repaired", f"{arm} archived") for arm in models]
    for arm in models:
        pairs.extend((f"{arm} {state}", baseline) for state in CHECKS)
    return f, pairs


def add_labels(frame):
    frame = frame.copy()
    for column in ("model", "baseline"):
        frame[column + "_paper"] = frame[column].map(lambda m: " ".join(
            (MODEL_NAMES.get(m.split()[0], m.split()[0]), *m.split()[1:])) if m.endswith(
                (" archived", " repaired")) else MODEL_NAMES.get(m, m))
    frame["interval_sign"] = np.where(frame.lo95.notna(), ci_category(frame.lo95, frame.hi95), "point_only")
    return frame


def core_stats(frame, specs, pairs):
    columns = [k for cols in specs.values() for k in cols]
    draws = core_score.shared_draws(frame, DRAWS, 14639)
    sampled = (*core_score.CORE_METRICS, core_score.RESIDUAL)
    data = core_score.screen_scores(frame, columns, draws, minimum=5)
    extra = residual_bootstrap(frame, columns, draws)
    for screen, models in data.items():
        for arm, (_, boot) in models.items():
            boot[core_score.RESIDUAL] = extra[screen][arm]
    metrics = core_score.ALL_METRICS
    screens = list(data)
    data["macro"] = {arm: ({m: float(np.mean([data[s][arm][0][m] for s in screens])) for m in metrics},
                          {m: np.mean([data[s][arm][1][m] for s in screens], axis=0) for m in sampled})
                     for arm in columns}
    panels = [(screen, "all", models) for screen, models in data.items()]
    for (screen, f), block in frame.groupby(["source_id", "fold"], sort=True):
        local = core_score.screen_scores(block, columns, draws, minimum=5)[screen]
        one = residual_bootstrap(block, columns, draws)[screen]
        for arm, (_, boot) in local.items():
            boot[core_score.RESIDUAL] = one[arm]
        panels.append((screen, str(f), local))
    records = []
    for screen, fold, models in panels:
        sub = frame if screen == "macro" else frame.loc[frame.source_id.eq(screen)]
        if fold != "all":
            sub = sub.loc[sub.fold.eq(int(fold))]
        for model, baseline in pairs:
            for name in metrics:
                def collect(arm):
                    return np.array([models[p][0][name] for p in specs[arm]])
                a, b = collect(model), collect(baseline)
                delta = a - b
                lo, hi = np.nan, np.nan
                if name in sampled:
                    def sample(arm):
                        return np.mean([models[p][1][name] for p in specs[arm]], axis=0)
                    dist = sample(model) - sample(baseline)
                    assert np.isfinite(dist).all()
                    lo, hi = np.quantile(dist, [.025, .975])
                records.append({"scope": "Held/core68", "support": "core68", "screen": screen,
                    "fold": fold, "metric": CORE_NAMES.get(name, name), "cluster_axis": "registered_lineage_multinomial",
                    "evaluator": CORE, "model": model, "baseline": baseline, "rows": len(sub),
                    "parents": sub[KEY].nunique(), "clusters_in_panel": sub.lineage_group.nunique(),
                    "candidate_value": a.mean(), "baseline_value": b.mean(),
                    "delta": delta.mean(), "lo95": lo, "hi95": hi, "draws": DRAWS if name in sampled else 0,
                    "delta_seed_sd": delta.std(ddof=1),
                    **{f"delta_seed_{i}": x for i, x in enumerate(delta)}})
    return pd.DataFrame(records)


def verify_core_before(frame):
    pin(ARCHIVE, ARCHIVE_SHA256)
    archived = pd.read_csv(ARCHIVE, sep="\t", float_precision="round_trip")
    before = frame.loc[frame.model.str.endswith(" archived") & frame.fold.eq("all")].copy()
    before["model"] = before["model"].str.replace(" archived$", "", regex=True)
    fields = ["candidate_value", "baseline_value", "delta", "lo95", "hi95", "delta_seed_sd"]
    keys = ["screen", "model", "metric"]
    a = archived.set_index(keys).loc[before.set_index(keys).index, fields].to_numpy()
    b = before[fields].to_numpy()
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    max_error = float(np.nanmax(np.abs(a - b)))
    assert max_error <= 1e-14, max_error
    return max_error


def main(part):
    require_slurm()
    assert read(EXP02 / "core68_machine_replay_receipt.json")["comparison"]["max_abs_diff"] == 0
    lock = read(SELECTION)
    assert lock["status"] == "PASS" and lock["outer_query_outcomes_loaded"] == lock["external_cohort_access"] == 0
    forecasts = repair_manifest(lock)
    score, manifest, old = h3_metadata()
    held = [s for s in manifest["split_support"] if not s.startswith(("cell-", "drug-"))]
    assert len(held) == 9
    MODEL_NAMES.update({"film": "FiLM", "gnn": "GNN", "attention": "Attention", "gbdt": "GBDT", "hybrid": "Hybrid",
                        "H2": "Split Kernel"})
    additional = {}
    errors = {}
    output = {}
    if part in ("core", "native"):
        frames = {s: paired_frame(s, h3_frame(s, score, manifest, old), lock, forecasts.get(s, {}), MAIN) for s in held}
        models, pairs = model_specs(MAIN, HELD_BASE)
        core_frame = assemble(frames)
        assert (len(core_frame), core_frame[KEY].nunique()) == (45428, 36)
        if part == "core":
            checked = core_stats(core_frame, models, pairs)
            errors["core68_archived_augmented_replay_max_abs_diff"] = verify_core_before(checked)
            path = "HELD68_REPAIRED_CORE68_PAIRED_95CI.tsv"
        else:
            _, checked = stats(panels(frames), registry(), local_roster(), "Held/core68", "core68", models, pairs, per_fold=True)
            path = "HELD68_REPAIRED_NATIVE_PAIRED_95CI.tsv"
        output[path] = table(EXP04 / path, add_labels(checked))
    else:
        roster, groups = local_roster(), registry()
        for kind in ("drug", "cell"):
            for s in [s for s in forecasts if s.startswith(f"{kind}-")]:
                changed = sorted({x["family"] for x in lock["final_tasks"] if x["split"] == s} | {"Champion"})
                f = int(s.rsplit("-", 1)[-1])
                original = h3_frame(s, score, manifest, old)
                panel = paired_frame(s, original, lock, forecasts[s], changed)
                models, pairs = model_specs(changed, BASE)
                scope = "Drug-Cold" if kind == "drug" else "Cell-Cold"
                effects = []
                for mask in ("all", "lincs_observed", "lincs_unobserved"):
                    selected = panel if mask == "all" else panel.loc[panel.lincs.eq(mask == "lincs_observed")]
                    if selected.empty:
                        continue
                    _, d = stats([(f, selected)], groups, roster, scope, mask, models, pairs, per_fold=True)
                    effects.append(d.assign(split=s))
                additional[s] = len(original)
                name = f"{s}_REPAIRED_NATIVE_PAIRED_95CI.tsv"
                output[name] = table(EXP04 / name, add_labels(pd.concat(effects, ignore_index=True)))
    receipt(EXP04 / f"parts_fix_{part}_score_receipt.json", {"status": "PASS", "evaluator_stage": part,
        "final_forecasts_verified": sum(map(len, forecasts.values())), "affected_nonheld_split_rows": additional,
        "outputs_sha256": output, "input_sha256": INPUTS,
        "outer_query_outcomes_loaded_after_all_final_forecasts_verified": True, **errors})


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
