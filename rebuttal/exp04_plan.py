"""Check the component repair and register the exact archived parts configurations."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import torch

from shared import EXP04, receipt
from h3_closing_inputs import H3, INPUTS, h3_metadata, pin, read
from h3v2.data import read_data
from h3v2.grid import FAMILIES, SEEDS, identify, initial
from h3v2.network import CrossAttention, Film, on_device
from h3v2.objectives import component_targets, objectives
from h3v2.selection import best

PINNED = H3 / "code/full-lincs-v32-capped/src/h3v2"
TIER1 = {("GDSC2-1", "film"), ("GDSC2-1", "gnn"), ("PRISM20Q2-0", "film"), ("PRISM20Q2-0", "gnn")}
UNIT = EXP04 / "PARTS_FIX_UNIT_TEST_RECEIPT.json"
PLAN = EXP04 / "parts_fix_trial_plan.json"


def old_module(name):
    path = PINNED / f"{name}.py"
    pin(path)
    spec = spec_from_file_location(f"h3v2.archived_{name}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bit_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes() == (
        b.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())


def model_test():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from test_h3v2_models import fixture, test_every_neural_family_learns_with_masked_modalities
    test_every_neural_family_learns_with_masked_modalities()

    old_net, old_loss = old_module("network"), old_module("objectives")
    atlas = on_device(fixture(), "cpu")
    cell, drug = torch.tensor([0, 0, 1, 2, 1, 3, 4]), torch.tensor([1, 3, 1, 3, 2, 0, 2])
    checks = {}
    for family in ("attention", "film", "gnn", "hybrid"):
        cfg = next(c for c in initial(family) if c["backend"] == "torch") | {
            "parts": False, "width": 32, "heads": 4, "depth": 2}
        cls = CrossAttention if cfg["arch"] == "attention" else Film
        torch.manual_seed(SEEDS[0])
        x = getattr(old_net, cls.__name__)(atlas, cfg)
        torch.manual_seed(SEEDS[0])
        y = cls(atlas, cfg)
        assert tuple(x.state_dict()) == tuple(y.state_dict())
        for key, value in x.state_dict().items():
            bit_equal(value, y.state_dict()[key])
        baseline = torch.linspace(-1, 1, len(cell)) if cfg["hybrid"] else None
        truth = torch.linspace(0, 1, len(cell))
        torch.manual_seed(SEEDS[0])
        original, oc, op = x(atlas, cell, drug, baseline)
        torch.manual_seed(SEEDS[0])
        new, nc, nd, npart = y(atlas, cell, drug, baseline)
        for before, after in ((original, new), (oc, nc), (op, npart)):
            bit_equal(before, after)
        assert nd.count_nonzero() == 0
        loss0 = old_loss.objectives(original, truth, drug, cell, oc, op)
        loss1 = objectives(new, truth, drug, cell, nc, npart, beta=nd)
        bit_equal(loss0, loss1)
        loss0.sum().backward()
        loss1.sum().backward()
        for (key, prev), (other, now) in zip(x.named_parameters(), y.named_parameters(), strict=True):
            assert key == other and (prev.grad is None) == (now.grad is None)
            if prev.grad is not None:
                bit_equal(prev.grad, now.grad)
        repaired = cls(atlas, cfg | {"parts": True}).eval()
        score, alpha, beta, personal = repaired(atlas, cell, drug, baseline)
        bit_equal(score, personal + alpha + beta)
        for j in torch.unique(drug):
            subgroup = beta[drug.eq(j)]
            assert torch.equal(subgroup, subgroup[0].expand_as(subgroup))
        objectives(score, truth, drug, cell, alpha, personal, (truth, truth, truth), beta=beta).sum().backward()
        assert repaired.beta.weight.grad.norm().item() > 0
        checks[family] = {"nonparts_initial_state_output_loss_gradient_bit_equal": True,
                          "parts_beta_drug_only_and_supervised": True}
    return checks


def reconstruction(y, baseline, a, b, nc, nd, old):
    c0, resid0 = old.component_targets(a, b, y - baseline, nc, nd)
    c, d, resid = component_targets(a, b, y - baseline, nc, nd)
    # Sum the output in float64 to measure the target decomposition's precision.
    before = np.max(np.abs(y - (baseline.astype(float) + c0[a] + resid0)))
    after = np.max(np.abs(y - (baseline.astype(float) + c[a] + d[b] + resid)))
    assert after < 1e-6, after
    return {"rows": len(y), "archived_max_abs_reconstruction_error": float(before),
            "repaired_max_abs_reconstruction_error": float(after)}


def unit_tests(manifest):
    old = old_module("objectives")
    a, b = np.array([0, 0, 0, 1, 1, 2, 2]), np.array([0, 1, 2, 0, 1, 1, 2])
    y = np.array([1., 4., 7., 3., 5., 10., 11.])
    baseline = (np.bincount(b, weights=y) / np.bincount(b))[b]
    toy = reconstruction(y, baseline, a, b, 3, 3, old)
    assert abs(toy["archived_max_abs_reconstruction_error"] - 1.2286) < .0001, toy
    real = {}
    for split in sorted({split for split, _ in TIER1}):
        # Exercise the four actual training masks per split, including the final fit.
        read(H3 / "splits/manifest.json")
        fit_path = H3 / "splits" / split / "fit.parquet"
        pin(fit_path, manifest["split_support"][split]["fit_sha256"])
        assert len(read_data(split, "fit")) == manifest["split_support"][split]["fit_rows"]
        for stage in ("inner-0", "inner-1", "inner-2", "outer"):
            root = H3 / "features" / split / stage
            source = read(root / "receipt.json")
            pin(root / "atlas.npz", source["atlas_sha256"])
            with np.load(root / "atlas.npz", allow_pickle=False) as f:
                ia, ib = f["fit_cells"], f["fit_drugs"]
                scale, nc, nd = float(f["scale"]), len(f["rna"]), len(f["bits"])
                observed, base = f["labels"] / scale, f["mu"][ib] / scale
                assert len(observed) == source["fit_rows"]
            assert len(ia) < len(np.unique(ia)) * len(np.unique(ib))
            real[f"{split}/{stage}"] = reconstruction(observed, base, ia, ib, nc, nd, old)
    architectures = model_test()
    for name in ("network", "objectives", "fit_neural"):
        from importlib import import_module
        pin(import_module(f"h3v2.{name}").__file__)
    receipt(UNIT, {"status": "PASS", "threshold": 1e-6, "synthetic": toy,
                   "training_masks": real, "architectures": architectures, "input_sha256": INPUTS,
                   "outer_query_outcomes_loaded": 0, "external_cohort_access": 0})


def inventory(lock, manifest):
    ledger = read(H3 / "locks/boundary-1-selection.json", lock["selection_ledger_sha256"])
    assert ledger == read(H3 / "reports-final-delivery/inner_selection_ledger.json")
    assert ledger["no_outer_scores_loaded"] and ledger["stages"] == ["r1", "r2", "boundary-1"]
    assert len(ledger["points"]) * len(FAMILIES) == 75
    parts = []
    total = 0
    for split, variants in ledger["points"].items():
        for family, sweep in variants.items():
            assert best(sweep) == lock["splits"][split]["families"][family]
            total += len(sweep)
            tier = 1 if (split, family) in TIER1 else 2
            for config in sweep:
                if not config["config"].get("parts", False):
                    continue
                assert identify(config["config"]) == config["id"] and config["config"]["backend"] == "torch"
                parts.append({"split": split, "family": family, "tier": tier, **config})
    parts.sort(key=lambda x: (x["tier"], x["split"], x["family"], x["stage"], x["id"]))
    assert (total, len(parts), sum(p["tier"] == 1 for p in parts)) == (1357, 71, 44)
    assert len({(p["split"], p["family"]) for p in parts}) == 31
    assert sum(p["split"].startswith("drug-") for p in parts) == 9
    return parts


if __name__ == "__main__":
    _, manifest, lock = h3_metadata()
    parts = inventory(lock, manifest)
    unit_tests(manifest)
    receipt(PLAN, {"status": "PASS", "parts": parts, "trials": len(parts) * 3,
                   "unit_sha256": pin(UNIT), "input_sha256": INPUTS, "seeds": list(SEEDS),
                   "code": str(Path(__file__).resolve().parents[1]),
                   "outer_query_outcomes_loaded": 0, "external_cohort_access": 0})
