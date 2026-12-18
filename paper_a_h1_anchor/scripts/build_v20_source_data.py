"""Write itemized source tables for the v27 submission and the artifact checksum index."""
import csv
import json
import re
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

from v20_common import BASE, E2, H1, PROJECT, TABLES
from vc_build.io import sha256

OUT = TABLES / "source_data"
MD = PROJECT / "exports/PaperA_Manuscript_Source.md"
RECORD = TABLES / "PAPER_A_V27_ARTIFACT_PROVENANCE.tsv"
LICOB_MATRIX = BASE / "vc_build_v1/hcc-drugdis-fc66d2991e499a03b92778347a8a251d0bd9eb7c/LICOB.parquet"
CORE_RNA = BASE / "vc_build_v1/v0plus-runs/source-core-92aa482/core/train/rna.parquet"
CROSS_RNA = BASE / "vc_build_v1/function/cross-v1/test_inputs/rna.parquet"
COLD_RNA = BASE / "vc_build_v1/v0plus-runs/licob-cold-5bf53fc/inputs/rna.parquet"
TITLE = re.compile(r"^\*\*((?:Supplementary )?Table S?\d+)(?: \(continued\))? \|")


def tsv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def export_display_tables():
    source = MD.read_text().splitlines()
    label = "Supplementary_Methods"
    index = {}
    for i, line in enumerate(source[:-1]):
        if line.strip() == "# Supplementary Information":
            label = "Supplementary_Methods"
        title = TITLE.match(line)
        if title:
            label = title[1].replace(" ", "_")
        if not (line.startswith("|") and re.match(r"^\|\s*:?-{2,}", source[i + 1])):
            continue
        current = [line]
        for next_line in source[i + 2:]:
            if not next_line.startswith("|"):
                break
            current.append(next_line)
        index.setdefault(label, []).append(current)
    expected = {"Table_1", "Table_2", "Supplementary_Methods", *(f"Supplementary_Table_S{i}" for i in range(1, 15))}
    assert expected <= set(index), expected - set(index)
    for stale in OUT.glob("Table_2_part*.tsv"):
        stale.unlink()
    for label, entries in index.items():
        for i, table in enumerate(entries, 1):
            filename = OUT / f"{label}{f'_part{i}' if len(entries) > 1 else ''}.tsv"
            clean = lambda value: re.sub(r"\*\*|(?<!\\)\*|\`", "", value.strip()).replace(r"\*", "*")
            parsed = [[clean(c) for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]] for line in table]
            tsv(filename, parsed[0], parsed[1:])


def export_plot_data():
    score = H1 / "score-a"
    release = H1 / "release-a"
    h1 = pd.read_csv(score / "H1V2_METRICS.tsv", sep="\t")
    h1_pairs = pd.read_csv(score / "H1V2_PAIRED_95CI.tsv", sep="\t")
    metric = ["ndcg_at_5", "within_drug_spearman"]
    figure2 = h1[(h1.study == "Tier1-macro") & (h1.panel == "Q8") & h1.metric.isin(metric)]
    figure2 = figure2[figure2.arm.isin(["H1-v2-Dual-Best", "H1-v2-AnchorOnly-Best", "B0", "B1", "B2"])]
    figure2.to_csv(OUT / "Figure_2a_Anchor_Budget.tsv", sep="\t", index=False)
    tissue = pd.read_csv(score / "H1V2_PANCANCER_BY_TISSUE.tsv", sep="\t")
    tissue = tissue[(tissue.arm == "H1-v2-Dual-Best") & (tissue.metric == "within_drug_spearman") &
                    (tissue.n_groups >= 10)]
    assert len(tissue) == 53
    tissue.to_csv(OUT / "Figure_2b_Tissue_Utility.tsv", sep="\t", index=False)
    for name, path in {
        "Figure_3ab_E2_Schedules.tsv": E2 / "e2-score-a/E2_METRICS.tsv",
        "Figure_3cd_E2_Method_Contrasts.tsv": TABLES / "E2_POSTHOC_PAIRED_CONTRASTS.tsv",
        "Figure_4_HCC_Paired.tsv": TABLES / "Figure_4_Source_Data.tsv",
        "Figure_S2_Fixed_Families.tsv": score / "H1V2_FAMILY_BENCHMARK.tsv",
        "Figure_S3_CTRPv2_Eligibility.tsv": TABLES / "E2_CTRPV2_LINEAGE_EXCLUSION_AUDIT.tsv",
        "Figure_S3_CTRPv2_Tissues.tsv": TABLES / "E2_CTRPV2_INCLUDED_VS_EXCLUDED_TISSUES.tsv",
        "Figure_S3_CTRPv2_Composition.tsv": TABLES / "E2_CTRPV2_INCLUDED_VS_EXCLUDED_PERF.tsv",
        "Figure_S4_LICOB_Fitting_Donor_Count.tsv": release / "H1V2_LICOB_SAMPLE_SIZE.tsv",
        "Figure_S5_HCC_TKI_Paired.tsv": TABLES / "Figure_S5_Source_Data.tsv",
        "Figure_S6_Per_Drug_B1_vs_Dual.tsv": TABLES / "Figure_S6_Per_Drug_B1_vs_Dual.tsv",
    }.items():
        copyfile(path, OUT / name)
    for study, arms, label in [
        ("Tier1-macro", ["H1-v2-Dual-Best", "H1-v2-AnchorOnly-Best", "B0", "B1", "B2"], "Table_1"),
        ("LIMORE", ["H1-v2-Dual-Best", "H1-v2-AnchorOnly-Best", "Bsimple", "B1"], "Table_S8_LIMORE"),
        ("LICOB", ["H1-v2-Dual-Best", "H1-v2-AnchorOnly-Best", "Bsimple", "B1"], "Table_S8_LICOB"),
        ("LIMORE_to_LICOB", ["H1-v2-AnchorOnly-Best", "Bsimple"], "Table_S8_Transfer"),
    ]:
        scope = h1[(h1.study == study) & h1.arm.isin(arms) & h1.k.isin([0, 5]) & h1.panel.eq("Q8")]
        scope.to_csv(OUT / f"{label}_Full_Precision.tsv", sep="\t", index=False)
        pairs = h1_pairs[(h1_pairs.study == study) & h1_pairs.panel.eq("Q8") & h1_pairs.k.eq(5)]
        pairs.to_csv(OUT / f"{label}_Archived_Paired.tsv", sep="\t", index=False)
    copyfile(E2 / "e2-score-a/E2_PAIRED_95CI.tsv", OUT / "Table_S6_Archived_Paired.tsv")
    copyfile(TABLES / "H1V2_B2_MATCHED_ORDER_AUDIT.tsv", OUT / "Table_S14_Matched_B2_B3_Full_Precision.tsv")
    copyfile(TABLES / "H1V2_LIMORE_NESTED_VS_FIXED_PAIRED.tsv", OUT / "Table_S14_LIMORE_Nested_vs_Fixed_Full_Precision.tsv")
    core_cols = [c for c in ParquetFile(CORE_RNA).schema_arrow.names if c != "cell_id"]
    cross_cols = [c for c in ParquetFile(CROSS_RNA).schema_arrow.names if c != "cell_id"]
    cold_cols = [c for c in ParquetFile(COLD_RNA).schema_arrow.names if c != "cell_id"]
    assert len(core_cols) == 17871 and core_cols == cross_cols
    assert len(cold_cols) == 14421 and set(cold_cols) < set(core_cols)
    tsv(OUT / "RNA_Gene_Axis_17871_PanCancer_LIMORE.tsv", ("index_1based", "hgnc_symbol"),
        [(i, g) for i, g in enumerate(core_cols, 1)])
    tsv(OUT / "RNA_Gene_Axis_14421_LICOB.tsv", ("index_1based", "hgnc_symbol"),
        [(i, g) for i, g in enumerate(cold_cols, 1)])
    (OUT / "README.md").write_text(
        "# Paper A v27 Source Data\n\n"
        "Table TSVs reproduce the displayed cells for Main Tables 1–2 and Supplementary Tables S1–S14. "
        "Supplementary Methods tables include the input and model tables. "
        "Names ending in Full_Precision or Archived_Paired carry the linked machine estimates, including "
        "Table_S14_Matched_B2_B3_Full_Precision.tsv and Table_S14_LIMORE_Nested_vs_Fixed_Full_Precision.tsv. "
        "Ordered RNA gene axes are archived in RNA_Gene_Axis_17871_PanCancer_LIMORE.tsv and RNA_Gene_Axis_14421_LICOB.tsv. "
        "The four priority receipts and their TSVs in the parent directory document denominators, masks, aggregation, and verification.\n\n"
        "Figures 1 and S1 are programmatic vector schematics (Figure 1 editable SVG, PDF, and 600-dpi PNG in figures/). "
        "The schedules and cohort counts they depict are reported in Tables 1 and 2 and Supplementary Table S6. "
        "Figure 2a includes locked pan-cancer B2 (K = 5) alongside Dual, Anchor-only, B0, and B1; Figure 2b uses "
        "the Bsimple comparator, which was B1 in all pan-cancer folds. The cohort contrasts in Figure 4 (including "
        "post-hoc exact-Dual-anchor B2 sensitivity rows from Table S14 and the transfer B2 row from Table S8) and the "
        "exploratory TKI contrasts in Figure S5 use the displayed subsets from Supplementary Tables S8, S9, and S14. "
        "Figure S6 and Figure_S6_Per_Drug_B1_vs_Dual.tsv report descriptive per-drug B1 versus Dual (K = 5) Spearman "
        "correlations computed from the frozen held-out query forecasts across CTRPv2 (66 query drugs), GDSC2 (67), "
        "and PRISM20Q2 (67), including observation counts and contributing outer folds.\n"
    )


def verify_rna_input():
    schema = ParquetFile(LICOB_MATRIX).schema_arrow
    expression = pd.read_parquet(LICOB_MATRIX)
    x = expression.to_numpy()
    source_hash = sha256(LICOB_MATRIX)
    assert x.shape == (65, 23121)
    assert source_hash == "d1dcd5dcb984c9bbac8e7bef31d753586beaf5e9c4303baa688cacfaff1df77d"
    assert np.isfinite(x).all() and expression.index.is_unique and expression.columns.is_unique
    assert set(schema.metadata) == {b"pandas"}
    checked = dict(sha256=source_hash, source_name="omics_mrna_raw/LICOB.parquet",
                   source_commit="fc66d2991e499a03b92778347a8a251d0bd9eb7c",
                   profiles=x.shape[0], genes=x.shape[1], dtype=str(x.dtype), nonfinite=0,
                   original_unit_metadata="unavailable", min=float(x.min()), max=float(x.max()),
                   median=float(np.median(x)), zero_fraction=float(np.mean(x == 0)),
                   row_mean_range=[float(x.mean(1).min()), float(x.mean(1).max())],
                   row_sd_range=[float(x.std(1).min()), float(x.std(1).max())])
    (TABLES / "v20_licob_expression_source_receipt.json").write_text(json.dumps(checked, indent=2) + "\n")


def provenance():
    # The index cannot contain a hash of itself. Package manifests compare its own bytes separately.
    inputs = [
        H1 / "code-31a23ce/src/nextgen_h1_v2/score.py",
        E2 / "code-10e5824/src/followup_h1_e2/score.py",
        E2 / "code-286fd79/src/followup_h1_e2/score.py",
        H1 / "score-a/score_receipt.json",
        E2 / "e2-score-a/receipt.json",
        LICOB_MATRIX,
    ]
    expected = [
        "7bab5b619eaee89a6d8fa870d0e1d5975d7912d2b277b8165431dc5c80c8252b",
        "f1fa54057f3aeb031d4a4af7674302de48d276e35b59d9087bf5f0a2d0713934",
    ]
    assert [sha256(x) for x in inputs[:3]] == [expected[0], expected[1], expected[1]]
    assets = [p for name in ("docs", "exports", "figures", "scripts", "tables", "_archive", "licob_rho006_exact_r1a")
              for p in (PROJECT / name).rglob("*")
              if p.is_file() and p != RECORD and "__pycache__" not in p.parts and p.suffix != ".zip"]
    rows = [(str(p.relative_to(PROJECT)), "package", p.stat().st_size, sha256(p)) for p in sorted(assets)]
    rows += [(str(p), "read-only reference", p.stat().st_size, sha256(p)) for p in inputs]
    tsv(RECORD, ("path", "scope", "bytes", "sha256"), rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance-only", action="store_true")
    args = parser.parse_args()
    if not args.provenance_only:
        OUT.mkdir(exist_ok=True)
        export_display_tables()
        export_plot_data()
        verify_rna_input()
    provenance()


if __name__ == "__main__":
    main()
