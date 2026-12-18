"""Check package integrity, analysis receipts and cross-format content."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "exports"
TABLE = ROOT / "tables"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def rows(name):
    with (TABLE / name).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def docx(path):
    with ZipFile(path) as package:
        word = ET.fromstring(package.read("word/document.xml"))
        footer = ET.fromstring(package.read("word/footer1.xml")) if "word/footer1.xml" in package.namelist() else None
        paragraph_texts = tuple("".join(node.text or "" for node in p.iter() if node.tag in (W + "t", M + "t"))
                                for p in word.iter(W + "p"))
    return word, footer, paragraph_texts


def pdf_text(path):
    return subprocess.run(["pdftotext", str(path), "-"], text=True, check=True, capture_output=True).stdout


def pdf_pages(path):
    info = subprocess.run(["pdfinfo", str(path)], text=True, check=True, capture_output=True).stdout
    return int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])


def verify_analysis():
    metrics = {}
    for stage in ("1", "2", "3", "45"):
        path = TABLE / f"v20_priority{stage}_receipt.json"
        receipt = json.loads(path.read_text())
        for name, expected in receipt["outputs"].items():
            assert digest(TABLE / name) == expected, name
        for name, expected in receipt["inputs"].items():
            asset = Path(name)
            if asset.parent.name == "scripts" and asset.name.startswith(("run_v20_", "v20_")):
                assert digest(ROOT / "scripts" / asset.name) == expected
        assert receipt["draws"] == 2000
        metrics[stage] = receipt["checks"]
    s8 = rows("H1V2_LICOB_DUAL_COMPLETE_S8.tsv")
    assert len(s8) == 108 and len({(r["study"], r["candidate"], r["comparator"]) for r in s8}) == 27
    expected = {"B2/5", "B3/5", "Bsimple/5", "N2/5"}
    assert {r["comparator"] for r in s8 if r["study"] == "LICOB" and r["candidate"] == "H1-v2-Dual-Best/5"} >= expected
    prior = rows("H1V2_PRIOR_OVERLAP_AUDIT.tsv")
    assert len({(r["task"], r["split"]) for r in prior}) == 64
    assert all(int(r["exact_count"]) == int(r["alias_count"]) == 0 for r in prior)
    assert metrics["1"]["e2_archived_paired_rows"] == 1872 and metrics["1"]["e2_matched_query_masks"] == 6
    assert metrics["1"]["e2_predictions_max_abs"] < 1e-10
    assert metrics["1"]["hcc_s8_max_abs"] < 1e-9
    assert [r["independent_groups"] for r in rows("H1V2_OUTER_RANDOM5_VS_SELECTED5_SUMMARY.tsv")
            if r["study"] == "Tier1-macro"] == ["938"] * 8
    seed = rows("H1V2_OUTER_RANDOM5_BY_SEED.tsv")
    assert len(seed) == 640 and {int(r["seed"]) for r in seed} == set(range(2001, 2021))
    assert metrics["2"]["refit_policies"] == 378 and metrics["2"]["archived_metrics_max_abs"] < 1e-9
    assert metrics["3"]["folds"] == 15 and metrics["3"]["fixed4_max_abs"] < 1e-6
    assert metrics["45"]["sk_metrics_max_abs"] < 1e-12
    assert metrics["45"]["archived_rho_max_abs"] < 1e-9 and metrics["45"]["new_model_fits"] == 0
    selective = rows("H1V2_POSTHOC_SELECTIVE_RANKING.tsv")
    assert {r["metric"] for r in selective} == {"z_ndcg_at_5", "z_precision_at_5", "top20_auroc", "top20_auprc"}
    assert len(rows("H1V2_POSTHOC_SELECTIVE_SUPPORT_BY_FOLD.tsv")) == 15
    assert {r["stratum"] for r in rows("H1V2_POSTHOC_MOA_STRATIFICATION.tsv")} == {
        "shared_target", "disjoint_annotated_target", "unannotated_target"}
    assert metrics["45"]["measured_doubling_time_matched"] == 27 and metrics["45"]["limore_total"] == 50
    return metrics


def verify_canonical_tex():
    from sync_paper_a_v20_typeset import MARKDOWN, TITLE, body, preamble

    text = MARKDOWN.read_text()
    title = TITLE.search(text)[1]
    manuscript, supplement = text.split("\n# Supplementary Information\n", 1)
    abstract, manuscript = manuscript.split("\n# Abstract\n", 1)[1].split("\n# 1. Introduction", 1)
    for asset, content, marker, is_supplement in (
        ("PaperA_NatureComms.tex", "# Introduction" + manuscript,
         "% ==================== INTRODUCTION ====================", False),
        ("PaperA_Supplementary_Information.tex", supplement,
         "% ==================== SUPPLEMENTARY METHODS ====================", True),
    ):
        path = EXPORT / asset
        expected = preamble(path, marker, title, abstract.split("\n---")[0], supplementary=is_supplement)
        expected += body(content, is_supplement) + "\n\n\\end{document}\n"
        assert path.read_text() == expected, asset


def verify_formats(build):
    verify_canonical_tex()
    assets = [EXPORT / name for name in ("PaperA_NatureComms_Typeset.pdf", "PaperA_Supplementary_Information.pdf",
                                         "PaperA_Manuscript_Submission.docx")]
    for path in assets:
        assert digest(path) == digest(path.with_stem(path.stem + "_v28")), path
    for name in ("PaperA_Manuscript_Source.md", "PaperA_NatureComms.tex", "PaperA_Supplementary_Information.tex", "style_docx.py"):
        assert "\u2014" not in (EXPORT / name).read_text(), name
    a, footer, paragraphs = docx(assets[2])
    _, _, original = docx(build / "unstyled.docx")
    # Style operations merge empty header cells. Text and inline math must be byte-identical.
    assert tuple(filter(None, paragraphs)) == tuple(filter(None, original))
    assert any("v28" in node.text for node in footer.iter(W + "t") if node.text)
    assert all("\u2014" not in p for p in paragraphs)
    # R2 check: Data availability and Code availability are peer unnumbered Heading2 sections in DOCX
    heading_styles = {}
    for p in a.iter(W + "p"):
        txt = "".join(node.text or "" for node in p.iter() if node.tag in (W + "t", M + "t")).strip()
        if txt in ("Data availability", "Code availability"):
            ps = p.find(f"{W}pPr/{W}pStyle")
            heading_styles[txt] = ps.get(W + "val") if ps is not None else None
        assert not txt.startswith(("4.5 Data availability", "4.6 Code availability")), txt
    assert heading_styles == {"Data availability": "Heading2", "Code availability": "Heading2"}, heading_styles
    assert any("Supplementary Table S12 |" in p and "λsel" in p for p in paragraphs)
    assert any("Supplementary Table S14 |" in p for p in paragraphs)
    assert any("Part C. Growth" in p and "MKI67" in p for p in paragraphs)
    word_tables = list(a.iter(W + "tbl"))
    for item in word_tables:
        width = item.find(f"{W}tblPr/{W}tblW")
        assert width.get(W + "w") == "5000" and width.get(W + "type") == "pct"
    assert len(word_tables) >= 23
    assert len(list(a.iter(M + "oMath"))) > 100 and len(list(a.iter(W + "drawing"))) == 10
    main, supplement = (pdf_text(path) for path in assets[:2])
    for text in (main, supplement, " ".join(paragraphs)):
        assert re.search(r"45\s*[-–−]\s*68", text), text[:100]
        assert not re.search(r"S115\s*[-–−]?\s*19|Section\s+4\.[13]|Fig\.\s*4[ab]\b", text)
    assert "0.1.1 S1." not in supplement and "0.1.2 S2." not in supplement and "0.1.3 S3." not in supplement
    assert "* Input features:" not in supplement and "* Family B" not in supplement
    si_tex = (EXPORT / "PaperA_Supplementary_Information.tex").read_text()
    assert "\n\n\\midrule\n\\endfirsthead" not in si_tex and "\n\n\\midrule\\endfirsthead" not in si_tex
    assert "27 paired contrasts" in " ".join(supplement.split())
    for title in ("S5", "S8", "S9", "S10", "S11", "S12", "S13", "S14"):
        assert title in supplement
    supp_compact = re.sub(r"\s+", "", supplement)
    assert "RNA_Gene_Axis_14421_LICOB.tsv" in supp_compact and "PAPER_A_V28_ARTIFACT_PROVENANCE.tsv" in supp_compact
    assert "PAPER_A_V26_NUMERIC_VERIFICATION_AUDIT.tsv" in supp_compact
    assert "Figure_S6_Per_Drug_B1_vs_Dual.tsv" in supp_compact and "Supplementary Fig. S6" in " ".join(supplement.split())
    for commit in ("fa64b59", "37d4f29", "6f6d843", "1912b5d"):
        assert commit in supplement, f"Missing commit {commit} in S3"
    assert "MKI67" in supplement and "KIF11" in supplement
    for text in (" ".join(main.split()), " ".join(paragraphs)):
        assert "0.4729" in text and "0.0540" in text and len(re.findall(r"\[To be completed prior to submission\]", text)) >= 4
        assert "viability measurements from two-dimensional cell cultures" in text
    assert "G1 execution copy" not in main and "v20_priority{" not in main and "Kuenzi" not in main
    assert "[6,7,46]" in " ".join(main.split()) and "[47]" in " ".join(main.split())
    # v25 checks (R01-R14)
    main_tex = (EXPORT / "PaperA_NatureComms.tex").read_text()
    assert "fig1_study_design.pdf" in main_tex, "Figure 1 must embed vector PDF in LaTeX"
    assert len(rows("Figure_4_Source_Data.tsv")) == 48
    assert len(rows("Figure_S6_Per_Drug_B1_vs_Dual.tsv")) == 200
    assert len(rows("PAPER_A_V26_NUMERIC_VERIFICATION_AUDIT.tsv")) == 9
    # v27 checks (A1-A4, B1, C1)
    assert "PASS*" not in main and "PASS*" not in supplement
    assert "Fail (" not in main and "Fail (" not in supplement
    assert "Stars mark" not in main and "Diamonds mark" in " ".join(main.split())
    assert "Criteria met" in main and "CI spans 0" in main and "CI below 0" in main
    assert "Criteria not met: P@5 / B1" in " ".join(main.split())
    assert "Criteria not met: <20% well savings" in " ".join(main.split())
    assert "Absolute performance (marginal 95% CIs)" in " ".join(main.split())
    assert "Paired differences (Dual" in " ".join(main.split())
    assert "Its per-drug advantage over B2 and its top-five advantage over gene expression alone remained uncertain." in " ".join(paragraphs)
    assert "had lower per-drug ρ and NDCG@5 than fixed Family A" in " ".join(paragraphs)
    assert "On within-sample ranking, the same matched contrast improved Precision@5" in " ".join(paragraphs)
    assert "0.5985" in " ".join(main.split()) and "0.5990" not in " ".join(main.split())
    assert "0.349" not in " ".join(main.split()) and "0.349" not in " ".join(supplement.split())
    assert "0.501" not in " ".join(supplement.split())
    assert "22 strict improvements" in " ".join(supplement.split())
    assert "97.1%" not in supplement and 'dev["x"][fit]' not in supplement
    assert "prespecified" not in main.lower()
    # R5 & A1-A2/B1-B2 checks: no first-mention post-hoc numbers in Discussion; topics introduced in Results and tabulated in SI
    disc_sec = re.split(r"\nDiscussion\n", main, maxsplit=1)[1]
    disc_sec = re.split(r"\nMethods\n", disc_sec, maxsplit=1)[0]
    res_sec = re.split(r"\nDiscussion\n", main, maxsplit=1)[0]
    for token in ("0.0395", "0.0165", "0.0676", "0.0551"):
        assert token not in disc_sec, f"Unexpected first-mention token {token} in Discussion"
        assert token in supplement, f"Missing {token} in Supplement"
    res_flat = " ".join(res_sec.split())
    for phrase in ("z-NDCG@5", "top-20% responder AUROC", "measured doubling time", "fixed Family A", "fixed Family D"):
        assert phrase in res_flat, f"Missing post-hoc topic {phrase} in Results"
    main_flat = re.sub(r"-\s+", "", " ".join(main.split()))
    disc_flat = re.sub(r"-\s+", "", " ".join(disc_sec.split()))
    assert "accounted for the pan-cancer gain" not in disc_flat
    word_flat = " ".join(paragraphs)
    assert "Measured doubling time was available for only 27 of the LIMORE lines analyzed here" in word_flat
    assert "The RNA proliferation score is an indirect proxy rather than a measured growth rate." in word_flat
    assert "Measured doubling time was available for only 27 of the LIMORE lines analyzed here" in main_flat
    assert "The RNA proliferation score is an indirect proxy rather than a measured growth rate." in main_flat
    # Check D01 & R03 ordering on linear Word DOCX reading order (pdftotext scrambles 2-column order)
    assert word_flat.index("In the pan-cancer aggregate, Dual improved") < word_flat.index("Retrospective analysis of viability measurements from 2D cell cultures")
    assert word_flat.index("In the exploratory HCC cohorts") < word_flat.index("Measured doubling time was available for only 27")
    assert word_flat.index("higher mean inner-validation NDCG@5 and per-drug") < word_flat.index("Across six exploratory drug-by-cohort evaluations")
    assert "Anchor budgets, tissue consistency, and modeling choices" in word_flat
    assert "bringing the within-cohort total to 6 of 12" in word_flat
    assert "E2 criteria" not in supplement
    # v28 checks (P0-1..P0-5, P1-1..P1-3, P2-1: direct prior work & neutral S1)
    main_norm = " ".join(main.split())
    supp_norm = " ".join(supplement.split())
    for tok in ("MinDrug", "Abdel-Rehim", "ScreenDL/ScreenAhead", "ScreenShot", "PPC", "CellHit"):
        assert tok in main_norm and tok in supp_norm, f"Missing prior work {tok}"
    assert "Direct comparison with prior studies is limited" not in main_norm
    assert "Contrast with Present Study" not in supp_norm and "Relationship to Present Evaluation" in supp_norm
    assert "1654 (2025)" in main_norm and "W143" in main_norm
    assert "NeurIPS 2026" in main_norm
    references = main.split("References", 1)[1]
    assert [int(v) for v in re.findall(r"^\s*(\d+)\.\s+", references, re.M)] == list(range(1, 48))
    # R1 & v28 check: every reference 1..47 is cited in strict sequential first-appearance order
    canon = (EXPORT / "PaperA_Manuscript_Source.md").read_text()
    pre_r, rest_r = canon.split("\n# References\n", 1)
    _, post_r = rest_r.split("\n# Supplementary Information\n", 1)
    cited = set()
    first_order = []
    for m in re.finditer(r"\[(\d+(?:[\s,–\-]+\d+)*)\]", pre_r):
        for part in m.group(1).split(","):
            part = part.strip()
            if "–" in part or "-" in part:
                lo_c, hi_c = re.split(r"[–\-]", part)
                ns = list(range(int(lo_c), int(hi_c) + 1))
            else:
                ns = [int(part)]
            for n in ns:
                cited.add(n)
                if n not in first_order:
                    first_order.append(n)
    assert set(range(1, 48)) <= cited, set(range(1, 48)) - cited
    assert first_order == list(range(1, 48)), first_order
    logs = [build / f"{name}.pass3.log" for name in ("PaperA_NatureComms", "PaperA_Supplementary_Information")]
    overflows = {}
    for path in logs:
        log = path.read_text()
        assert "Fatal error" not in log and "\n! " not in log, path
        values = [float(w) for w in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)]
        assert max(values, default=0) <= 5., (path, values)
        overflows[path.stem] = max(values, default=0.)
    return dict(main_pdf_pages=pdf_pages(assets[0]), supplement_pdf_pages=pdf_pages(assets[1]),
                word_tables=len(word_tables), word_omml_formulas=len(list(a.iter(M + "oMath"))), word_figures=10,
                max_overfull_pt=overflows, reference_count=47, canon_to_word_prose_parity=True, canonical_main_and_supplement_tex_parity=True,
                equal_versioned_aliases=True, sha256={path.name: digest(path) for path in assets})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps({"analysis": verify_analysis(), "formats": verify_formats(args.build_dir)}, indent=2))


if __name__ == "__main__":
    main()
