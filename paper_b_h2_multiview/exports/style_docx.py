"""Post-process pandoc-generated .docx to clean academic manuscript styling (booktabs tables, margins, typography, v15 footer)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
ET.register_namespace("w", W_NS)
ET.register_namespace("r", R_NS)


def qn(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def ensure_pPr_flag(p: ET.Element, flag: str) -> None:
    pPr = p.find(qn("pPr"))
    if pPr is None:
        pPr = ET.Element(qn("pPr"))
        p.insert(0, pPr)
    if pPr.find(qn(flag)) is None:
        ET.SubElement(pPr, qn(flag))


def set_row_keep_next(tr: ET.Element) -> None:
    for tc in tr.findall(qn("tc")):
        for p in tc.findall(qn("p")):
            ensure_pPr_flag(p, "keepNext")


def build_footer_xml(version_label: str = "v15") -> bytes:
    xml_str = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_NS}">
  <w:p>
    <w:pPr>
      <w:pBdr>
        <w:top w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>
      </w:pBdr>
      <w:jc w:val="right"/>
      <w:spacing w:before="60" w:after="0"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>
        <w:i/>
        <w:sz w:val="17"/>
        <w:szCs w:val="17"/>
        <w:color w:val="475569"/>
      </w:rPr>
      <w:t xml:space="preserve">Pre-Submission Manuscript Draft ({version_label})    |    Unsubmitted Draft    |    Page </w:t>
    </w:r>
    <w:fldSimple w:instr="PAGE">
      <w:r>
        <w:rPr>
          <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>
          <w:b/>
          <w:sz w:val="17"/>
          <w:szCs w:val="17"/>
          <w:color w:val="1B365D"/>
        </w:rPr>
        <w:t>1</w:t>
      </w:r>
    </w:fldSimple>
  </w:p>
</w:ftr>'''
    return xml_str.encode("utf-8")


def apply_fixed_col_widths(tbl: ET.Element, widths_dxa: list[int]) -> None:
    """Apply explicit proportional column widths (twips) to a table for balanced wrapping."""
    tblPr = tbl.find(qn("tblPr"))
    if tblPr is None:
        tblPr = ET.Element(qn("tblPr"))
        tbl.insert(0, tblPr)
    tblW = tblPr.find(qn("tblW"))
    if tblW is None:
        tblW = ET.SubElement(tblPr, qn("tblW"))
    tblW.set(qn("w"), str(sum(widths_dxa)))
    tblW.set(qn("type"), "dxa")
    old_lay = tblPr.find(qn("tblLayout"))
    if old_lay is not None:
        tblPr.remove(old_lay)
    lay = ET.SubElement(tblPr, qn("tblLayout"))
    lay.set(qn("type"), "fixed")

    old_grid = tbl.find(qn("tblGrid"))
    if old_grid is not None:
        tbl.remove(old_grid)
    grid = ET.Element(qn("tblGrid"))
    for wv in widths_dxa:
        gc = ET.SubElement(grid, qn("gridCol"))
        gc.set(qn("w"), str(wv))
    tbl_children = list(tbl)
    idx = tbl_children.index(tblPr) + 1
    tbl.insert(idx, grid)

    for tr in tbl.findall(qn("tr")):
        tcs = tr.findall(qn("tc"))
        if len(tcs) == len(widths_dxa):
            for tc, wv in zip(tcs, widths_dxa):
                tcPr = tc.find(qn("tcPr"))
                if tcPr is None:
                    tcPr = ET.Element(qn("tcPr"))
                    tc.insert(0, tcPr)
                tcW = tcPr.find(qn("tcW"))
                if tcW is None:
                    tcW = ET.SubElement(tcPr, qn("tcW"))
                tcW.set(qn("w"), str(wv))
                tcW.set(qn("type"), "dxa")


def style_docx(docx_path: Path) -> None:
    tmp_path = docx_path.with_suffix(".tmp.docx")
    footer_rid = "rIdFooterV15"
    with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        existing_names = set(zin.namelist())
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                ET.register_namespace("", CT_NS)
                root = ET.fromstring(data)
                if not any(el.get("PartName") == "/word/footer1.xml" for el in root.findall(f"{{{CT_NS}}}Override")):
                    ov = ET.SubElement(root, f"{{{CT_NS}}}Override")
                    ov.set("PartName", "/word/footer1.xml")
                    ov.set("ContentType", "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml")
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            elif item.filename == "word/_rels/document.xml.rels":
                ET.register_namespace("", REL_NS)
                root = ET.fromstring(data)
                if not any(el.get("Id") == footer_rid for el in root.findall(f"{{{REL_NS}}}Relationship")):
                    rel = ET.SubElement(root, f"{{{REL_NS}}}Relationship")
                    rel.set("Id", footer_rid)
                    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer")
                    rel.set("Target", "footer1.xml")
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            elif item.filename == "word/document.xml":
                root = ET.fromstring(data)
                body = root.find(qn("body"))
                if body is not None:
                    sect = body.find(qn("sectPr"))
                    if sect is not None:
                        pgMar = sect.find(qn("pgMar"))
                        if pgMar is None:
                            pgMar = ET.SubElement(sect, qn("pgMar"))
                        for attr, val in [("top", "1152"), ("bottom", "1152"), ("left", "1152"), ("right", "1152"), ("footer", "640")]:
                            pgMar.set(qn(attr), val)
                        if not any(el.get(f"{{{R_NS}}}id") == footer_rid for el in sect.findall(qn("footerReference"))):
                            fref = ET.Element(qn("footerReference"))
                            fref.set(qn("type"), "default")
                            fref.set(f"{{{R_NS}}}id", footer_rid)
                            sect.insert(0, fref)

                    # Keep table captions/part headers attached to tables, and figures attached to intact captions
                    for p in body.findall(qn("p")):
                        txt = "".join(t.text or "" for t in p.iter(qn("t"))).strip()
                        has_drawing = next(p.iter(qn("drawing")), None) is not None
                        if has_drawing:
                            ensure_pPr_flag(p, "keepNext")
                            pPr = p.find(qn("pPr"))
                            jc = pPr.find(qn("jc"))
                            if jc is None:
                                jc = ET.SubElement(pPr, qn("jc"))
                            jc.set(qn("val"), "center")
                        elif txt.startswith(("Figure ", "Supplementary Figure ", "Supplementary Fig. ")):
                            ensure_pPr_flag(p, "keepLines")
                        elif txt.startswith(("Table ", "Supplementary Table ", "Part A:", "Part B:", "Part C:")):
                            ensure_pPr_flag(p, "keepNext")
                            ensure_pPr_flag(p, "keepLines")

                    # Style every table with clean navy header shading, crisp borders, and compact readable font
                    for tbl in body.iter(qn("tbl")):
                        tblPr = tbl.find(qn("tblPr"))
                        if tblPr is None:
                            tblPr = ET.Element(qn("tblPr"))
                            tbl.insert(0, tblPr)
                        tblW = tblPr.find(qn("tblW"))
                        if tblW is None:
                            tblW = ET.SubElement(tblPr, qn("tblW"))
                        tblW.set(qn("w"), "5000")
                        tblW.set(qn("type"), "pct")
                        old_b = tblPr.find(qn("tblBorders"))
                        if old_b is not None:
                            tblPr.remove(old_b)
                        borders = ET.SubElement(tblPr, qn("tblBorders"))
                        for side, val, sz, col in [
                            ("top", "single", "12", "1B365D"),
                            ("bottom", "single", "12", "1B365D"),
                            ("insideH", "single", "4", "D1D5DB"),
                            ("left", "none", "0", "auto"),
                            ("right", "none", "0", "auto"),
                            ("insideV", "none", "0", "auto"),
                        ]:
                            el = ET.SubElement(borders, qn(side))
                            el.set(qn("val"), val)
                            el.set(qn("sz"), sz)
                            el.set(qn("space"), "0")
                            el.set(qn("color"), col)
                        old_lay = tblPr.find(qn("tblLayout"))
                        if old_lay is not None:
                            tblPr.remove(old_lay)
                        lay = ET.SubElement(tblPr, qn("tblLayout"))
                        lay.set(qn("type"), "autofit")

                        rows = tbl.findall(qn("tr"))
                        ncols = max((len(r.findall(qn("tc"))) for r in rows), default=0)
                        hdr_txts = ["".join(t.text or "" for t in c.iter(qn("t"))).strip()
                                    for c in (rows[0].findall(qn("tc")) if rows else [])]
                        h0 = hdr_txts[0] if hdr_txts else ""
                        h1 = hdr_txts[1] if len(hdr_txts) > 1 else ""

                        is_table_1 = (ncols == 6 and h0 == "Cohort / Regime")
                        is_table_2 = (ncols == 6 and h0 == "Model / Analysis")
                        is_table_s1 = (ncols == 5 and h0 == "Manuscript Name")
                        is_table_s3a = (ncols == 11 and h0 == "Model")
                        is_table_s3b = (ncols == 6 and h0.startswith("CrossScreen Strict Refit"))
                        is_table_s5a = (ncols == 12 and h0 == "Panel (n)")
                        is_table_s5b = (ncols == 13 and h0.startswith("HCC Panel"))
                        is_table_s5c = (ncols == 5 and h0 == "HCC Cohort")
                        is_table_s6 = (ncols == 6 and h0 == "Screen")
                        is_table_s7a = (ncols == 7 and h0 == "Split / Family Group")
                        is_table_s7b = (ncols == 4 and h0 == "Held/core68 Macro Model" and h1 == "Evaluator")
                        is_table_s8a = (ncols == 6 and h0 == "Double-Cold Model / Policy")
                        is_table_s8b = (ncols == 6 and h0.startswith("Advancement Criterion"))
                        is_table_s9 = (ncols == 7 and h0 == "Cohort (Supp.)")
                        is_table_s10 = (ncols == 4 and h0 == "Audit Track / Study")

                        old_m = tblPr.find(qn("tblCellMar"))
                        if old_m is not None:
                            tblPr.remove(old_m)
                        cm = ET.SubElement(tblPr, qn("tblCellMar"))
                        pad_lr = "40" if ncols >= 10 else ("50" if ncols >= 8 else "72")
                        pad_tb = "32" if (is_table_s6 or ncols >= 10) else "46"
                        for side, wv in [("top", pad_tb), ("bottom", pad_tb), ("left", pad_lr), ("right", pad_lr)]:
                            el = ET.SubElement(cm, qn(side))
                            el.set(qn("w"), wv)
                            el.set(qn("type"), "dxa")

                        font_hp = "13" if ncols >= 11 else ("14" if ncols >= 8 else "16")
                        for r_idx, tr in enumerate(rows):
                            is_hdr = (r_idx == 0)
                            trPr = tr.find(qn("trPr"))
                            if trPr is None:
                                trPr = ET.Element(qn("trPr"))
                                tr.insert(0, trPr)
                            if trPr.find(qn("cantSplit")) is None:
                                ET.SubElement(trPr, qn("cantSplit"))
                            if is_hdr and trPr.find(qn("tblHeader")) is None:
                                ET.SubElement(trPr, qn("tblHeader"))
                            tcs = tr.findall(qn("tc"))
                            cell_txts = ["".join(t.text or "" for t in c.iter(qn("t"))).strip() for c in tcs]
                            is_subhdr_full = (
                                not is_hdr
                                and len(tcs) >= 2
                                and cell_txts[0] != ""
                                and all(x == "" for x in cell_txts[1:])
                            )
                            is_subhdr_split = (
                                not is_hdr
                                and not is_subhdr_full
                                and len(tcs) >= 4
                                and cell_txts[0] != ""
                                and all(x == "" for x in cell_txts[1:-1])
                                and cell_txts[-1] != ""
                            )
                            is_subhdr_s5a = (
                                is_table_s5a
                                and not is_hdr
                                and cell_txts[0].startswith("Internal Drug-Cold")
                            )
                            is_subhdr = is_subhdr_full or is_subhdr_split or is_subhdr_s5a
                            if is_subhdr_full:
                                span_n = len(tcs)
                                tc0_pr = tcs[0].find(qn("tcPr"))
                                if tc0_pr is None:
                                    tc0_pr = ET.Element(qn("tcPr"))
                                    tcs[0].insert(0, tc0_pr)
                                gs = tc0_pr.find(qn("gridSpan"))
                                if gs is None:
                                    gs = ET.SubElement(tc0_pr, qn("gridSpan"))
                                gs.set(qn("val"), str(span_n))
                                for extra_tc in tcs[1:]:
                                    tr.remove(extra_tc)
                                tcs = tr.findall(qn("tc"))
                            elif is_subhdr_split:
                                span_n = len(tcs) - 1
                                tc0_pr = tcs[0].find(qn("tcPr"))
                                if tc0_pr is None:
                                    tc0_pr = ET.Element(qn("tcPr"))
                                    tcs[0].insert(0, tc0_pr)
                                gs = tc0_pr.find(qn("gridSpan"))
                                if gs is None:
                                    gs = ET.SubElement(tc0_pr, qn("gridSpan"))
                                gs.set(qn("val"), str(span_n))
                                for extra_tc in tcs[1:-1]:
                                    tr.remove(extra_tc)
                                tcs = tr.findall(qn("tc"))
                            for tc in tcs:
                                if is_subhdr:
                                    for p in tc.findall(qn("p")):
                                        ensure_pPr_flag(p, "keepNext")
                                tcPr = tc.find(qn("tcPr"))
                                if tcPr is None:
                                    tcPr = ET.Element(qn("tcPr"))
                                    tc.insert(0, tcPr)
                                if ncols >= 8:
                                    tcW = tcPr.find(qn("tcW"))
                                    if tcW is not None:
                                        tcPr.remove(tcW)
                                old_shd = tcPr.find(qn("shd"))
                                if old_shd is not None:
                                    tcPr.remove(old_shd)
                                if is_hdr:
                                    shd = ET.SubElement(tcPr, qn("shd"))
                                    shd.set(qn("val"), "clear")
                                    shd.set(qn("color"), "auto")
                                    shd.set(qn("fill"), "1B365D")
                                elif is_subhdr:
                                    shd = ET.SubElement(tcPr, qn("shd"))
                                    shd.set(qn("val"), "clear")
                                    shd.set(qn("color"), "auto")
                                    shd.set(qn("fill"), "EBF1F6")
                                elif r_idx % 2 == 0:
                                    shd = ET.SubElement(tcPr, qn("shd"))
                                    shd.set(qn("val"), "clear")
                                    shd.set(qn("color"), "auto")
                                    shd.set(qn("fill"), "F8FAFC")
                                for run in tc.iter(qn("r")):
                                    rPr = run.find(qn("rPr"))
                                    if rPr is None:
                                        rPr = ET.Element(qn("rPr"))
                                        run.insert(0, rPr)
                                    for tag_sz in ("sz", "szCs"):
                                        el = rPr.find(qn(tag_sz))
                                        if el is None:
                                            el = ET.SubElement(rPr, qn(tag_sz))
                                        el.set(qn("val"), font_hp)
                                    if is_hdr:
                                        if rPr.find(qn("b")) is None:
                                            ET.SubElement(rPr, qn("b"))
                                        col_el = rPr.find(qn("color"))
                                        if col_el is None:
                                            col_el = ET.SubElement(rPr, qn("color"))
                                        col_el.set(qn("val"), "FFFFFF")

                        # Apply balanced custom widths (sum = 9,920 twips)
                        if is_table_1:
                            apply_fixed_col_widths(tbl, [1840, 1420, 1660, 1300, 1460, 2240])
                        elif is_table_2:
                            apply_fixed_col_widths(tbl, [1960, 1860, 900, 980, 980, 3240])
                        elif is_table_s1:
                            apply_fixed_col_widths(tbl, [1500, 1520, 960, 1060, 4880])
                        elif is_table_s3a:
                            apply_fixed_col_widths(tbl, [1220, 900, 830, 830, 830, 830, 830, 830, 830, 830, 1160])
                        elif is_table_s3b:
                            apply_fixed_col_widths(tbl, [2320, 880, 880, 920, 1520, 3400])
                        elif is_table_s5a:
                            apply_fixed_col_widths(tbl, [1380, 740, 680, 680, 680, 680, 960, 720, 720, 720, 820, 1140])
                        elif is_table_s5b:
                            apply_fixed_col_widths(tbl, [960, 660, 710, 710, 710, 710, 860, 760, 760, 760, 780, 770, 770])
                        elif is_table_s5c:
                            apply_fixed_col_widths(tbl, [1420, 1560, 920, 1020, 5000])
                        elif is_table_s6:
                            apply_fixed_col_widths(tbl, [1180, 1240, 2060, 2060, 880, 2500])
                        elif is_table_s7a:
                            apply_fixed_col_widths(tbl, [1900, 900, 1220, 1180, 1200, 1180, 2340])
                        elif is_table_s7b:
                            apply_fixed_col_widths(tbl, [2420, 1200, 2100, 4200])
                        elif is_table_s8a:
                            apply_fixed_col_widths(tbl, [2240, 1000, 1000, 1040, 1040, 3600])
                        elif is_table_s8b:
                            apply_fixed_col_widths(tbl, [2640, 2480, 1200, 1200, 1200, 1200])
                        elif is_table_s9:
                            apply_fixed_col_widths(tbl, [1300, 1940, 1140, 1660, 1660, 900, 1320])

                        # Keep compact tables intact; for Table 2 keep all of Part B intact (archived/strict-refit pairs never split);
                        # for Table S5 Part A keep the entire Part A block intact with its caption & Part A header.
                        if is_table_2:
                            if len(rows) >= 2:
                                set_row_keep_next(rows[0])
                            part_b_idx = next(
                                (i for i, tr in enumerate(rows)
                                 if "".join(t.text or "" for t in tr.iter(qn("t"))).strip().startswith("Part B:")),
                                None,
                            )
                            if part_b_idx is not None:
                                for r_k in range(part_b_idx, len(rows) - 1):
                                    set_row_keep_next(rows[r_k])
                        elif is_table_s5a:
                            for r_k in range(len(rows) - 1):
                                set_row_keep_next(rows[r_k])
                        elif is_table_s10:
                            if len(rows) >= 2:
                                set_row_keep_next(rows[0])
                        elif len(rows) <= 8:
                            for r_k in range(len(rows) - 1):
                                set_row_keep_next(rows[r_k])
                        elif len(rows) >= 2:
                            set_row_keep_next(rows[0])

                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            elif item.filename == "word/styles.xml":
                root = ET.fromstring(data)
                for st in root.findall(qn("style")):
                    sid = st.get(qn("styleId"), "")
                    rPr = st.find(qn("rPr"))
                    pPr = st.find(qn("pPr"))
                    if sid == "Normal":
                        if rPr is None:
                            rPr = ET.SubElement(st, qn("rPr"))
                        rFonts = rPr.find(qn("rFonts"))
                        if rFonts is None:
                            rFonts = ET.SubElement(rPr, qn("rFonts"))
                        for attr in ("ascii", "hAnsi", "cs"):
                            rFonts.set(qn(attr), "Calibri")
                        for tag_sz in ("sz", "szCs"):
                            el = rPr.find(qn(tag_sz))
                            if el is None:
                                el = ET.SubElement(rPr, qn(tag_sz))
                            el.set(qn("val"), "21")  # 10.5pt
                        if pPr is None:
                            pPr = ET.SubElement(st, qn("pPr"))
                        sp = pPr.find(qn("spacing"))
                        if sp is None:
                            sp = ET.SubElement(pPr, qn("spacing"))
                        sp.set(qn("line"), "276")
                        sp.set(qn("lineRule"), "auto")
                        sp.set(qn("after"), "120")
                    elif sid in ("Title", "Heading1", "Heading2", "Heading3"):
                        if rPr is None:
                            rPr = ET.SubElement(st, qn("rPr"))
                        col_el = rPr.find(qn("color"))
                        if col_el is None:
                            col_el = ET.SubElement(rPr, qn("color"))
                        col_el.set(qn("val"), "008075" if sid == "Heading2" else "1B365D")
                        if rPr.find(qn("b")) is None:
                            ET.SubElement(rPr, qn("b"))
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, data)
        if "word/footer1.xml" not in existing_names:
            zout.writestr("word/footer1.xml", build_footer_xml("v15"))
    shutil.move(tmp_path, docx_path)
    print("STYLED DOCX:", docx_path)


if __name__ == "__main__":
    style_docx(Path(sys.argv[1]))
