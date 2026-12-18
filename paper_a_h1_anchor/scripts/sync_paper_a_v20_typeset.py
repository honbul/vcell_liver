"""Typeset both PDF sources from the canonical Word/Markdown content using Pandoc."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "exports"
MARKDOWN = EXPORTS / "PaperA_Manuscript_Source.md"
TITLE = re.compile(r'^title: "(.*)"$', re.M)
NOTE = re.compile(r"^\*(?:Note\b|\\\*Target labels|\\\*In LIMORE|Abbreviations\b)", re.I)
HEADER = {
    "Figure": re.compile(r"^\*\*(Figure [1-4]) \|\s*"),
    "Supplementary Fig.": re.compile(r"^\*\*(Supplementary Fig\. S[1-6]) \|\s*"),
    "Table": re.compile(r"^\*\*((?:Supplementary )?Table S?\d+(?: \(continued\))?) \|\s*"),
}
UNICODE = r"""
% Word/Pandoc text symbols shared with the Markdown source
\usepackage{xurl}
\urlstyle{tt}
\renewcommand\UrlFont{\normalfont\ttfamily}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{03C1}{\ensuremath{\rho}}
\DeclareUnicodeCharacter{03B1}{\ensuremath{\alpha}}
\DeclareUnicodeCharacter{03BB}{\ensuremath{\lambda}}
\DeclareUnicodeCharacter{0394}{\ensuremath{\Delta}}
\DeclareUnicodeCharacter{03BC}{\ensuremath{\mu}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\ge}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\le}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2208}{\ensuremath{\in}}
\DeclareUnicodeCharacter{2229}{\ensuremath{\cap}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{2032}{\ensuremath{^{\prime}}}
\DeclareUnicodeCharacter{2260}{\ensuremath{\ne}}
\DeclareUnicodeCharacter{00B7}{\ensuremath{\cdot}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
"""


def _format_code_spans(tex):
    """Render long paths/filenames with upright breakable \\nolinkurl and short tokens with upright \\texttt."""
    def repl(m):
        inner = m.group(1)
        raw = (inner.replace(r"\_", "_")
                    .replace(r"\textasciitilde{}", "~")
                    .replace(r"\textbackslash{}", "\\")
                    .replace(r"\-", "-"))
        if ("/" in raw or "_" in raw or "*" in raw or len(raw) > 14) and ("\\" not in raw) and ("{" not in raw) and ("}" not in raw):
            return r"{\normalfont\ttfamily\nolinkurl{" + raw + "}}"
        return r"\textup{\texttt{" + inner + "}}"
    return re.sub(r"\\texttt\{([^{}]*)\}", repl, tex)


def latex(source):
    out = subprocess.run(["pandoc", "-f", "markdown-implicit_figures", "-t", "latex", "--wrap=none"],
                         input=source, text=True, check=True, capture_output=True).stdout.rstrip()
    return _format_code_spans(out)


def contents_line(cells):
    return " & ".join(cells) + r" \\"


def cells(line):
    return [s.strip().replace(r"\|", "|") for s in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def widths(tag, heading, count):
    if count == 5:
        if tag == "Table 2":
            return [.26, .115, .205, .205, .215]
        if heading == "Family":
            return [.09, .22, .24, .19, .26]
        if "Recent" in heading or "Published" in heading:
            return [.22, .19, .19, .19, .21]
        return [.27, .1825, .1825, .1825, .1825]
    if count == 8:
        if tag == "Supplementary Table S13":
            return [.16, .12, .12, .105, .12, .135, .12, .12]
        return [.169] + [.118714285714] * 7
    if count == 7:
        if tag == "Supplementary Table S10":
            return [.10, .115, .18, .105, .10, .20, .20]
        if tag == "Supplementary Table S6":
            return [.170, .142, .142, .142, .142, .172, .090]
        return [.22] + [.13] * 6
    if count == 6:
        if tag == "Table 2":
            return [.225, .105, .185, .185, .195, .105]
        if tag == "Supplementary Table S1":
            return [.155, .165, .145, .185, .160, .190]
        if tag == "Supplementary Table S14":
            return [.16, .14, .16, .18, .18, .18]
        return [.27] + [.146] * 5
    if count == 4:
        if tag == "Supplementary Methods" and heading == "Cohort":
            return [.16, .27, .42, .15]
        return [.19, .29, .34, .18]
    if count == 3:
        return [.25, .35, .40]
    return [.32] + [.68 / (count - 1)] * (count - 1)


def table_markup(lines, tag, main):
    headers = cells(lines[0])
    body = [cells(row) for row in lines[2:]]
    assert all(len(row) == len(headers) for row in body), (tag, headers, [r for r in body if len(r) != len(headers)])
    n = len(headers)
    portions = widths(tag, headers[0], n)
    assert abs(sum(portions) - 1.) < 1e-8
    colspec = "".join((r">{\raggedright\arraybackslash}p" if c == 0 or tag == "Supplementary Table S1" or tag.startswith("Supplementary Table S1 ") or n == 3
                       else r">{\centering\arraybackslash}p") +
                      "{\\dimexpr" + f"{fraction:.6f}\\textwidth-2\\tabcolsep\\relax" + "}"
                      for c, fraction in enumerate(portions))
    # Render the table in one Pandoc process while keeping cells isolated.
    values = list(dict.fromkeys(s for row in (headers, *body) for s in row if s))
    named = {}
    blocks = []
    for i, value in enumerate(values):
        key = f"PAPERAUNIQUECELL{i:04}END"
        named[value] = key
        text = re.sub(r"(?<=\d) (\[(?=[+−\-]?\d+\.\d))", r" \\newline{} \1", value) if n >= 5 else value
        blocks.append(key + "\n\n" + text)
    translation = latex("\n\n".join(blocks))
    chunks = re.split(r"(PAPERAUNIQUECELL\d{4}END)\n\n", translation)[1:]
    rendered = {key: content.strip() for key, content in zip(chunks[::2], chunks[1::2])}
    assert len(rendered) == len(values), (tag, len(rendered), len(values))
    text_cell = lambda s: rendered[named[s]] if s else ""

    header = contents_line([r"\textbf{" + text_cell(s) + "}" for s in headers])
    sized = r"\fontsize{7.0}{8.65}\selectfont" if main else (r"\fontsize{7.0}{8.4}\selectfont" if tag in ("Supplementary Table S1", "Supplementary Table S14") else r"\fontsize{7.35}{9.1}\selectfont")
    stretch = "1.12" if tag in ("Supplementary Table S1", "Supplementary Table S14") else "1.22"
    style = [r"\begingroup", sized, r"\setlength{\tabcolsep}{2.5pt}", rf"\renewcommand{{\arraystretch}}{{{stretch}}}"]
    if main:
        style += [r"\begin{tabular}{" + colspec + "}", r"\toprule", header, r"\midrule"]
    else:
        style += [r"\setlength{\LTpre}{2pt}\setlength{\LTpost}{4pt}",
                  r"\begin{longtable}{" + colspec + "}",
                  r"\toprule",
                  header,
                  r"\midrule",
                  r"\endfirsthead",
                  r"\multicolumn{" + str(n) + r"}{l}{\textit{" + tag.removesuffix(" (continued)") + r" continued}} \\",
                  r"\toprule",
                  header,
                  r"\midrule",
                  r"\endhead",
                  r"\midrule",
                  r"\endfoot",
                  r"\bottomrule",
                  r"\endlastfoot"]
    for i, row in enumerate(body):
        if row[0] and not any(row[1:]):
            title = text_cell(row[0])
            width = r"p{\dimexpr\textwidth-2\tabcolsep\relax}"
            style.append(r"\rowcolor{ncbg}\multicolumn{" + str(n) + "}{" + width + "}{" + title + r"} \\*")
        else:
            color = r"\rowcolor{ncrow}" if i % 2 == 0 else ""
            style.append(color + contents_line([text_cell(s) for s in row]).rstrip())
    style.extend([r"\bottomrule\end{tabular}" if main else r"\end{longtable}", r"\endgroup"])
    return "\n".join(style)


def figure(file, caption, supplementary):
    # Do not float supplementary figures across their neighboring captions.
    pattern = HEADER["Supplementary Fig." if supplementary else "Figure"]
    name = pattern.match(caption)[1]
    text = pattern.sub("**", caption)
    if supplementary:
        return (r"\noindent\begin{minipage}{\textwidth}\centering\includegraphics[width=.95\textwidth,height=.57\textheight,keepaspectratio]{"
                + file + r"}\par\smallskip" + "\n" + r"{\footnotesize\raggedright\textbf{" + name
                + r" | }" + latex(text) + r"\par}\end{minipage}\par\medskip")
    return (r"\begin{figure*}[t]" + "\n" + r"\centering" + "\n"
            + r"\includegraphics[width=.97\textwidth,height=.75\textheight,keepaspectratio]{" + file + "}"
            + "\n" + r"\caption{" + latex(text) + "}" + "\n" + r"\end{figure*}")


def body(source, supplementary):
    items = source.strip().splitlines()
    blocks, prose = [], []
    tag = "Supplementary Methods"

    def push():
        if prose:
            val = "\n".join(prose).strip()
            if val:
                blocks.append(latex(val))
            prose.clear()

    i = 0
    while i < len(items):
        line = items[i].strip()
        fig = re.fullmatch(r"!\[\]\(([^)]+)\.png\)", line)
        tab = HEADER["Table"].match(line)
        if fig:
            push()
            j = i + 1
            while not items[j].strip():
                j += 1
            name = fig[1] + ".pdf"
            if not (EXPORTS / name).is_file():
                name = fig[1] + ".png"
            blocks.append(figure(name, items[j], supplementary))
            i = j + 1
            continue
        if tab:
            push()
            tag = tab[1]
            if not supplementary:
                blocks.extend((r"\begin{table*}[t]", r"\centering", r"\caption{" + latex(HEADER["Table"].sub("**", line)) + "}"))
            else:
                # Look ahead to see if Part A immediately follows the caption
                nxt = i + 1
                while nxt < len(items) and not items[nxt].strip():
                    nxt += 1
                has_part_a = nxt < len(items) and bool(re.match(r"^\*Part A[.:]", items[nxt].strip()))
                space = 20 if has_part_a else 14
                blocks.append(r"\par\medskip\Needspace{" + str(space) + r"\baselineskip}" + "\n"
                              + r"\noindent{\footnotesize " + latex(line) + r"\par}\nopagebreak[4]")
            i += 1
            continue
        if line.startswith("|") and i+1 < len(items) and re.match(r"^\s*\|\s*:?-{2,}", items[i+1]):
            push()
            j = i + 2
            while j < len(items) and items[j].lstrip().startswith("|"):
                j += 1
            blocks.append(table_markup(items[i:j], tag, not supplementary))
            if not supplementary:
                skipped = j
                while skipped < len(items) and not items[skipped].strip():
                    skipped += 1
                if skipped < len(items) and NOTE.match(items[skipped]):
                    blocks.append(r"\par\smallskip{\footnotesize\raggedright " + latex(items[skipped]) + r"\par}")
                    j = skipped + 1
                blocks.append(r"\end{table*}")
            i = j
            continue
        if supplementary and re.match(r"^\*Part [A-C][.:]", line):
            push()
            if re.match(r"^\*Part A[.:]", line):
                blocks.append(r"\par\smallskip\nopagebreak[4]\noindent " + latex(line) + r"\par\nopagebreak[4]")
            else:
                blocks.append(r"\par\medskip\Needspace{12\baselineskip}\noindent " + latex(line) + r"\par\nopagebreak[4]")
            i += 1
            continue
        if line.startswith("#") and not supplementary:
            line = re.sub(r"^(#+) (?:\d+\.)+\d*\s*", r"\1 ", line)
        if line == "# Results" and not supplementary:
            push()
            blocks.append(r"\Needspace{6\baselineskip}")
        if line.startswith("# ") and line == "# References":
            push()
            blocks.append(r"\FloatBarrier\newpage\footnotesize")
        if line.startswith("### Code availability"):
            line = line[1:]
        if line != "---":
            prose.append(line)
        i += 1
    push()
    return "\n\n".join(blocks)


def preamble(path, marker, title, initial, supplementary=False):
    original = path.read_text().split(marker)[0]
    # Strip an earlier generated preamble block before rebuilding.
    old = "% Word/Pandoc text symbols shared with the Markdown source"
    if old in original:
        start = original.index(old)
        end = original.index(r"\begin{document}", start)
        original = original[:start].rstrip() + "\n\n" + original[end:]
    updated = re.sub(r"Functional anchor measurements augment transcriptomic drug response prediction in retrospective cancer screens|"
                     r"Five functional anchors improve per-drug sensitivity ranking in retrospective in vitro cancer screens",
                     title, original)
    updated = updated.replace("v19", "v28").replace("v20", "v28").replace("v21", "v28").replace("v22", "v28").replace("v23", "v28").replace("v24", "v28").replace("v25", "v28").replace("v26", "v28").replace("v27", "v28")
    updated = updated.replace("Figures S1--S4, and Tables S1--S10", "Figures S1--S6, and Tables S1--S14")
    updated = updated.replace("Figures S1--S5, and Tables S1--S13", "Figures S1--S6, and Tables S1--S14")
    updated = updated.replace("Figures S1--S5, and Tables S1--S14", "Figures S1--S6, and Tables S1--S14")
    updated = updated.replace(r"\hspace{4pt}OPEN\hspace{4pt}", r"\hspace{4pt}DRAFT\hspace{4pt}")
    more = ""
    if supplementary:
        more = "\n" + r"\usepackage{longtable,needspace}" + "\n" + r"\setcounter{secnumdepth}{0}" + "\n"
    doc_start = updated.index(r"\begin{document}")
    updated = updated[:doc_start].rstrip() + "\n\n" + UNICODE.strip() + more + "\n" + updated[doc_start:]
    if not supplementary:
        begin = updated.index(r"\selectfont\bfseries", updated.index(r"\begin{tcolorbox}")) + len(r"\selectfont\bfseries")
        end = updated.index(r"\end{tcolorbox}", begin)
        updated = updated[:begin] + "\n" + latex(initial) + "}\n  " + updated[end:]
    return updated.rstrip() + "\n\n" + marker + "\n"


def main():
    doc = MARKDOWN.read_text()
    title = TITLE.search(doc)[1]
    main, si = doc.split("\n# Supplementary Information\n", 1)
    abstract, main = main.split("\n# Abstract\n", 1)[1].split("\n# 1. Introduction", 1)
    main = "# Introduction" + main
    for path, section, marker, supp in (
        (EXPORTS / "PaperA_NatureComms.tex", main, "% ==================== INTRODUCTION ====================", False),
        (EXPORTS / "PaperA_Supplementary_Information.tex", si, "% ==================== SUPPLEMENTARY METHODS ====================", True),
    ):
        source = preamble(path, marker, title, abstract.split("\n---")[0], supplementary=supp)
        source += body(section, supp) + "\n\n\\end{document}\n"
        assert "\u2014" not in source
        path.write_text(source)


if __name__ == "__main__":
    main()
