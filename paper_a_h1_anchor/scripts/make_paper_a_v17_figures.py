"""Generate v17 updated figures for Paper A v17:
- figures/fig1_study_design.png: pixel-clean vector-crisp updates clarifying:
  * Panel a Stage 2: 'Baseline Gene Expression' (replacing 'Basal RNA')
  * Panel a Stage 3: 'Unmeasured Query Responses (Fixed Q)' (replacing 'Held-Out Query Drugs (Fixed Q)')
  * Panel b Card 2: retains 'Dose-Response Curve' (from v15)
  * Panel b Card 3: explicitly separates within-cohort evaluations
    (LIMORE 50 2D lines, Q = 60; LICOB 38 donors, Q = 68) from
    LIMORE -> LICOB source-only transfer (53 shared drugs, Q = 45;
    0 target training donors + K = 5 test-donor anchors).
- figures/fig4_hcc_endpoints_and_tkis.{pdf,png}: gives the right-aligned purple
  '+0.048 [+0.008, +0.088]' LIMORE Dual-Anchor P@5 callout extra right-margin
  breathing room inside the axes boundary (xlim=(-0.096, 0.118)).
- Preserves unchanged figures (fig2, fig3, figS1-figS4) verbatim from figures_v14/.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "axes.edgecolor": "#2B2D42",
    "xtick.color": "#2B2D42",
    "ytick.color": "#2B2D42",
    "text.color": "#1F2937",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#2B4C7E"
CORAL = "#D94A38"
TEAL = "#00897B"
VIOLET = "#6C5B7B"
SLATE = "#64748B"
GRID = "#E5E7EB"
CHARCOAL = "#1F2937"
BG_SOFT = "#F8FAFC"

ROOT = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_a_h1_posthoc")
H1_SCORE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h1_v2/score-a")
POST_DIR = ROOT / "tables"
V14_DIR = ROOT / "_archive/figures/figures_v14"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.65, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, letter: str, x: float = -0.15, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=14.0, fontweight="bold",
            color=CHARCOAL, va="bottom", ha="left")


def _pick_fonts() -> tuple[str, str]:
    reg_cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    bold_cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    reg = next((p for p in reg_cands if Path(p).exists()), None)
    bold = next((p for p in bold_cands if Path(p).exists()), None)
    if reg is None or bold is None:
        import matplotlib.font_manager as fm
        reg = reg or fm.findfont("DejaVu Sans")
        bold = bold or fm.findfont("DejaVu Sans:weight=bold")
    return reg, bold


def _render_centered_lines(
    im: Image.Image,
    arr_orig: np.ndarray,
    box: tuple[int, int, int, int],
    lines: list[tuple[str, str, int, tuple[int, int, int], int]],
    bg_strip_rows: tuple[tuple[int, int], ...] | None = None,
    fill_rgb: tuple[int, int, int] | None = None,
    pill: dict | None = None,
) -> None:
    """Erase `box` seamlessly and draw 4x-supersampled antialiased centered text lines."""
    x0, y0, x1, y1 = box
    arr = np.array(im)
    if fill_rgb is not None:
        arr[y0:y1, x0:x1] = np.array(fill_rgb, dtype=np.uint8)
    elif bg_strip_rows is not None:
        samples = np.vstack([arr_orig[r0:r1, x0:x1] for r0, r1 in bg_strip_rows])
        bg_col = np.median(samples, axis=0).astype(np.uint8)
        arr[y0:y1, x0:x1] = bg_col[None, :, :]
    else:
        arr[y0:y1, x0:x1] = 255
    im_clean = Image.fromarray(arr)

    scale = 4
    box_w, box_h = x1 - x0, y1 - y0
    crop = im_clean.crop((x0, y0, x1, y1)).resize((box_w * scale, box_h * scale), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(crop)

    if pill is not None:
        px0, py0, px1, py1 = pill["rect"]
        draw.rounded_rectangle(
            [(px0 - x0) * scale, (py0 - y0) * scale, (px1 - x0) * scale, (py1 - y0) * scale],
            radius=pill.get("radius", 12) * scale,
            fill=pill["fill"],
            outline=pill["outline"],
            width=max(1, int(pill.get("width", 1) * scale)),
        )

    for text, font_path, fsize, color, cy_abs in lines:
        font = ImageFont.truetype(font_path, size=int(fsize * scale))
        bb = draw.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        cx_abs = pill["cx"] if (pill is not None and "cx" in pill) else 0.5 * (x0 + x1)
        tx = (cx_abs - x0) * scale - tw / 2.0 - bb[0]
        ty = (cy_abs - y0) * scale - th / 2.0 - bb[1]
        assert tx >= 2 * scale and (tx + tw) <= (box_w - 2) * scale, (
            f"Horizontal text clip for '{text}': tx={tx/scale:.1f}, tw={tw/scale:.1f}, box_w={box_w}"
        )
        draw.text((tx, ty), text, fill=color, font=font)

    patch_final = crop.resize((box_w, box_h), Image.Resampling.LANCZOS)
    im.paste(patch_final, (x0, y0))


def update_fig1_study_design() -> None:
    src = V14_DIR / "fig1_study_design.png"
    im = Image.open(src).convert("RGB")
    arr_orig = np.array(im)

    font_reg, font_bold = _pick_fonts()
    sub_patch = arr_orig[520:546, 500:860]
    lum = 0.299 * sub_patch[:, :, 0] + 0.587 * sub_patch[:, :, 1] + 0.114 * sub_patch[:, :, 2]
    dark = sub_patch[lum < 60]
    ink_rgb = tuple(int(v) for v in np.median(dark, axis=0)) if len(dark) else (24, 28, 34)
    navy_rgb = (27, 54, 93)
    slate_rgb = (51, 65, 85)
    print("Fig. 1 fonts:", font_reg, font_bold, "ink_rgb:", ink_rgb)

    # 1. Retain v15 Card 2 fix: '4PL Dose-Response' -> 'Dose-Response Curve'
    _render_centered_lines(
        im,
        arr_orig,
        box=(492, 723, 730, 752),
        lines=[("Dose-Response Curve", font_reg, 20, ink_rgb, 736)],
        bg_strip_rows=((721, 723), (752, 754)),
    )

    # 2. Panel a, Stage 2: 'Basal RNA' -> 'Baseline Gene Expression' (strictly on white bg, cx=612)
    _render_centered_lines(
        im,
        arr_orig,
        box=(544, 356, 680, 408),
        lines=[
            ("Baseline Gene", font_reg, 16, ink_rgb, 369),
            ("Expression", font_reg, 16, ink_rgb, 391),
        ],
        fill_rgb=(255, 255, 255),
    )

    # 3. Panel a, Stage 3: 'Held-Out Query Drugs (Fixed Q)' -> 'Unmeasured Query Responses (Fixed Q)'
    _render_centered_lines(
        im,
        arr_orig,
        box=(730, 357, 1038, 410),
        lines=[
            ("Unmeasured Query", font_reg, 18, ink_rgb, 370),
            ("Responses (Fixed Q)", font_reg, 18, ink_rgb, 393),
        ],
        fill_rgb=(255, 255, 255),
    )

    # 4. Panel b, Card 3 Subtitle: explicitly cover both within-cohort & 2D -> 3D transfer
    # Start y0=521 (safely below 'Exploratory' descenders y<=518) and fill with pure Card 3 background
    card_sub_bg = tuple(int(v) for v in np.median(arr_orig[553:558, 950:1000], axis=(0, 1)))
    _render_centered_lines(
        im,
        arr_orig,
        box=(952, 521, 1348, 551),
        lines=[("Within-Cohort & 2D → 3D Transfer", font_reg, 18.5, ink_rgb, 536)],
        fill_rgb=card_sub_bg,
    )

    # 5. Panel b, Card 3 bottom region (y=680..757): separate within-cohort dish/dome vs transfer pill
    # Measure exact uniform card interior RGB right above the old labels (y=679..683)
    card_bg = tuple(int(v) for v in np.median(arr_orig[679:683, 950:990], axis=(0, 1)))
    _render_centered_lines(
        im,
        arr_orig,
        box=(948, 680, 1146, 713),
        lines=[
            ("LIMORE: 50 2D Lines", font_bold, 13.5, ink_rgb, 689),
            ("(Within-cohort Q = 60)", font_reg, 12.5, slate_rgb, 704),
        ],
        fill_rgb=card_bg,
    )
    _render_centered_lines(
        im,
        arr_orig,
        box=(1146, 680, 1352, 713),
        lines=[
            ("LICOB: 38 Donors", font_bold, 13.5, ink_rgb, 689),
            ("(Within-cohort Q = 68)", font_reg, 12.5, slate_rgb, 704),
        ],
        fill_rgb=card_bg,
    )
    _render_centered_lines(
        im,
        arr_orig,
        box=(950, 715, 1350, 757),
        lines=[
            ("Transfer (LIMORE → LICOB): 53 shared drugs (Q = 45)", font_bold, 12.2, navy_rgb, 728),
            ("0 target training donors + K = 5 test-donor anchors", font_reg, 12.0, ink_rgb, 744),
        ],
        fill_rgb=card_bg,
        pill={
            "rect": (954, 717, 1346, 755),
            "cx": 1150,
            "radius": 11,
            "fill": (219, 227, 237),
            "outline": (195, 206, 220),
            "width": 1,
        },
    )

    im.save(OUT_DIR / "fig1_study_design.png", format="PNG")
    print("Saved v17 fig1_study_design.png")


def make_fig4_hcc() -> None:
    paired = pd.read_csv(H1_SCORE / "H1V2_PAIRED_95CI.tsv", sep="\t")
    tki_p = pd.read_csv(POST_DIR / "H1V2_HCC_TKI_PAIRED_95CI.tsv", sep="\t")

    fig = plt.figure(figsize=(8.8, 8.65))
    gs_top = fig.add_gridspec(1, 3, left=0.305, right=0.985, top=0.890, bottom=0.415, wspace=0.12, width_ratios=[1.12, 1.0, 1.0])
    gs_bot = fig.add_gridspec(1, 1, left=0.305, right=0.985, top=0.300, bottom=0.115)

    rows_a = [
        ("LIMORE", "H1-v2-Dual-Best/5", "B1/5", "Dual K5 − B1 (RNA-only)", NAVY, 10.9),
        ("LIMORE", "H1-v2-Dual-Best/5", "H1-v2-Dual-Best/0", "Dual K5 − Dual K0", NAVY, 9.9),
        ("LIMORE", "H1-v2-Dual-Best/5", "H1-v2-AnchorOnly-Best/5", "Dual K5 − Anchor-only K5", VIOLET, 8.9),
        ("LICOB", "H1-v2-Dual-Best/5", "B1/5", "Dual K5 − B1 (RNA-only)", NAVY, 6.6),
        ("LICOB", "H1-v2-Dual-Best/5", "H1-v2-Dual-Best/0", "Dual K5 − Dual K0", NAVY, 5.6),
        ("LICOB", "H1-v2-AnchorOnly-Best/5", "B1/5", "Anchor-only K5 − B1 (RNA)", CORAL, 4.6),
        ("LICOB", "H1-v2-Dual-Best/5", "H1-v2-AnchorOnly-Best/5", "Dual K5 − Anchor-only K5", VIOLET, 3.6),
        ("LIMORE_to_LICOB", "H1-v2-AnchorOnly-Best/5", "Bsimple/5", "Anchor-only K5 − B4 (kNN)", TEAL, 1.6),
        ("LIMORE_to_LICOB", "H1-v2-AnchorOnly-Best/5", "H1-v2-AnchorOnly-Best/0", "Anchor-only K5 − Anchor K0", TEAL, 0.6),
    ]
    cohort_headers = [
        (11.68, "LIMORE 2D HCC cell lines (n = 50, Q = 60)", CHARCOAL, CORAL),
        (7.38, "LICOB 3D adult HCC PDOs (n = 38 donors, Q = 68)", CHARCOAL, NAVY),
        (2.38, "LIMORE → LICOB transfer: 0 target training donors, K = 5 test anchors (n = 38, Q = 45)", CHARCOAL, TEAL),
    ]

    cols_spec = [
        ("within_drug_spearman", "Paired Δ per-drug ρ", "Stratification (Δρ)", (-0.12, 0.46)),
        ("ndcg_at_5", "Paired Δ NDCG@5", "Top-5 ranking (ΔNDCG)", (-0.038, 0.098)),
        ("precision_at_5", "Paired Δ Precision@5", "Shortlist (ΔP@5)", (-0.096, 0.118)),
    ]

    axes_a = [fig.add_subplot(gs_top[0, i]) for i in range(3)]
    for c_idx, (ax, (metric, xlab, title_m, xlim)) in enumerate(zip(axes_a, cols_spec)):
        style_axes(ax, "x")
        for idx_r, r_spec in enumerate(rows_a):
            yi = r_spec[5]
            if idx_r % 2 == 1:
                ax.axhspan(yi - 0.46, yi + 0.46, color=BG_SOFT, zorder=0)
        for hy, _, _, _ in cohort_headers:
            ax.axhspan(hy - 0.30, hy + 0.44, color="#EEF2F6", zorder=1)
        ax.axvline(0.0, color=SLATE, ls="--", lw=1.1, zorder=2)

        for st, cand, comp, lab, col, yi in rows_a:
            sub = paired[(paired.study == st) & (paired.k == 5) & (paired.candidate == cand) &
                         (paired.comparator == comp) & (paired.metric == metric)]
            r = sub.iloc[0]
            sig = (r.lo95 > 0) or (r.hi95 < 0)
            ax.errorbar(r.delta, yi, xerr=[[r.delta - r.lo95], [r.hi95 - r.delta]],
                        fmt="o", color=col, mfc=(col if sig else "white"), mec=col, mew=1.45,
                        ms=6.3, lw=1.85, capsize=2.8, zorder=4)

        ax.set_yticks([r[5] for r in rows_a])
        if c_idx == 0:
            ax.set_yticklabels([r[3] for r in rows_a], fontsize=9.4)
            panel_label(ax, "a", x=-1.15, y=1.08)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-0.18, 12.32)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlab, fontsize=9.4)
        ax.set_title(title_m, loc="left", pad=8, fontsize=10.0)
        ax.tick_params(axis="x", labelsize=8.7)

        if c_idx == 2:
            # Generous right-margin breathing room inside xlim=(-0.096, 0.118)
            ax.text(0.105, 8.42, "+0.048 [+0.008, +0.088]", fontsize=7.5, fontweight="bold",
                    color=VIOLET, ha="right", va="top",
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)

    fig.canvas.draw()
    x0_b = axes_a[0].get_position().x0
    x1_b = axes_a[2].get_position().x1
    for hy, htxt, hcol, accent in cohort_headers:
        _, y0_d = axes_a[0].transData.transform((0, hy - 0.30))
        _, y1_d = axes_a[0].transData.transform((0, hy + 0.44))
        _, y0_f = fig.transFigure.inverted().transform((0, y0_d))
        _, y1_f = fig.transFigure.inverted().transform((0, y1_d))
        fig.add_artist(Rectangle((x0_b, y0_f), x1_b - x0_b, y1_f - y0_f,
                                 transform=fig.transFigure, facecolor="#EEF2F6",
                                 edgecolor="none", zorder=15))
        fig.add_artist(Rectangle((x0_b, y0_f), 0.006, y1_f - y0_f,
                                 transform=fig.transFigure, facecolor=accent,
                                 edgecolor="none", zorder=18))
        fig.text(x0_b + 0.013, 0.5 * (y0_f + y1_f), htxt, fontsize=8.4,
                 fontweight="bold", color=hcol, va="center", ha="left", zorder=20)

    h_f = plt.Line2D([], [], marker="o", color=CHARCOAL, mfc=CHARCOAL, mec=CHARCOAL, ms=6.0, lw=1.6, label="95% CI excludes 0")
    h_o = plt.Line2D([], [], marker="o", color=CHARCOAL, mfc="white", mec=CHARCOAL, mew=1.4, ms=6.0, lw=1.6, label="95% CI spans 0")
    h_d = plt.Line2D([], [], color=NAVY, lw=2.2, label="Dual vs B1/K0")
    h_a = plt.Line2D([], [], color=CORAL, lw=2.2, label="Anchor vs B1")
    h_v = plt.Line2D([], [], color=VIOLET, lw=2.2, label="Dual vs Anchor")
    h_t = plt.Line2D([], [], color=TEAL, lw=2.2, label="Transfer")
    fig.legend(handles=[h_f, h_o, h_d, h_a, h_v, h_t], loc="upper center", bbox_to_anchor=(0.56, 0.985),
               ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, columnspacing=1.1)

    ax_b = fig.add_subplot(gs_bot[0, 0])
    style_axes(ax_b, "x")
    drugs = ["Lenvatinib", "Sorafenib", "Regorafenib"]
    y_b = np.arange(len(drugs))[::-1]
    for yi in y_b:
        if yi % 2 == 1:
            ax_b.axhspan(yi - 0.46, yi + 0.46, color=BG_SOFT, zorder=0)
    ax_b.axvline(0.0, color=SLATE, ls="--", lw=1.1, zorder=2)

    sub_p = tki_p[(tki_p.row_type == "paired_delta") & (tki_p.arm_or_contrast == "Dual_K5 - B1")]
    for st, dy, col, mk, lab in [
        ("LICOB", +0.16, NAVY, "o", "LICOB 3D PDOs (n = 38 donors, all 3 TKIs)"),
        ("LIMORE", -0.16, CORAL, "s", "LIMORE 2D lines (n = 33 / 50 / 33)"),
    ]:
        for yi, dr in zip(y_b, drugs):
            r = sub_p[(sub_p.study == st) & (sub_p.tki == dr)].iloc[0]
            v, lo, hi = r.spearman_rho, r.lo95, r.hi95
            sig = (lo > 0) or (hi < 0)
            ax_b.errorbar(v, yi + dy, xerr=[[v - lo], [hi - v]],
                          fmt=mk, color=col, mfc=(col if sig else "white"), mec=col, mew=1.45,
                          ms=6.6, lw=1.9, capsize=3.0, zorder=4,
                          label=(lab if dr == drugs[0] else None))
            if st == "LICOB" and dr == "Lenvatinib":
                ax_b.text(v, yi + dy + 0.22, "+0.349 [+0.035, +0.657]",
                          va="bottom", ha="center", fontsize=8.6, fontweight="bold", color=NAVY)

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(["Lenvatinib\n(3D 38 / 2D 33)", "Sorafenib\n(3D 38 / 2D 50)", "Regorafenib\n(3D 38 / 2D 33)"],
                         fontsize=9.4, fontweight="bold")
    ax_b.set_xlim(-0.40, 0.76)
    ax_b.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax_b.set_ylim(-0.55, 2.92)
    ax_b.set_xlabel("Paired Δ per-drug Spearman ρ (Dual K = 5 − RNA-only B1) [95% CI]", fontsize=9.8)
    ax_b.set_title("In vitro HCC TKI stratification (Dual K = 5 − B1; clinical outcomes not assessed)",
                   loc="left", pad=8, fontsize=10.0)
    panel_label(ax_b, "b", x=-0.38, y=1.08)
    ax_b.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1",
                loc="upper center", bbox_to_anchor=(0.50, -0.37), ncol=2, fontsize=8.8)

    fig.savefig(OUT_DIR / "fig4_hcc_endpoints_and_tkis.png", dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    fig.savefig(OUT_DIR / "fig4_hcc_endpoints_and_tkis.pdf", bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(fig)
    print("Saved updated v17 fig4_hcc_endpoints_and_tkis.{png,pdf}")


def copy_unchanged() -> None:
    unchanged_stems = [
        "fig2_pancancer_anchor_utility",
        "fig3_e2_well_budget_compression",
        "figS1_plate_and_dose_schematic",
        "figS2_model_families_benchmark",
        "figS3_ctrpv2_eligibility_audit",
        "figS4_licob_inner_fit_scaling",
    ]
    for stem in unchanged_stems:
        for ext in (".png", ".pdf"):
            src = V14_DIR / f"{stem}{ext}"
            if src.exists():
                shutil.copy2(src, OUT_DIR / f"{stem}{ext}")
    print("Copied unchanged figures verbatim from figures_v14 -> figures/.")


if __name__ == "__main__":
    copy_unchanged()
    update_fig1_study_design()
    make_fig4_hcc()
