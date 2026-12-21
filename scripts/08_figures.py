#!/usr/bin/env python3
"""Stage 8 - figures of the paper, drawn from the outputs of stages 1-7.

No numbers are computed here except simple shares for plotting. Each figure is saved as PNG (600 dpi),
TIFF (600 dpi, LZW) and PDF (vector) in generated/figures/, 190 mm wide, named by its number in the paper.

Main text
  Fig. 1  study area and district context (five maps)
  Fig. 2  framework: stages of the analysis, with small charts drawn from the pipeline's own outputs
  Fig. 3  feasibility: Boro share of water demand against the budget ratio, smallest Boro cut
  Fig. 4  plans: land use incl. fallow, response to the budget, energy-net-return frontier
  Fig. 5  forecast skill and the error that changes the plan; budget needed under Gamma-robust NIR
  Fig. 6  AWD adoption and the fallow; model value of water against irrigation charges
  Fig. 7  six-crop variant: fallow and land use as lentil and mustard expand
  Fig. 8  one-factor-at-a-time sensitivities at budget 0.80
Supporting Information
  Fig. S1 crop data: yield trends, cropped area, yield-predictor correlations
  Fig. S2 SHAP values of the hindcast GBT (descriptive)
  Fig. S3 RAWSI components, score and rank range over 20 variants
  Fig. S4 decision-time forecasts: observed vs forecast, skill, error distribution
  Fig. S5 potato price and the net-return plan
  Fig. S6 decision value of the forecasts, and maps of dual values

Use --only Fig3 FigS4 ... to draw selected figures (the notebook draws each one in its own section).

Colour rules: crops always Boro = blue, wheat = orange, potato = green, maize = yellow; forecast models
violet / yellow / pink; ordered quantities use one hue from light to dark. Hatching and marker shapes
repeat every colour distinction so the figures survive greyscale printing.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.patheffects import withStroke

cli = argparse.ArgumentParser(description="Stage 8 - figures")
cli.add_argument("--input-dir", type=Path, required=True)
cli.add_argument("--generated-dir", type=Path, required=True)
cli.add_argument("--output-dir", type=Path, required=True)
cli.add_argument("--only", nargs="+", metavar="FIG", help="figures to draw, e.g. Fig1 FigS4 (default: all)")
args = cli.parse_args()
I, G, O = args.input_dir, args.generated_dir, args.output_dir
O.mkdir(parents=True, exist_ok=True)
X, T, D, R, F = G / "extensions", G / "tables", G / "decision", G / "hindcast", G / "forecasts"

INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"
CROPS = ["Boro Rice", "Wheat", "Potato"]  # yield models
CROPS_A = CROPS + ["Maize"]  # allocation model
CROP_LABEL = {"Boro Rice": "Boro rice", "Wheat": "Wheat", "Potato": "Potato", "Maize": "Maize"}
CROP_COL = {"Boro Rice": "#2a78d6", "Wheat": "#eb6834", "Potato": "#1baf7a", "Maize": "#eda100"}
CROP_HATCH = {"Boro Rice": "", "Wheat": "////", "Potato": "....", "Maize": "xxxx"}
LAND_COLS = [
    "boro_pct_of_land",
    "wheat_pct_of_land",
    "potato_pct_of_land",
    "maize_pct_of_land",
    "fallow_pct_of_land",
]
MODEL_COL = {"Elastic Net": "#6250d6", "Persistence": "#eda100", "Climatology": "#e87ba4"}
MODEL_HATCH = {"Elastic Net": "", "Persistence": "////", "Climatology": "...."}
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUES)
PURPLES = LinearSegmentedColormap.from_list("purple_seq", ["#efedfb", "#c9c2f2", "#9b8fe6", "#6250d6", "#3b2d8f"])
W = 7.48  # inches = 190 mm

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "hatch.linewidth": 0.5,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def fmt_minus(v, nd=2):
    """Number as text with a true minus sign."""
    return f"{v:.{nd}f}".replace("-", "\u2212")


MIN_PT = 6.5  # smallest text at print size (190 mm wide)


def save(fig, name):
    """Raise any text below MIN_PT, then write PNG, TIFF and PDF."""
    for t in fig.findobj(matplotlib.text.Text):  # no text below MIN_PT anywhere in the figure
        if t.get_text() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
    fig.savefig(O / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        O / f"{name}.tif", bbox_inches="tight", pad_inches=0.04, pil_kwargs={"compression": "tiff_lzw"}
    )
    fig.savefig(O / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def panel(ax, letter, title=""):
    """Bold panel label, e.g. '(a) Title'."""
    ax.set_title(f"({letter}) {title}" if title else f"({letter})", loc="left", fontweight="bold", pad=5)


# ---------------------------------------------------------------------------------------------------
# Map data and helpers (Fig. 1 and Fig. S6)
# ---------------------------------------------------------------------------------------------------
geo = json.loads((I / "bgd_districts_geoboundaries_adm2_simplified.geojson").read_text())
RENAME = {"Bogra": "Bogura", "Nawabganj": "Chapainawabganj"}
shapes = {}
for f in geo["features"]:
    name = RENAME.get(f["properties"]["shapeName"], f["properties"]["shapeName"])
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    shapes[name] = [np.asarray(p[0])[:, :2] for p in polys]  # outer rings
study = set(pd.read_csv(I / "analysis_panel_full.csv").district)  # the 16 study districts
assert study <= set(shapes) and len(shapes) == 64


def centroid(rings):
    r = max(rings, key=len)
    x, y = r[:, 0], r[:, 1]
    a = x[:-1] * y[1:] - x[1:] * y[:-1]
    return np.array([((x[:-1] + x[1:]) * a).sum(), ((y[:-1] + y[1:]) * a).sum()]) / (3 * a.sum())


cen = {d: centroid(shapes[d]) for d in study}
ORANGES = LinearSegmentedColormap.from_list(
    "orange_seq", ["#fdebe0", "#f7b996", "#ef8250", "#d4551f", "#9c3a10", "#6b2608"]
)
GREENS = LinearSegmentedColormap.from_list(
    "green_seq", ["#dff4ea", "#a4dfc3", "#5fc79a", "#1baf7a", "#11805a", "#0a5a3f"]
)
X0, X1, Y0, Y1 = 87.95, 90.05, 23.75, 26.70
SHIFT = {
    "Lalmonirhat": (0.30, 0.17),
    "Nilphamari": (-0.06, 0.0),
    "Kurigram": (0.03, -0.13),
    "Chapainawabganj": (0.10, -0.02),
    "Joypurhat": (0.0, 0.03),
    "Naogaon": (-0.05, -0.03),
    "Rangpur": (0.0, -0.07),
    "Thakurgaon": (-0.03, 0.0),
    "Rajshahi": (-0.03, 0.0),
}
halo = [withStroke(linewidth=1.8, foreground="white")]


def choropleth(ax, values, cmap, norm, extent=(X0, X1, Y0, Y1), lw=0.6):
    for name, rings in shapes.items():
        if name in study:
            ax.add_collection(
                PolyCollection(
                    rings, facecolors=cmap(norm(values[name])), edgecolors="white", linewidths=lw, zorder=2
                )
            )
        else:
            ax.add_collection(
                PolyCollection(rings, facecolors="#ecebe7", edgecolors="white", linewidths=0.3, zorder=1)
            )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians(25.0)))


def small_map(ax, values, cmap, vmin, vmax, title, label, fmt="{:.2f}"):
    norm = Normalize(vmin, vmax)
    choropleth(ax, values, cmap, norm, lw=0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for d in sorted(study):
        ax.text(
            cen[d][0],
            cen[d][1],
            fmt.format(values[d]),
            ha="center",
            va="center",
            fontsize=5,
            color=INK,
            path_effects=[withStroke(linewidth=1.3, foreground="white")],
            zorder=5,
        )
    ax.set_title(title, loc="left", fontweight="bold", pad=3, fontsize=7.5)
    cax = ax.inset_axes([0.08, -0.07, 0.84, 0.035])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, labelsize=6, pad=1.5)
    cb.set_label(label, fontsize=6.3, labelpad=1.5)


def fig1():
    """Fig. 1 - study area and district context."""
    boro = pd.read_csv(X / "ext_10_district_boro_share.csv")
    cells = pd.read_csv(X / "ext_01_climate_cells.csv")
    share = boro.set_index("district").boro_water_share
    t3m = pd.read_csv(T / "TableS4_rawsi.csv").set_index("district")
    e6m = pd.read_csv(X / "ext_06_pm_deficit_district.csv").set_index("district")
    base_area = pd.read_csv(R / "09_baseline_coefficients.csv").pivot(
        index="district", columns="crop", values="area0"
    )
    other_share = 100 * (base_area["Wheat"] + base_area["Potato"]) / base_area.sum(axis=1)
    fig = plt.figure(figsize=(W, 6.3))
    axb = fig.add_axes([0.055, 0.10, 0.46, 0.84])
    norm = Normalize(0.5, 1.0)  # Boro share runs from 0.53 (Panchagarh) to 0.93
    choropleth(axb, share, SEQ, norm, extent=(87.42, X1, Y0, Y1))
    axb.set_xticks([88.0, 88.5, 89.0, 89.5, 90.0])
    axb.set_xticklabels([f"{v:.1f}°E" for v in axb.get_xticks()])
    axb.set_yticks([24.0, 24.5, 25.0, 25.5, 26.0, 26.5])
    axb.set_yticklabels([f"{v:.1f}°N" for v in axb.get_yticks()])
    axb.tick_params(length=2)
    for cell, grp in cells.groupby("climate_cell"):  # districts sharing one climate series
        ds = grp.district.tolist()
        for a, b in zip(ds[:-1], ds[1:]):
            axb.plot(
                [cen[a][0], cen[b][0]],
                [cen[a][1], cen[b][1]],
                color=MUTED,
                lw=0.8,
                ls=(0, (3, 2)),
                marker="o",
                ms=2.2,
                zorder=4,
            )
    for d in sorted(study):
        lx, ly = cen[d] + np.array(SHIFT.get(d, (0, 0)))
        if np.hypot(*SHIFT.get(d, (0, 0))) > 0.2:
            axb.plot([cen[d][0], lx - 0.05], [cen[d][1], ly - 0.03], color=INK, lw=0.5, zorder=5)
        axb.text(
            lx,
            ly + 0.035,
            d,
            ha="center",
            va="bottom",
            fontsize=6.3,
            zorder=6,
            color=INK,
            fontweight="bold",
            path_effects=halo,
        )
        axb.text(
            lx,
            ly + 0.02,
            f"{share[d]:.2f}",
            ha="center",
            va="top",
            fontsize=6.2,
            zorder=6,
            color=INK,
            path_effects=halo,
        )
    km = 50 / (111.32 * np.cos(np.radians(24.0)))
    axb.plot([89.35, 89.35 + km], [23.83, 23.83], color=INK, lw=1.5, zorder=6)
    axb.text(89.35 + km / 2, 23.86, "50 km", ha="center", va="bottom", fontsize=6.5)
    axb.annotate(
        "N",
        xy=(89.95, 26.6),
        xytext=(89.95, 26.38),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1),
    )
    ins = axb.inset_axes([0.0, 0.0, 0.215, 0.30])  # locator
    for name, rings in shapes.items():
        ins.add_collection(
            PolyCollection(
                rings,
                facecolors="#6da7ec" if name in study else "#d9d8d3",
                edgecolors="white",
                linewidths=0.2,
            )
        )
    ins.set_xlim(87.9, 92.8)
    ins.set_ylim(20.5, 26.75)
    ins.set_aspect(1 / np.cos(np.radians(23.7)))
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)
        s.set_linewidth(0.5)
    ins.set_facecolor("white")
    ins.text(90.9, 20.9, "Bangladesh", fontsize=5.4, color=MUTED, ha="center")
    cax = axb.inset_axes([0.36, -0.105, 0.60, 0.022])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=6.5)
    cb.set_label("Boro share of modelled irrigation demand", fontsize=6.8, labelpad=2)
    axb.plot(
        [], [], color=MUTED, lw=0.8, ls=(0, (3, 2)), marker="o", ms=2.2, label="Same NASA POWER climate series"
    )
    axb.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.0), fontsize=6.3, handlelength=2.6)
    panel(axb, "a", f"Boro takes {100 * share.min():.0f}–{100 * share.max():.0f}% of the irrigation demand of every district")
    spec = [
        ("b", t3m.RAWSI, ORANGES, 0.15, 0.85, "RAWSI scarcity index", "relative score (0–1)", "{:.2f}"),
        (
            "c",
            t3m.groundwater_component,
            ORANGES,
            0,
            1,
            "Groundwater-trend component",
            "normalised (0–1)",
            "{:.2f}",
        ),
        (
            "d",
            e6m.pm_deficit_boro_mm,
            GREENS,
            680,
            860,
            "FAO-56 Boro requirement",
            "mm, 2023–2025 mean",
            "{:.0f}",
        ),
        ("e", other_share, PURPLES, 0, 55, "Wheat + potato share of area", "% of three-crop area", "{:.0f}"),
    ]
    for k, (letter, vals, cmap, vmin, vmax, title, label, fmt) in enumerate(spec):
        ax = fig.add_axes([0.555 + 0.225 * (k % 2), 0.575 - 0.495 * (k // 2), 0.215, 0.375])
        small_map(ax, vals, cmap, vmin, vmax, f"({letter}) {title}", label, fmt)
    save(fig, "Fig1_study_area")


def fig2():
    """Fig. 2 - methods flowchart, in the layout of the thesis proposal, updated to the analysis done."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    FILL, GROUP = "#ececec", "#f7f7f7"
    DASH = (0, (4, 2.5))
    fig = plt.figure(figsize=(W, 7.0))  # leaves room for text on the same journal page
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 115)
    ax.axis("off")

    def box(x, y, w, h, title, sub=None, fill="white", tsize=8.2, ssize=6.8, tdy=None, sy=0.30):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fill, ec=INK, lw=0.8))
        if sub:
            ty = y + h * 0.66 if tdy is None else y + h - tdy
            ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=tsize, fontweight="bold")
            ax.text(x + w / 2, y + h * sy, sub, ha="center", va="center", fontsize=ssize, linespacing=1.15)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold")

    def group(x, y, w, h, title):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=GROUP, ec=INK, lw=0.8, ls=DASH)
        )
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="center", fontsize=8.6, fontweight="bold")

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK,
                ls=DASH if dashed else "-", shrinkA=0, shrinkB=0,
            )
        )

    def line(xs, ys, dashed=False):
        ax.plot(xs, ys, color=INK, lw=0.8, ls=DASH if dashed else "-")

    # data
    box(2, 103, 28, 10, "BBS Yearbooks", "Area, production, yield\n16 districts, 2015\u20132025")
    box(36, 104.5, 28, 7, "Panel preparation and audit", fill=FILL, tsize=8.4)
    box(70, 103, 28, 10, "Other inputs", "NASA POWER weather; groundwater\ntrends; published NIR, prices, costs")
    arrow(30, 108, 36, 108)
    arrow(70, 108, 64, 108)
    # decision-time design and water account
    arrow(50, 104.5, 50, 99.5)
    box(
        18, 90, 64, 9.5, "Decision-time design and water account",
        "Forecasts use only data up to season t \u2212 2; test seasons 2023\u20132025\n"
        "Budget = \u03c1 \u00d7 baseline demand (\u03c1 = 0.70\u20131.00); FAO-56 check of the NIR",
        fill=FILL,
    )
    line([50, 50], [90, 87])
    line([26, 74], [87, 87])
    arrow(26, 87, 26, 84.5)
    arrow(74, 87, 74, 84.5)
    # forecasting and scarcity
    group(4, 56, 44, 28.5, "Yield forecasting")
    box(7, 70.5, 38, 9, "Models", "Elastic Net; persistence, climatology, district\ntrend; GBT hindcast (descriptive only)")
    box(7, 62.5, 38, 7, "Explainability", "Exact SHAP decomposition of each forecast", tdy=2.3)
    box(7, 57.5, 38, 4.2, "Validation: chronological, rolling-origin", tsize=7.2)
    group(52, 56, 44, 28.5, "Water scarcity (descriptive)")
    box(55, 70.5, 38, 9, "Indicators", "Groundwater trend, irrigation demand,\nFAO-56 climate deficit")
    box(55, 62.5, 38, 7, "RAWSI (0\u20131, relative)", "Mean of the three scaled indicators", tdy=2.3)
    box(55, 57.5, 38, 4.2, "Robustness: 20 alternative constructions", tsize=7.2)
    # allocation
    arrow(26, 56, 26, 49.5)
    group(24, 20.5, 52, 29, "Nominal and robust allocation (per district)")
    box(27, 41.2, 46, 4.2, "Linear programming (HiGHS via SciPy)", tsize=7.6)
    box(27, 32.5, 46, 8, "Constraints", "Land balance with explicit fallow, water budget,\nBoro floor, crop limits")
    box(
        27, 22.5, 46, 9, "Objectives and robustness",
        "Food energy or net return; least-fallow plan\n\u0393-robust water budget (\u0393 = 0\u20134 crops at high NIR)",
    )
    box(
        2, 27, 19, 16, "Scenarios",
        "Budget ratio \u03c1\nBoro floor \u03c6\nCrop limits\nAWD adoption\nLentil and mustard",
        fill=FILL, tdy=2.4, sy=0.46,
    )
    arrow(21, 35, 24, 35)
    # the scarcity index informs the reading of results; it does not enter the model
    line([90, 90], [56, 12.5], dashed=True)
    arrow(90, 12.5, 76, 12.5, dashed=True)
    ax.text(88.8, 34, "Diagnostic\ncontext", ha="right", va="center", fontsize=7, style="italic")
    # evaluation
    arrow(50, 20.5, 50, 16.5)
    box(
        24, 8.5, 52, 8, "Evaluation and analysis",
        "Feasibility and fallow, trade-offs, decision value of forecasts, budget\n"
        "needed under uncertain NIR, value of water (dual values), sensitivity, checks",
        fill=FILL,
    )
    arrow(50, 8.5, 50, 6)
    box(28, 0.8, 44, 5.2, "Findings and recommendations", tsize=8.4)
    save(fig, "Fig2_framework")


def fig3():
    """Fig. 3 - feasibility."""
    boro = pd.read_csv(X / "ext_10_district_boro_share.csv")
    ORDER_SHARE = boro.sort_values("boro_water_share").district.tolist()  # low to high (bottom to top)
    e6 = pd.read_csv(X / "ext_06_pm_deficit_district.csv").set_index("district").loc[ORDER_SHARE]
    fig = plt.figure(figsize=(W, 6.4))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.15, 1], wspace=0.06, left=0.15, right=0.93, bottom=0.585, top=0.955
    )
    ax = fig.add_subplot(gs[0])
    yy = np.arange(len(e6))
    for rho in (0.7, 0.8, 0.9):
        ax.vlines(rho, -0.7, len(e6) - 0.5, color=MUTED, lw=0.7, ls=(0, (4, 2)))  # stops below its label
        ax.text(rho, len(e6) - 0.4, f"budget {rho:.2f}", ha="center", va="bottom", fontsize=MIN_PT, color=MUTED)
    ax.hlines(yy, e6.boro_share_PM_2023_2025, e6.boro_share_fixed_NIR, color=LIGHT, lw=1.6, zorder=1)
    ax.plot(
        e6.boro_share_fixed_NIR,
        yy,
        "o",
        ms=5,
        color=CROP_COL["Boro Rice"],
        mec="white",
        mew=0.6,
        zorder=3,
        label="Published NIR",
    )
    ax.plot(
        e6.boro_share_PM_2023_2025,
        yy,
        "D",
        ms=4,
        mfc="white",
        mec=CROP_COL["Boro Rice"],
        mew=1.1,
        zorder=3,
        label="FAO-56 requirement",
    )
    ax.set_yticks(yy)
    ax.set_yticklabels(e6.index)
    ax.set_ylim(-0.7, len(e6) + 0.35)
    ax.set_xlim(0.5, 1.0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("Boro share of the district's modelled irrigation demand")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), handletextpad=0.3, fontsize=MIN_PT)  # empty corner, clear of the budget lines
    panel(ax, "a", "Full retention fails where share > budget")
    ax = fig.add_subplot(gs[1])
    RHO = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]
    loss = np.array([[100 * max(0.0, 1 - r / e6.boro_share_fixed_NIR[d]) for r in RHO] for d in e6.index])[
        ::-1
    ]
    cm_ = ORANGES.copy()
    cm_.set_bad("#f3f2ee")
    im = ax.imshow(np.ma.masked_where(loss <= 0, loss), cmap=cm_, vmin=0, vmax=40, aspect="auto")
    for i in range(loss.shape[0]):
        for k in range(loss.shape[1]):
            if loss[i, k] > 0:
                ax.text(
                    k,
                    i,
                    f"{loss[i, k]:.0f}" if loss[i, k] >= 0.5 else "<1",
                    ha="center",
                    va="center",
                    fontsize=MIN_PT,
                    color="white" if loss[i, k] > 22 else INK,
                )
    ax.set_xticks(range(len(RHO)))
    ax.set_xticklabels([f"{r:.2f}" for r in RHO], fontsize=6.3)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, len(RHO)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(e6)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Budget ratio")
    ax.set_ylim(len(e6) - 0.5 + 0.35 + 0.2, -0.5 - 0.35) if False else None
    cax = fig.add_axes([0.945, 0.66, 0.012, 0.24])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=6.3)
    cb.set_label("% of baseline Boro area", fontsize=6.5)
    ax.set_title("(b) Smallest possible cut in Boro area (%)", loc="left", fontweight="bold", pad=5)
    # (c)-(e) where land leaves irrigated cropping: smallest fallow share of each district's land pool
    dm = pd.read_csv(X / "ext_34_district_fallow_map.csv").set_index("district")
    norm = Normalize(0, 20)
    gm = fig.add_gridspec(1, 3, wspace=0.04, left=0.02, right=0.86, bottom=0.02, top=0.435)
    MAPS = [
        ("min_fallow_pct_budget_0_90", "c", "10% cut\n(budget 0.90)"),
        ("min_fallow_pct_budget_0_80", "d", "20% cut\n(budget 0.80)"),
        ("min_fallow_pct_budget_0_80_awd_half_20pct", "e", "20% cut, AWD on half\nthe Boro area (20% saving)"),
    ]
    for k, (col, letter, title) in enumerate(MAPS):
        ax = fig.add_subplot(gm[k])
        v = dm[col]
        choropleth(ax, v.to_dict(), PURPLES, norm, lw=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        for d in sorted(study):
            sh_ = np.array(SHIFT.get(d, (0.0, 0.0)))
            x_, y_ = cen[d] + sh_
            out = np.hypot(*sh_) > 0.2  # label outside the district, on a leader line (as in Fig. 1)
            if out:
                ax.plot([cen[d][0], x_ - 0.04], [cen[d][1], y_ - 0.03], color=INK, lw=0.5, zorder=5)
            ax.text(
                x_,
                y_,
                f"{v[d]:.0f}" if v[d] >= 0.5 else "<1",
                ha="center",
                va="center",
                fontsize=MIN_PT,
                color=INK if (out or v[d] <= 12) else "white",
                path_effects=halo if out else None,
                zorder=6,
            )
        share = (v * dm.land_pool_ha).sum() / dm.land_pool_ha.sum()
        kha = (v * dm.land_pool_ha).sum() / 100 / 1000
        ax.set_xlabel(f"All 16 districts: {share:.1f}% ({kha:.0f} thousand ha)", fontsize=6.8, labelpad=3)
        ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", pad=3, fontsize=7.5, va="bottom")
    cax = fig.add_axes([0.875, 0.08, 0.014, 0.28])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=PURPLES), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=6.3)
    cb.set_label("Smallest fallow\n(% of district land pool)", fontsize=6.5)
    save(fig, "Fig3_feasibility")


def fig4():
    """Fig. 4 - plans, fallow, budget response, frontier."""
    gm = pd.read_csv(X / "ext_12_gross_margin_objective.csv")
    rs = pd.read_csv(X / "ext_16_budget_response.csv")
    fr = pd.read_csv(X / "ext_17_energy_margin_frontier.csv")
    FALLOW_COL = "#d9d7d0"
    fig = plt.figure(figsize=(W, 5.4))
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[0.95, 1.05],
        hspace=0.46,
        wspace=0.38,
        left=0.17,
        right=0.985,
        bottom=0.085,
        top=0.94,
    )
    ax = fig.add_subplot(gs[0, :])
    OBJ = [
        ("free", "food_energy", "Food energy, free fallow"),
        ("free", "gross_margin_potato_mid", "Net return, free fallow"),
        ("least", "gross_margin_potato_mid", "Net return, least fallow"),
    ]
    rows = [(rho, p_, o, lab) for rho in (0.8, 1.0) for p_, o, lab in OBJ]
    # at budget 0.80 the least-fallow plan is the same under both objectives (Table 3)
    rows = [(rho, p_, o, "Least fallow, either objective" if (rho == 0.8 and p_ == "least") else lab)
            for rho, p_, o, lab in rows]
    yy = [5.4, 4.4, 3.4, 1.8, 0.8, -0.2]
    for y, (rho, p_, o, lab) in zip(yy, rows):
        r = gm[np.isclose(gm.budget_ratio, rho) & (gm.plan == p_) & (gm.objective == o)].iloc[0]
        left = 0
        for c, col in zip(CROPS_A + ["Fallow"], LAND_COLS):
            fc_, hc_ = (FALLOW_COL, None) if c == "Fallow" else (CROP_COL[c], CROP_HATCH[c])
            ax.barh(y, r[col], left=left, height=0.62, color=fc_, hatch=hc_, edgecolor="white", linewidth=1.2)
            if r[col] > 5:
                ax.text(
                    left + r[col] / 2,
                    y,
                    f"{r[col]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=INK if c in ("Fallow", "Maize") else "white",
                    fontweight="bold",
                    bbox=(
                        None if c == "Fallow" else dict(boxstyle="round,pad=0.12", fc=CROP_COL[c], ec="none")
                    ),
                )
            left += r[col]
        ax.text(
            101.5,
            y,
            f"{r.food_energy_trillion_kcal:.1f} tn kcal · Tk {r.gross_margin_billion_Tk_potato_mid:.0f} bn",
            va="center",
            fontsize=6.5,
        )
    ax.set_yticks(yy)
    ax.set_yticklabels([lab for _, _, _, lab in rows])
    ax.tick_params(axis="y", length=0)
    ax.text(-25, 6.15, "Budget 0.80", fontsize=7, fontweight="bold", ha="left")
    ax.text(-25, 2.55, "Budget 1.00", fontsize=7, fontweight="bold", ha="left")
    ax.set_xlim(0, 136)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.75, 6.5)
    ax.set_xlabel("Share of the dry-season land pool (%)")
    ax.xaxis.set_label_coords(0.385, -0.13)
    ax.spines["bottom"].set_bounds(0, 100)
    for c in CROPS_A:
        ax.barh(
            [np.nan], [np.nan], color=CROP_COL[c], hatch=CROP_HATCH[c], edgecolor="white", label=CROP_LABEL[c]
        )
    ax.barh([np.nan], [np.nan], color=FALLOW_COL, edgecolor="white", label="Fallow")
    ax.legend(loc="upper right", ncol=5, bbox_to_anchor=(1.0, 1.17), handlelength=1.4, columnspacing=1.2)
    panel(ax, "a", "Land use of each plan (80% Boro floor)")
    STY = {
        ("free", "food_energy"): ("Food energy, free fallow", INK, "-", "s"),
        ("free", "gross_margin"): ("Net return, free fallow", BLUES[3], "-", "^"),
        ("least", "gross_margin"): ("Net return, least fallow", BLUES[3], (0, (1.2, 1.2)), "o"),
    }
    for j, (col, yl, title) in enumerate(
        [
            ("fallow_pct_of_land", "Fallow (% of land)", "Fallow rises fast below 0.90"),
            ("food_energy_trillion_kcal", "Food energy (trillion kcal)", "Food energy falls with it"),
        ]
    ):
        ax = fig.add_subplot(gs[1, j])
        for (p_, o), (lab, colr, ls, mk) in STY.items():
            g = rs[(rs.plan == p_) & (rs.objective == o)]
            ax.plot(
                g.budget_ratio,
                g[col],
                color=colr,
                lw=1.5,
                ls=ls,
                marker=mk,
                ms=3.2,
                mec="white",
                mew=0.4,
                label=lab,
                zorder=3 if o == "food_energy" else 2,
            )
        ax.axvline(0.8, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xlabel("Budget ratio")
        ax.set_ylabel(yl)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0])
        if j == 0:
            ax.legend(loc="upper right", handlelength=2.6, fontsize=6.5, frameon=True, facecolor="white",
                      edgecolor="none", framealpha=0.9)
        panel(ax, "bc"[j], title)
    ax = fig.add_subplot(gs[1, 2])
    for p_, colr, mk, lab in [
        ("free", BLUES[4], "o", "Free fallow"),
        ("least", BLUES[6], "s", "Least fallow"),
    ]:
        g = (
            fr[np.isclose(fr.budget_ratio, 0.8) & (fr.plan == p_)]
            .drop_duplicates(["gross_margin_billion_Tk", "food_energy_trillion_kcal"])
            .sort_values("gross_margin_billion_Tk")
        )
        ax.plot(
            g.gross_margin_billion_Tk,
            g.food_energy_trillion_kcal,
            color=colr,
            lw=1,
            marker=mk,
            ms=3.5,
            mec="white",
            mew=0.4,
            label=lab,
        )
    g = (fr[np.isclose(fr.budget_ratio, 0.8) & (fr.plan == "free")]
         .drop_duplicates(["gross_margin_billion_Tk", "food_energy_trillion_kcal"])
         .sort_values("gross_margin_billion_Tk"))
    a0, a1 = g.iloc[0], g.iloc[-1]
    ax.annotate("food-energy\nplan", (a0.gross_margin_billion_Tk, a0.food_energy_trillion_kcal),
                xytext=(0, -6), va="top", textcoords="offset points", fontsize=6.5, color=BLUES[5])
    ax.annotate("net-return plan", (a1.gross_margin_billion_Tk, a1.food_energy_trillion_kcal),
                xytext=(-6, 9), textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=BLUES[5])
    lf = fr[np.isclose(fr.budget_ratio, 0.8) & (fr.plan == "least")].iloc[0]
    ax.annotate("least fallow", (lf.gross_margin_billion_Tk, lf.food_energy_trillion_kcal),
                xytext=(6, 0), textcoords="offset points", fontsize=6.5, color=BLUES[6], va="center")
    ax.text(0.04, 0.26, "line: free-fallow plans\nwith mixed objectives", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_xlabel("Net return (bn Tk)")
    ax.set_ylabel("Food energy (trillion kcal)")
    ax.grid(True)
    ax.set_axisbelow(True)
    panel(ax, "d", "Trade-off at budget 0.80")
    save(fig, "Fig4_plans")


def fig5():
    """Fig. 5 - yield uncertainty against water-requirement uncertainty: (a) forecast skill, (b) the yield error
    that would change the plan against the actual error, (c, d) budget needed under Gamma-robust NIR."""
    t6 = pd.read_csv(T / "Fig5_robust_budgets.csv")
    assert len(t6) == 9
    nom = t6[t6.uncertainty_set == "nominal"].iloc[0]
    fig = plt.figure(figsize=(W, 5.95))
    CROPS4 = ["Boro Rice", "Wheat", "Potato", "Maize"]
    CROPLAB = {"Boro Rice": "Boro", "Wheat": "Wheat", "Potato": "Potato", "Maize": "Maize"}
    # (a) skill of each forecast against climatology (Table 2)
    t2 = pd.read_csv(T / "Table2_forecast_accuracy.csv")
    gt = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.32, left=0.075, right=0.975, bottom=0.635, top=0.894)
    ax = fig.add_subplot(gt[0])
    FSTY = [("Elastic Net", MODEL_COL["Elastic Net"], "o", -0.18), ("Persistence", MODEL_COL["Persistence"], "D", 0.0),
            ("District trend", MUTED, "^", 0.18)]
    for m, colr, mk, dx in FSTY:
        v = [float(t2[(t2.crop == c) & (t2.model == m)].skill_vs_climatology.iloc[0]) for c in CROPS4]
        xs = np.arange(4) + dx
        ax.vlines(xs, 0, v, color=colr, lw=1.0, alpha=0.6)
        ax.plot(xs, v, mk, ms=5, color=colr, mec="white", mew=0.5, label=m, ls="none")
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels([CROPLAB[c] for c in CROPS4])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Skill against climatology")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=MIN_PT, handlelength=1.0, borderaxespad=0.2, labelspacing=0.3)
    panel(ax, "a", "Forecasts differ in skill (48 forecasts per crop)")
    # (b) yield error that changes the plan against the actual error (Table S11; free fallow, food energy, 0.80)
    be = pd.read_csv(T / "TableS11_break_even.csv")
    be = be[np.isclose(be.budget_ratio, 0.8) & (be.plan == "free") & (be.objective == "food_energy")].set_index("crop")
    ax = fig.add_subplot(gt[1])
    LIM = 100
    for i, c in enumerate(CROPS4):
        y = 3 - i
        lo, hi = be.loc[c, "median_break_even_under"], be.loc[c, "median_break_even_over"]
        lo_v = -100 * lo if pd.notna(lo) else -LIM
        hi_v = 100 * hi if pd.notna(hi) else LIM
        ax.barh(y, hi_v - lo_v, left=lo_v, height=0.62, color=LIGHT, zorder=1)
        for xv, known, side in ((lo_v, pd.notna(lo), "right"), (hi_v, pd.notna(hi), "left")):
            if known:
                ax.text(xv + (-2 if side == "right" else 2), y, f"{abs(xv):.0f}%", ha=side, va="center",
                        fontsize=MIN_PT, color=INK)
            else:
                ax.text(xv - 2 if side == "left" else xv + 2, y, "no change", ha="right" if side == "left" else "left",
                        va="center", fontsize=MIN_PT, color=MUTED, style="italic")
        for s_, colr, dy, lw in (("EN_cutoff2", MODEL_COL["Elastic Net"], 0.11, 3.2),
                                 ("Persistence_cutoff2", MODEL_COL["Persistence"], -0.11, 3.2)):
            e = 100 * be.loc[c, f"median_abs_error_{s_}"]
            ax.plot([-e, e], [y + dy, y + dy], color=colr, lw=lw, solid_capstyle="butt", zorder=3)
    ax.axvline(0, color=MUTED, lw=0.7, zorder=2)
    ax.set_yticks(range(4))
    ax.set_yticklabels([CROPLAB[c] for c in CROPS4][::-1])
    ax.set_xlim(-LIM - 6, LIM + 6)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_xticklabels(["−100%", "−50%", "0", "+50%", "+100%"])
    ax.set_xlabel("Error in one crop's yield (forecast too low ← → too high)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=LIGHT, label="errors that leave the plan unchanged"),
                       Line2D([], [], color=MODEL_COL["Elastic Net"], lw=3.2, label="Elastic Net |error|"),
                       Line2D([], [], color=MODEL_COL["Persistence"], lw=3.2, label="persistence |error| (medians)")],
              loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=3, fontsize=MIN_PT, handlelength=1.4,
              columnspacing=1.0, borderaxespad=0)
    for s_ in ("left", "right", "top"):
        ax.spines[s_].set_visible(s_ == "left")
    panel(ax, "b", "Actual errors are far smaller than those that change the plan")
    fig.text(0.075, 0.984, "Yield uncertainty: better forecasts barely change the plan", ha="left", va="top",
             fontsize=8, fontweight="bold")
    gb = fig.add_gridspec(1, 2, wspace=0.1, left=0.075, right=0.94, bottom=0.106, top=0.418)
    a0 = fig.add_subplot(gb[0])
    a1 = fig.add_subplot(gb[1], sharey=a0)
    a1.tick_params(labelleft=False)
    axes = [a0, a1]
    SETSTY = [
        ("temporal_cv", "Temporal set\n(year-to-year CV)", "#d9622b", "o", -0.09),
        ("spatial_upper", "Spatial set\n(range across districts)", BLUES[6], "s", 0.09),
    ]
    for ax, tg in zip(axes, (80, 90)):
        for spec, lab, colr, mk, dx in SETSTY:
            g = pd.concat([nom.to_frame().T, t6[t6.uncertainty_set == spec]]).sort_values("gamma")
            gx = g.gamma.astype(float).to_numpy() + np.where(g.gamma.to_numpy() == 0, 0, dx)
            med, worst = g[f"budget_needed_to_hold_{tg}pct_median"].astype(float), g[
                f"budget_needed_to_hold_{tg}pct_worst_case"
            ].astype(float)
            ax.vlines(gx, med, worst, color=colr, lw=1.2)
            ax.plot(gx, med, "-", color=colr, lw=1.4, label=lab)
            ax.plot(gx, med, mk, ms=4.5, mfc="white", mec=colr, mew=1.1)
            ax.plot(gx, worst, mk, ms=4.5, color=colr, mec="white", mew=0.5)
            ax.text(
                gx[-1] + 0.12,
                worst.iloc[-1],
                f"{worst.iloc[-1]:.3f}",
                ha="left",
                va="center",
                fontsize=MIN_PT,
                color=INK,
            )
        ax.axhline(0.8, color=MUTED, lw=0.7, ls=(0, (4, 2)))
        ax.text(4.65, 0.797, "budget 0.80 (a 20% cut)", ha="right", va="top", fontsize=MIN_PT, color=MUTED)
        ax.axhline(1.0, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
        if tg == 80:
            ax.text(-0.25, 0.997, "baseline demand (no cut)", ha="left", va="top", fontsize=MIN_PT, color=MUTED)
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"Γ = {k}" for k in range(5)])
        ax.set_xlim(-0.35, 4.7)
        ax.set_xlabel("Crops whose NIR may take its high value")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        panel(ax, "cd"[tg == 90], f"Holding {tg}% of the food energy of the baseline areas")
        if tg == 90:
            sec = ax.secondary_yaxis("right", functions=(lambda r: 100 * (1 - r), lambda c: 1 - c / 100))
            sec.set_yticks([0, 5, 10, 15, 20])
            sec.set_yticklabels(["0%", "5%", "10%", "15%", "20%"])
            sec.tick_params(length=2, labelsize=MIN_PT)
            sec.set_ylabel("Cut in the budget", fontsize=6.8)
    top = max(t6[f"budget_needed_to_hold_{tg}pct_worst_case"].max() for tg in (80, 90))
    axes[0].set_ylabel("Budget ratio needed (48 district-years)")
    axes[0].set_ylim(0.76, max(1.01, top + 0.02))
    for spec, lab, colr, mk, dx in SETSTY:  # direct labels next to the median lines in (a)
        g = t6[(t6.uncertainty_set == spec) & (t6.gamma == 2)].iloc[0]
        yv = float(g.budget_needed_to_hold_80pct_median)
        lab1 = lab if spec == "spatial_upper" else lab.replace("\n", " ")
        axes[0].text(2.0 if spec == "spatial_upper" else 2.55, yv + (0.028 if spec == "spatial_upper" else -0.009), lab1,
                     ha="center",
                     va="bottom" if spec == "spatial_upper" else "top", fontsize=MIN_PT, color=colr,
                     fontweight="bold", linespacing=0.95,
                     path_effects=[withStroke(linewidth=2, foreground="white")])
    axes[0].plot([], [], "o", ms=4.5, mfc="white", mec=MUTED, mew=1.1, label="median case")
    axes[0].plot([], [], "o", ms=4.5, color=MUTED, label="worst case (stem)")
    hd, lb = axes[0].get_legend_handles_labels()
    keep = [i for i, l in enumerate(lb) if l in ("median case", "worst case (stem)")]
    fig.legend([hd[i] for i in keep], [lb[i] for i in keep], loc="lower center", bbox_to_anchor=(0.53, 0.0),
               ncol=2, fontsize=MIN_PT, handlelength=1.2, columnspacing=2.0)  # marker key only
    fig.text(0.075, 0.497, "Water-requirement uncertainty shrinks the safe cut: 7–10% with the spatial set, "
             "13–16% with the temporal set (worst cases, Γ = 1–4)", ha="left", va="top", fontsize=8,
             fontweight="bold")
    save(fig, "Fig5_robust_budgets")


def fig6():
    """Fig. 6 - AWD and the value of water."""
    awdc = pd.read_csv(X / "ext_26_awd_fallow_curve.csv")
    wv = pd.read_csv(X / "ext_15_shadow_prices.csv")
    wv = wv[
        (wv.objective == "gross_margin") & (wv.plan == "free") & np.isclose(wv.budget_ratio, 0.8)
    ].sort_values("water_value_per_1000_m3")
    chg = pd.read_csv(X / "ext_27_water_value_vs_charges.csv")
    chg = chg[np.isclose(chg.budget_ratio, 0.8) & (chg.plan == "free")].iloc[0]
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(W, 3.4),
        gridspec_kw=dict(wspace=0.42, left=0.07, right=0.985, bottom=0.13, top=0.9, width_ratios=[1, 1.05]),
    )
    SAV = sorted(awdc.water_saving.unique())
    for k, sv in enumerate(SAV):
        g = awdc[np.isclose(awdc.water_saving, sv) & np.isclose(awdc.budget_ratio, 0.8)]
        colr = BLUES[2 + k + (k > 1)]
        ax.plot(
            g.adoption_share,
            g.min_fallow_pct,
            color=colr,
            lw=1.5,
            marker="osD^"[k],
            ms=3,
            markevery=4,
            mfc="white",
            mew=0.9,
            label=f"{100 * sv:.0f}%",
        )
    ax.legend(title="Water saved by AWD", title_fontsize=6.5, loc="upper right", handlelength=1.8)
    g0 = awdc[np.isclose(awdc.budget_ratio, 0.8) & np.isclose(awdc.adoption_share, 0)].min_fallow_pct.iloc[0]
    ax.annotate(
        f"conventional\nirrigation: {g0:.1f}%",
        xy=(0, g0),
        xytext=(0.1, g0 + 0.5),
        fontsize=MIN_PT,
        color=MUTED,
        va="bottom",
    )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 21)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_xticklabels([f"{int(v * 100)}%" for v in np.arange(0, 1.01, 0.25)])
    ax.set_xlabel("Share of the Boro area under AWD")
    ax.set_ylabel("Smallest fallow share (% of land pool)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    h = awdc[np.isclose(awdc.water_saving, 0.2) & np.isclose(awdc.budget_ratio, 0.8) & np.isclose(awdc.adoption_share, 0.5)]
    hv = float(h.min_fallow_pct.iloc[0])
    ax.plot([0.5], [hv], "o", ms=6.5, mfc="none", mec=INK, mew=0.9, zorder=5,
            label=f"AWD on half the Boro area,\n20% saving: fallow {hv:.1f}%")
    ax.legend(title="Water saved by AWD", title_fontsize=6.5, loc="upper right", handlelength=1.8, fontsize=MIN_PT)
    panel(ax, "a", "AWD shrinks the fallow at budget 0.80")
    y = np.arange(len(wv))
    # what farmers pay: two range bars above the district rows (the ranges overlap, so they get a row each)
    bl, bh = chg["bmda_dtw_hourly_charge_Tk_per_m3_low"], chg["bmda_dtw_hourly_charge_Tk_per_m3_high"]
    cl, ch = chg["boro_irrigation_cost_per_ha_2016_17_Tk_per_m3_low"], chg["boro_irrigation_cost_per_ha_2016_17_Tk_per_m3_high"]
    top = len(wv)
    for yb, lo, hi, colr, tcol, lab in (
        (top + 1.45, bl, bh, "#9ec5f4", BLUES[5], f"hourly pumping charge, Tk {bl:.2f}–{bh:.2f}"),
        (top + 0.45, cl, ch, "#d9d8d3", MUTED, f"surveyed cost, Tk {cl:.2f}–{ch:.2f}"),
    ):
        ax2.barh(yb, hi - lo, left=lo, height=0.6, color=colr, lw=0, zorder=2)
        ax2.text(hi * 1.12, yb, lab, ha="left", va="center", fontsize=MIN_PT, color=tcol)
    ax2.hlines(y, 0.4, wv.water_value_per_1000_m3, color=LIGHT, lw=0.8, zorder=1)
    ax2.plot(wv.water_value_per_1000_m3, y, "o", ms=4.3, color=BLUES[5], mec="white", mew=0.5, zorder=3)
    for yy_, v in zip(y, wv.water_value_per_1000_m3):
        ax2.text(v * 1.12, yy_, f"{v:.0f}", va="center", ha="left", fontsize=MIN_PT, color=INK)
    med = chg.water_value_Tk_per_m3_median
    ax2.axvline(med, ymax=(len(wv) - 0.3 + 1.5) / (len(wv) + 3.6), color=BLUES[5], lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax2.text(med * 0.94, -0.95, f"median Tk {med:.1f}", ha="right", va="center", fontsize=MIN_PT, color=BLUES[5])
    ax2.set_xscale("log")
    ax2.set_xlim(0.4, 160)
    ax2.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax2.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax2.set_yticks(y)
    ax2.set_yticklabels(wv.district, fontsize=MIN_PT)
    ax2.set_ylim(-1.5, len(wv) + 2.1)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Tk per m³ (log scale)")
    ax2.xaxis.grid(True, which="major")
    ax2.set_axisbelow(True)
    panel(ax2, "b", "Value of water in the model vs what farmers pay")
    save(fig, "Fig6_awd_water_value")


def fig7():
    """Fig. 7 - low-water crops (six-crop variant)."""
    lw = pd.read_csv(X / "ext_29_low_water_crops.csv")
    lw8 = lw[np.isclose(lw.budget_ratio, 0.8) & (lw.plan == "least") & (lw.objective == "food_energy")]
    KS = sorted(lw8.low_water_crop_limit_x_baseline.unique())
    xk = np.arange(len(KS))
    KLAB = ["observed\nmaximum"] + [f"{k:g}×\nbaseline" for k in KS[1:]]
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(W, 2.85),
        gridspec_kw=dict(wspace=0.3, left=0.075, right=0.985, bottom=0.2, top=0.88, width_ratios=[1, 1.08]),
    )
    for name, lab, colr, mk in (
        ("none", "Conventional irrigation", BLUES[5], "o"),
        ("awd_half_boro_20pct_saving", "AWD on half the Boro area (20% saving)", BLUES[2], "s"),
    ):
        g = lw8[lw8.awd == name].sort_values("low_water_crop_limit_x_baseline")
        ax.plot(
            xk,
            g.min_fallow_thousand_ha,
            color=colr,
            lw=1.6,
            marker=mk,
            ms=4.2,
            mfc="white",
            mew=1.1,
            label=lab,
        )
    four = lw8.four_crop_model_min_fallow_thousand_ha.iloc[0]
    for name in ("none", "awd_half_boro_20pct_saving"):
        g = lw8[lw8.awd == name].sort_values("low_water_crop_limit_x_baseline")
        for xi, v in zip(xk, g.min_fallow_thousand_ha):
            below = v + 16 + 30 > four - 5 and v < four  # a label above would touch the dashed line
            ax.text(xi - (0.1 if below else 0), v - 6 if below else v + 16, f"{v:.0f}",
                    ha="right" if below else "center", va="top" if below else "bottom", fontsize=6.1, color=INK)
    ax.axhline(four, color=MUTED, lw=0.7, ls=(0, (4, 2)))
    ax.text(
        len(KS) - 0.55,
        four + 10,
        f"four-crop model: {four:.0f}",
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=MUTED,
    )
    ax.set_xticks(xk)
    ax.set_xticklabels(KLAB, fontsize=6.4)
    ax.set_xlim(-0.45, len(KS) - 0.5)
    ax.set_ylim(0, 600)
    ax.set_xlabel("Largest lentil and mustard area allowed in a district")
    ax.set_ylabel("Smallest fallow (thousand ha)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=6.3, handlelength=1.8, bbox_to_anchor=(1.0, 1.0))
    panel(ax, "a", "Fallow falls only far beyond 2015–2025 areas")
    # (b) where the land goes: one line per land use, same x as (a), labelled at the line end
    g = lw8[lw8.awd == "none"].sort_values("low_water_crop_limit_x_baseline")
    other = g.wheat_thousand_ha + g.potato_thousand_ha + g.maize_thousand_ha
    boro = float(g.boro_thousand_ha.iloc[0])
    assert np.allclose(g.boro_thousand_ha, boro)  # the Boro floor binds: Boro is the same in every case
    LINES = [
        (g.mustard_thousand_ha, "Mustard", "#6250d6", "D"),
        (other, "Wheat, potato\nand maize", "#c26a00", "^"),
        (g.min_fallow_thousand_ha, "Fallow", "#8c8a83", "o"),
        (g.lentil_thousand_ha, "Lentil", "#d4578c", "v"),
    ]
    for vals, lab, colr, mk in LINES:
        vals = np.asarray(vals, dtype=float)
        ax2.plot(xk, vals, color=colr, lw=1.6, marker=mk, ms=4.0, mfc="white", mew=1.1, zorder=3)
        ax2.text(0, vals[0] + 22, f"{vals[0]:.0f}", ha="center", va="bottom", fontsize=6.1, color=INK,
                 path_effects=[withStroke(linewidth=1.6, foreground="white")], zorder=4)
        ax2.text(len(xk) - 1 + 0.18, vals[-1], f"{lab} {vals[-1]:.0f}", ha="left", va="center", fontsize=6.4,
                 color=colr, fontweight="bold", linespacing=0.95)
    ax2.set_xticks(xk)
    ax2.set_xticklabels(KLAB, fontsize=6.4)
    ax2.set_xlim(-0.45, len(KS) - 0.5 + 1.25)
    ax2.set_ylim(0, 850)
    ax2.spines["bottom"].set_bounds(-0.45, len(KS) - 0.5)
    ax2.set_xlabel("Largest lentil and mustard area allowed in a district")
    ax2.set_ylabel("Area in the least-fallow plan (thousand ha)")
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.text(0.02, 0.97, f"Boro rice stays at {boro:,.0f} thousand ha (its floor)", transform=ax2.transAxes,
             ha="left", va="top", fontsize=6.2, color=MUTED)
    panel(ax2, "b", "Mustard replaces fallow and part of the other crops")
    save(fig, "Fig7_low_water_crops")

    print("FIGURES COMPLETE", len(list(O.glob("*.png"))))


def fig8():
    """Fig. 8 - one-at-a-time sensitivity, as a grid of ranges grouped by kind of input."""
    tor = pd.read_csv(X / "ext_28_sensitivity_tornado.csv")
    OUTC = [
        ("min_fallow_pct", "Smallest fallow", "percentage points", "{:.1f}% of land"),
        ("food_energy_trillion_kcal", "Food energy, food-energy plan", "% change", "{:.1f} trillion kcal"),
        ("gross_margin_billion_Tk", "Net return, net-return plan", "% change", "Tk {:.1f} billion"),
    ]
    GROUPS = [
        ("Water, land and policy", "#2a78d6", [
            ("Boro floor: 0.75 / 0.85 of baseline", "Boro floor 0.75 / 0.85"),
            ("Water coefficients: FAO-56, single years 2015-2025", "FAO-56 requirement, single years"),
            ("Crop limits: 1.5 x baseline area", "Crop limits 1.5× baseline area"),
        ]),
        ("Yields", "#6250d6", [
            ("Yields: persistence, climatology, observed, hindcast", "Four yield sources"),
        ]),
        ("Prices and costs", "#c2410c", [
            ("Potato price: low / high", "Potato price low / high"),
            ("Boro and wheat at procurement price", "Boro and wheat at procurement price"),
            ("Maize price: low / high", "Maize price low / high"),
            ("Maize cost: -20% / +20%", "Maize cost −20% / +20%"),
            ("Wheat cost: -20% / +20%", "Wheat cost −20% / +20%"),
        ]),
        ("Management option (not an uncertainty)", "#0d366b", [
            ("AWD on half the Boro area, 15-30% saving", "AWD on half the Boro area"),
            ("AWD on all Boro area, 15-30% saving", "AWD on all the Boro area"),
        ]),
    ]
    known = {f for _, _, rows in GROUPS for f, _ in rows}
    assert known == set(tor.factor), set(tor.factor) ^ known
    # rows top to bottom, with a header row for each group
    layout, y = [], 0.0
    for g, col, rows in GROUPS:
        layout.append(("head", g, col, y)); y += 1.0
        for f, lab in rows:
            layout.append(("row", f, lab, col, y)); y += 1.0
        y += 0.35
    ymax = y - 0.35
    fig, axes = plt.subplots(1, 3, figsize=(W, 4.3), sharey=True,
                             gridspec_kw=dict(wspace=0.10, left=0.27, right=0.985, bottom=0.10, top=0.84))
    for k, (ax, (oc, olab, unit, mfmt)) in enumerate(zip(axes, OUTC)):
        t = tor[tor.outcome == oc].set_index("factor")
        span = max(t[["low_change", "high_change"]].abs().max().max(), 1e-9)
        ax.set_xlim(-1.18 * span, 1.18 * span)
        for item in layout:
            if item[0] == "head":
                continue
            _, f, lab, col, yy = item
            r = t.loc[f]
            lo, hi = sorted((r.low_change, r.high_change))
            if r.settings == 1:
                lo, hi = sorted((0.0, r.low_change))
            if abs(lo) < 1e-9 and abs(hi) < 1e-9:
                ax.plot(0, yy, "o", ms=3.0, mfc="white", mec=MUTED, mew=0.6, zorder=3)
                continue
            if r.settings == 1:  # one alternative: a thin stem from the main case to its value
                ax.hlines(yy, lo, hi, color=col, lw=1.0, zorder=2)
                v = r.low_change
                ax.plot(v, yy, "o", ms=5.2, color=col, mec="white", mew=0.6, zorder=4)
                ends = [v]
            else:
                if lo > 0 or hi < 0:  # range away from zero: dotted link back to the main case
                    ax.hlines(yy, min(0, lo), max(0, hi), color=MUTED, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
                ax.hlines(yy, lo, hi, color=col, lw=4.2, alpha=0.9, zorder=2, capstyle="round")
                ends = [lo, hi]
            if hi - lo >= 0.12 * span or r.settings == 1:
                txt = " / ".join(fmt_minus(e, 1 if abs(e) < 10 else 0).replace("-", "−") if e < 0 else
                                 ("+" + (f"{e:.1f}" if abs(e) < 10 else f"{e:.0f}")) for e in ends)
                xc = ends[0] if len(ends) == 1 else (lo + hi) / 2
                xc = max(min(xc, 0.82 * span), -0.82 * span)
                ax.text(xc, yy - 0.42, txt, ha="center", va="center", fontsize=MIN_PT, color=INK, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.02", fc="white", ec="none"))
        for item in layout:
            if item[0] == "head":
                ax.axhline(item[3] - 0.55, color=GRID, lw=0.6, zorder=0)
        ax.axvline(0, color=INK, lw=0.7, zorder=1)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(unit, fontsize=6.8, labelpad=2)
        m = t.iloc[0].main_value
        ax.set_title(f"{olab}\nmain case {mfmt.format(m)}", fontsize=7, loc="left", pad=4)
    rows = [it for it in layout if it[0] == "row"]
    axes[0].set_yticks([it[4] for it in rows])
    axes[0].set_yticklabels([it[2] for it in rows], fontsize=MIN_PT)
    from matplotlib.transforms import blended_transform_factory as _btf
    tr = _btf(fig.transFigure, axes[0].transData)
    for it in layout:
        if it[0] == "head":
            axes[0].text(0.012, it[3], it[1], transform=tr, ha="left", va="center", fontsize=6.8,
                         fontweight="bold", color=it[2])
    for ax in axes:
        ax.set_ylim(ymax - 0.4, -0.7)
    fig.suptitle("Budget 0.80: water, land and policy settings move the fallow; prices move only the net return",
                 x=0.012, ha="left", fontsize=8, fontweight="bold", y=0.985)
    fig.text(0.012, 0.925, "Change from the main case: bar = range over the alternatives; "
             "dot = one alternative; open circle on the zero line = no change.",
             fontsize=MIN_PT, color=MUTED, ha="left")
    save(fig, "Fig8_sensitivity")


def figs1():
    """Fig. S1 - data overview."""
    ya = pd.read_csv(X / "ext_18_regional_yield_area_by_year.csv")
    cr = pd.read_csv(X / "ext_19_yield_climate_correlation.csv")
    DIV = LinearSegmentedColormap.from_list("div", ["#1f5fb0", "#8fb8ec", "#ecebe7", "#f2a583", "#c2410c"])
    fig = plt.figure(figsize=(W, 4.7))
    gs = fig.add_gridspec(
        2, 6, height_ratios=[1, 1.15], hspace=0.5, wspace=1.1, left=0.07, right=0.985, bottom=0.1, top=0.93
    )
    for j, c in enumerate(CROPS):
        ax = fig.add_subplot(gs[0, 2 * j : 2 * j + 2])
        g = ya[ya.crop == c]
        ax.fill_between(
            g.year_end, g.district_yield_min, g.district_yield_max, color=CROP_COL[c], alpha=0.18, lw=0
        )
        ax.plot(
            g.year_end,
            g.regional_yield_t_ha,
            color=CROP_COL[c],
            lw=1.8,
            marker="osv^"[j % 3] if False else ["o", "s", "^"][j],
            ms=3.5,
            mec="white",
            mew=0.5,
        )
        ax.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
        ax.set_xticklabels(["'15", "'17", "'19", "'21", "'23", "'25"])
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(f'({"abc"[j]}) {CROP_LABEL[c]} yield', loc="left", fontweight="bold", pad=5)
        if j == 0:
            ax.set_ylabel("Yield (t/ha)")
        ax.axvspan(2022.5, 2025.5, color="#f3f2ee", zorder=0)
        ax.text(2024, ax.get_ylim()[0], "test", ha="center", va="bottom", fontsize=6, color=MUTED)
    gsb = gs[1, :].subgridspec(1, 3, width_ratios=[1, 0.34, 0.98], wspace=0)
    ax = fig.add_subplot(gsb[0, 0])
    yrs = sorted(ya.year_end.unique())
    bottom = np.zeros(len(yrs))
    for c in CROPS:
        v = ya[ya.crop == c].sort_values("year_end").regional_area_thousand_ha.to_numpy()
        ax.bar(
            yrs,
            v,
            bottom=bottom,
            width=0.72,
            color=CROP_COL[c],
            hatch=CROP_HATCH[c],
            edgecolor="white",
            linewidth=0.8,
            label=CROP_LABEL[c],
        )
        bottom += v
    ax.set_xticks(yrs)
    ax.set_xticklabels([f"'{str(y)[2:]}" for y in yrs])
    ax.set_ylabel("Area (thousand ha)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_ylim(0, bottom.max() * 1.18)
    ax.legend(loc="upper left", ncol=3, handlelength=1.3, columnspacing=1.1)
    panel(ax, "d", "Cropped area of the three crops, 16 districts")
    ax = fig.add_subplot(gsb[0, 2])
    VAR = [
        ("year_trend", "Year trend"),
        ("terminal_tmax_c", "Terminal max. temp."),
        ("season_tmin_c", "Season min. temp."),
        ("season_rh_pct", "Relative humidity"),
        ("season_rain_mm", "Season rainfall"),
        ("monsoon_prev_rain_mm", "Previous monsoon rain"),
    ]
    M = np.array(
        [
            [
                cr[(cr.crop == c) & (cr.variable == v)][col].iloc[0]
                for col in ("pearson_r", "pearson_r_within_district")
                for c in CROPS
            ]
            for v, _ in VAR
        ]
    )
    ax.imshow(M, cmap=DIV, vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            ax.text(
                k,
                i,
                f"{M[i, k]:+.2f}",
                ha="center",
                va="center",
                fontsize=6.4,
                color="white" if abs(M[i, k]) > 0.5 else INK,
            )
    ax.set_xticks(range(6))
    ax.set_xticklabels(["Boro", "Wheat", "Potato"] * 2)
    ax.set_yticks(range(len(VAR)))
    ax.set_yticklabels([l for _, l in VAR])
    ax.tick_params(length=0)
    ax.axvline(2.5, color="white", lw=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(1, -0.72, "Pooled", ha="center", va="bottom", fontsize=6.8, color=MUTED)
    ax.text(4, -0.72, "Within district", ha="center", va="bottom", fontsize=6.8, color=MUTED)
    ax.set_title("(e) Correlation of yield with predictors (r)", loc="left", fontweight="bold", pad=14)
    save(fig, "FigS1_crop_data")


def figs2():
    """Fig. S2 - SHAP (hindcast GBT, descriptive)."""
    shap = pd.read_csv(R / "04_gbt_shap_values.csv")
    pan = pd.read_csv(I / "analysis_panel_full.csv")
    pan["year_trend"] = pan.year_end - pan.year_end.min()
    pan["wheat_postbreak"] = (pan.year_end >= 2018).astype(int)
    FEATS = [
        ("year_trend", "Year trend"),
        ("district_aggregate", "District effects"),
        ("structure", "Variety / structure term"),
        ("terminal_tmax_c", "Terminal max. temp."),
        ("season_tmin_c", "Season min. temp."),
        ("season_rain_mm", "Season rainfall"),
        ("monsoon_prev_rain_mm", "Previous monsoon rain"),
        ("season_rh_pct", "Relative humidity"),
    ]
    STRUCT = {"Boro Rice": "hybrid_area_share", "Wheat": "wheat_postbreak", "Potato": "hyv_area_share"}
    VAL = LinearSegmentedColormap.from_list("val", ["#1f5fb0", "#8fb8ec", "#d9d8d3", "#f2a583", "#c2410c"])
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(W, 3.7))
    gs = fig.add_gridspec(1, 3, wspace=0.08, left=0.17, right=0.93, bottom=0.15, top=0.9)
    for j, c in enumerate(CROPS):
        ax = fig.add_subplot(gs[j])
        s = shap[shap.crop == c].rename(columns={STRUCT[c]: "structure"})
        v = (
            pan[pan.crop == c]
            .rename(columns={STRUCT[c]: "structure"})
            .merge(
                s[["district", "year_end"]], on=["district", "year_end"], how="right", validate="one_to_one"
            )
        )
        tot = s[[f for f, _ in FEATS]].abs().mean()
        pct = 100 * tot / tot.sum()
        for i, (f, lab) in enumerate(FEATS):
            y = len(FEATS) - 1 - i + rng.uniform(-0.28, 0.28, len(s))
            if f == "district_aggregate":
                ax.scatter(s[f], y, s=5, color="#8a8984", lw=0, alpha=0.8, zorder=2)
            else:
                z = v[f].astype(float).to_numpy()
                span = z.max() - z.min()
                ax.scatter(
                    s[f],
                    y,
                    s=5,
                    c=(z - z.min()) / span if span > 0 else np.full(len(z), 0.5),
                    cmap=VAL,
                    vmin=0,
                    vmax=1,
                    lw=0,
                    zorder=2,
                )
            ax.text(
                1.0,
                len(FEATS) - 1 - i,
                f"{pct[f]:.0f}%",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.2,
                color=MUTED,
            )
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        ax.set_ylim(-0.6, len(FEATS) - 0.4)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        lim = np.abs(s[[f for f, _ in FEATS]].to_numpy()).max() * 1.08
        ax.set_xlim(-lim, lim * 1.25)
        ax.set_yticks(range(len(FEATS)))
        ax.set_yticklabels([l for _, l in FEATS][::-1] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title(f'({"abc"[j]}) {CROP_LABEL[c]}', loc="left", fontweight="bold", pad=5)
        if j == 1:
            ax.set_xlabel(
                "SHAP value: contribution to predicted yield (t/ha); right-hand number = share of mean |SHAP|"
            )
    cax = fig.add_axes([0.945, 0.3, 0.012, 0.45])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=VAL), cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6.3)
    cb.set_label("Predictor value", fontsize=6.5, labelpad=-6)
    save(fig, "FigS2_shap")


def figs3():
    """Fig. S3 - RAWSI."""
    t3 = pd.read_csv(T / "TableS4_rawsi.csv").sort_values("rank")
    yy = np.arange(len(t3))[::-1]
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(W, 3.5),
        sharey=True,
        gridspec_kw=dict(
            width_ratios=[1, 1, 1, 1.15, 1.5], wspace=0.1, left=0.15, right=0.99, bottom=0.14, top=0.9
        ),
    )
    for ax, (col, title, colr) in zip(
        axes[:4],
        [
            ("groundwater_component", "Groundwater trend", BLUES[2]),
            ("demand_component", "Crop-mix demand", BLUES[2]),
            ("deficit_component", "Climate deficit", BLUES[2]),
            ("RAWSI", "RAWSI (mean of three)", BLUES[4]),
        ],
    ):
        ax.barh(yy, t3[col], height=0.62, color=colr, edgecolor="white", linewidth=0.4)
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=7.5, pad=4)
    for yi, v in zip(yy, t3.RAWSI):
        axes[3].text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=6.2)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([f"{r}  {d}" for r, d in zip(t3["rank"], t3.district)])
    axes[1].set_xlabel("Normalised component (0–1)")
    ax = axes[4]
    ax.hlines(yy, t3.best_rank_20_variants, t3.worst_rank_20_variants, color=MUTED, lw=1.6)
    ax.plot(t3["rank"], yy, "o", ms=4.5, color=BLUES[5], mec="white", mew=0.6, zorder=3, label="Primary rank")
    ax.plot([], [], color=MUTED, lw=1.6, label="Range over 20 variants")
    ax.set_xlim(0.3, 16.7)
    ax.set_xticks([1, 5, 10, 16])
    ax.axvline(5.5, color=MUTED, lw=0.5, ls=(0, (2, 2)))
    ax.text(5.7, yy[0] + 0.1, "top 5", ha="left", va="center", fontsize=6.2, color=MUTED)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Rank stability", fontsize=7.5, pad=4)
    ax.set_xlabel("Rank (1 = most scarce)")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 0.02),
        handlelength=1.5,
        fontsize=6.0,
        framealpha=0.9,
        edgecolor="none",
    )
    save(fig, "FigS3_rawsi")


def figs4():
    """Fig. S4 - decision-time forecast evaluation for all four allocation crops."""
    t2 = pd.read_csv(T / "Table2_forecast_accuracy.csv")
    fc = pd.read_csv(F / "decision_time_forecasts.csv")
    MCOL = {
        "Elastic Net": "EN_cutoff2",
        "Persistence": "Persistence_cutoff2",
        "Climatology": "Climatology_cutoff2",
    }
    fig = plt.figure(figsize=(W, 5.65))
    gs = fig.add_gridspec(
        2, 8, height_ratios=[1.18, 1], hspace=0.46, wspace=1.05,
        left=0.065, right=0.99, bottom=0.09, top=0.94
    )
    forecast_crops = CROPS_A  # four crops forecast in Stage 4, including maize
    for j, c in enumerate(forecast_crops):
        ax = fig.add_subplot(gs[0, 2 * j : 2 * j + 2])
        g = fc[fc.crop == c]
        lo, hi = min(g.yield_t_ha.min(), g.EN_cutoff2.min(), g.Persistence_cutoff2.min()), max(
            g.yield_t_ha.max(), g.EN_cutoff2.max(), g.Persistence_cutoff2.max()
        )
        pad = 0.06 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
        ax.plot(
            g.yield_t_ha, g.Persistence_cutoff2, "D", ms=3.0,
            mfc="white", mec=MODEL_COL["Persistence"], mew=0.8,
            zorder=2, label="Persistence",
        )
        ax.plot(
            g.yield_t_ha, g.EN_cutoff2, "o", ms=3.2,
            color=MODEL_COL["Elastic Net"], mec="white", mew=0.35,
            zorder=3, label="Elastic Net",
        )
        r = {m: t2[(t2.crop == c) & (t2.model == m)].iloc[0] for m in ("Elastic Net", "Persistence")}
        ax.text(
            0.04, 0.97,
            f"RMSE: EN {r['Elastic Net'].RMSE_t_ha:.2f} | Pers. {r['Persistence'].RMSE_t_ha:.2f}\n"
            f"R²: EN {fmt_minus(r['Elastic Net'].R2)} | Pers. {fmt_minus(r['Persistence'].R2)}",
            transform=ax.transAxes, va="top", fontsize=4.8, linespacing=1.3,
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi + 0.17 * (hi - lo))
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel("Observed yield (t/ha)", fontsize=6)
        ax.set_title(f'({"abcd"[j]}) {CROP_LABEL[c]}', loc="left", fontweight="bold", pad=4, fontsize=7)
        ax.tick_params(labelsize=5.5, pad=1)
        if j == 0:
            ax.set_ylabel("Forecast yield (t/ha)", fontsize=6)

    ax = fig.add_subplot(gs[1, 0:4])
    xs = np.arange(len(forecast_crops))
    wbar = 0.34
    for k, m in enumerate(["Elastic Net", "Persistence"]):
        v = [t2[(t2.crop == c) & (t2.model == m)].skill_vs_climatology.iloc[0] for c in forecast_crops]
        xloc = xs + (k - 0.5) * (wbar + 0.025)
        ax.bar(
            xloc, v, wbar, color=MODEL_COL[m], hatch=MODEL_HATCH[m],
            edgecolor="white", linewidth=0.5, label=m,
        )
        for xi, vi in zip(xloc, v):
            ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([CROP_LABEL[c] for c in forecast_crops], fontsize=6)
    ax.set_ylim(0, 0.64)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_ylabel("Skill vs climatology", fontsize=6)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8, fontsize=5.5,
              bbox_to_anchor=(-0.02, 1.03), frameon=False)
    panel(ax, "e", "Forecast skill, 2023–2025 (48 forecasts per crop)")

    ax = fig.add_subplot(gs[1, 4:8])
    pos, data, cols = [], [], []
    models = list(MCOL)
    for j, c in enumerate(forecast_crops):
        g = fc[fc.crop == c]
        for k, m in enumerate(models):
            pos.append(j * 4 + k)
            data.append((100 * (g[MCOL[m]] - g.yield_t_ha) / g.yield_t_ha).to_numpy())
            cols.append(MODEL_COL[m])
    bp = ax.boxplot(
        data, positions=pos, widths=0.58, patch_artist=True, showfliers=True,
        flierprops=dict(marker="o", ms=1.7, mfc=MUTED, mec="none"),
        medianprops=dict(color=INK, lw=0.8),
        whiskerprops=dict(color=MUTED, lw=0.6),
        capprops=dict(color=MUTED, lw=0.6),
        boxprops=dict(linewidth=0.45, edgecolor="white"),
    )
    for patch, colr, k in zip(bp["boxes"], cols, range(len(cols))):
        patch.set_facecolor(colr)
        patch.set_hatch(list(MODEL_HATCH.values())[k % 3])
    ax.axhline(0, color=MUTED, lw=0.55)
    ax.set_xticks([1, 5, 9, 13])
    ax.set_xticklabels([CROP_LABEL[c] for c in forecast_crops], fontsize=6)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_ylabel("Forecast error (% of observed yield)", fontsize=6)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    for m in MCOL:
        ax.bar([np.nan], [np.nan], color=MODEL_COL[m], hatch=MODEL_HATCH[m],
               edgecolor="white", label=m)
    ax.legend(loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.5,
              fontsize=5.0, bbox_to_anchor=(-0.02, 1.03), frameon=False)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    panel(ax, "f", "Forecast error distribution by model")
    save(fig, "FigS4_forecasts")


def figs5():
    """Fig. S5 - potato price risk."""
    gm = pd.read_csv(X / "ext_12_gross_margin_objective.csv")
    sw = pd.read_csv(X / "ext_14_potato_price_sweep.csv")
    sw = sw[sw.plan == "free"]
    econ = pd.read_csv(I / "crop_economics_scenarios.csv").set_index(["crop", "item"]).value
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(W, 2.9), gridspec_kw=dict(wspace=0.26, left=0.075, right=0.985, bottom=0.19, top=0.88)
    )
    high = gm[(gm.plan=="free") & (gm.budget_ratio==0.8) & (gm.objective=="gross_margin_potato_high")].copy()
    high["potato_price_Tk_per_kg"] = econ[("Potato","price_high")]
    if high.potato_price_Tk_per_kg.iloc[0] > sw.potato_price_Tk_per_kg.max():
        sw = pd.concat([sw,high],ignore_index=True)
    for c, col, mk in zip(CROPS_A + ["Fallow"], LAND_COLS, ["o", "s", "^", "v", "D"]):
        colr = "#8a8984" if c == "Fallow" else CROP_COL[c]
        ax.plot(sw.potato_price_Tk_per_kg, sw[col], color=colr, lw=1.6, marker=mk, ms=2.6, markevery=4)
        ax.text(
            35.2, sw[col].iloc[-1], "Fallow" if c == "Fallow" else CROP_LABEL[c], va="center", fontsize=6.6
        )
    for key, lab in [("price_low", "low"), ("price_mid", "mid"), ("price_high", "high")]:
        p = float(econ[("Potato", key)])
        ax.axvline(p, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.text(p + 0.3, 62, lab, ha="left", va="center", fontsize=MIN_PT, color=MUTED)
    ax.set_xlim(6, 41)
    ax.set_xticks([6, 10, 14, 18, 22, 26, 30, 34])
    ax.set_ylim(0, 65)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_bounds(6, 35)
    ax.set_xlabel("Potato harvest-time price (Tk per kg)")
    ax.set_ylabel("Share of the land pool (%)")
    ax.xaxis.set_label_coords(0.42, -0.15)
    panel(ax, "a", "Net-return plan (free fallow) vs potato price, budget 0.80")
    PLANS = [
        ("gross_margin_potato_mid", "Net-return plan", "o"),
        ("food_energy", "Food-energy plan", "s"),
        ("gross_margin_potato_low", "No-potato plan", "^"),
    ]
    xs = np.arange(3)
    for k, (o, lab, mk) in enumerate(PLANS):
        r = gm[np.isclose(gm.budget_ratio, 0.8) & (gm.plan == "free") & (gm.objective == o)].iloc[0]
        v = [r[f"gross_margin_billion_Tk_potato_{s}"] for s in ("low", "mid", "high")]
        ax2.plot(
            xs,
            v,
            color=[INK, MUTED, BLUES[4]][k],
            lw=1.2,
            marker=mk,
            ms=4.5,
            mfc=["white", MUTED, BLUES[4]][k],
            mew=1,
            label=lab,
        )
        for xi, vi in zip(xs, v):
            if xi != 1:
                ax2.text(
                    xi + (0.1 if xi == 0 else -0.1),
                    vi + ((8 if k == 2 else -7 if xi == 0 else 7) if k else (-5 if xi == 0 else 7)),
                    fmt_minus(vi, 0),
                    ha="left" if xi == 0 else "right",
                    va="center",
                    fontsize=6.3,
                )
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(
        [
            f'Low\nTk {econ[("Potato","price_low")]:.2f}',
            f'Mid\nTk {econ[("Potato","price_mid")]:.2f}',
            f'High\nTk {econ[("Potato","price_high")]:.2f}',
        ]
    )
    ax2.set_xlim(-0.3, 2.3)
    ax2.set_ylabel("Regional net return (billion Tk)")
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", handlelength=1.6)
    panel(ax2, "b", "What each plan earns at three potato prices")
    save(fig, "FigS5_potato_price")


def figs6():
    """Fig. S6 - decision value + shadow price maps."""
    t7 = pd.read_csv(T / "Table4_decision_value.csv")
    t7 = t7[t7.plan == "free"]
    sh = pd.read_csv(X / "ext_15_shadow_prices.csv")
    sh = sh[
        (sh.objective == "gross_margin") & (sh.plan == "free") & np.isclose(sh.budget_ratio, 0.8)
    ].set_index("district")
    BCOL = {
        "Persistence": MODEL_COL["Persistence"],
        "Climatology": MODEL_COL["Climatology"],
        "District trend": "#008300",
    }
    BMK = {"Persistence": "o", "Climatology": "D", "District trend": "s"}
    fig = plt.figure(figsize=(W, 3.9))
    axa = None
    for k_obj, (objective, olab, unit, box) in enumerate(
        (
            ("food_energy", "Food energy", "pp of oracle", [0.165, 0.60, 0.23, 0.30]),
            ("gross_margin", "Net return", "Tk per ha", [0.165, 0.14, 0.23, 0.30]),
        )
    ):
        ax = fig.add_axes(box)
        axa = axa or ax
        ypos = []
        labels = []
        ax.axvline(0, color=MUTED, lw=0.6)
        for j, rho in enumerate((0.8, 0.9, 1.0)):
            y = -j
            for k, comp in enumerate(("Persistence", "Climatology", "District trend")):
                r = t7[
                    (t7.objective == objective) & np.isclose(t7.budget_ratio, rho) & (t7.EN_vs == comp)
                ].iloc[0]
                yy_ = y - (k - 1) * 0.24
                ax.hlines(yy_, r.bootstrap95_low, r.bootstrap95_high, color=BCOL[comp], lw=1.1)
                ax.plot(
                    r.mean_difference,
                    yy_,
                    BMK[comp],
                    ms=3.8,
                    color=BCOL[comp],
                    mec="white",
                    mew=0.5,
                    zorder=3,
                )
            labels.append(f"Budget {rho:.2f}")
            ypos.append(y)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"{olab}: EN minus benchmark ({unit})", fontsize=6.6)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(-2.6, 0.6)
        if k_obj == 0:
            for comp in ("Persistence", "Climatology", "District trend"):
                ax.plot([], [], BMK[comp], ms=3.8, color=BCOL[comp], label=f"vs {comp.lower()}")
    ax = axa
    ax.legend(
        loc="lower left",
        handletextpad=0.2,
        fontsize=5.9,
        ncol=3,
        bbox_to_anchor=(-0.62, 0.99),
        frameon=False,
        columnspacing=0.6,
    )
    ax.set_title("(a) Regret difference, free fallow", loc="left", fontweight="bold", pad=14, x=-0.62)
    for k, (col, cmap, vmax, title, label) in enumerate(
        [
            ("water_value_per_1000_m3", SEQ, 55, "Value of 1000 m³ more water", "thousand Tk per 1000 m³"),
            (
                "boro_floor_cost_per_ha",
                ORANGES,
                350,
                "Cost of one more hectare of Boro",
                "thousand Tk per hectare",
            ),
        ]
    ):
        axm = fig.add_axes([0.435 + 0.285 * k, 0.2, 0.27, 0.7])
        vmax = max(
            vmax,
            (
                float(np.ceil(sh[col].max() / 1e3 / 50) * 50)
                if sh[col].max() > 1e3
                else float(np.ceil(sh[col].max() / 10) * 10)
            ),
        )
        small_map(axm, sh[col], cmap, 0, vmax, f'({"bc"[k]}) {title}', label + ", budget 0.80", "{:.0f}")
    save(fig, "FigS6_decision_value_dual_values")


FIGURES = {
    "Fig1": (fig1, "Fig1_study_area"),
    "Fig2": (fig2, "Fig2_framework"),
    "Fig3": (fig3, "Fig3_feasibility"),
    "Fig4": (fig4, "Fig4_plans"),
    "Fig5": (fig5, "Fig5_robust_budgets"),
    "Fig6": (fig6, "Fig6_awd_water_value"),
    "Fig7": (fig7, "Fig7_low_water_crops"),
    "Fig8": (fig8, "Fig8_sensitivity"),
    "FigS1": (figs1, "FigS1_crop_data"),
    "FigS2": (figs2, "FigS2_shap"),
    "FigS3": (figs3, "FigS3_rawsi"),
    "FigS4": (figs4, "FigS4_forecasts"),
    "FigS5": (figs5, "FigS5_potato_price"),
    "FigS6": (figs6, "FigS6_decision_value_dual_values"),
}

if __name__ == "__main__":
    wanted = args.only or list(FIGURES)
    unknown = set(wanted) - set(FIGURES)
    if unknown:
        raise SystemExit(f"Unknown figure(s): {sorted(unknown)}; choose from {list(FIGURES)}")
    for key in wanted:
        draw, file_name = FIGURES[key]
        draw()
        print("Figure written:", file_name, flush=True)
