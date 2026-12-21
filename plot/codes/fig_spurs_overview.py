#!/usr/bin/env python
"""S5 figure: SPURS overview — one probe signal drives three decisions (1 -> 3 -> 1).

Schematic, not data-driven.  Draws the method's core topology rather than
reading any run artifacts: a lightweight TF-IDF logistic-regression probe
emits one set of out-of-fold posteriors that fans out into three consumers —

    SELECT    BIO-IS selection (redundancy + noise) -> the retained set
    SCHEDULE  easy-to-hard curriculum over the survivors
    WEIGHT    redundancy- and noise-aware loss weighting

— which jointly control a single ModernBERT fine-tuning run.

The figure is grayscale-safe: each of the three consumers is encoded by colour
*and* hatch *and* an explicit word label, so colour is never the only channel.
In-image text is kept to labels plus the math anchors; the explanatory caption
lives in the .tex, not the raster.

Nothing here trains, fits, evaluates or selects.  ``torch`` / ``transformers``
are asserted absent by ``_style``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _style  # noqa: E402  (installs the no-torch guard)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

NAME = "fig_spurs_overview"

# Okabe-Ito accents (from _style), reused so the figure matches the rest of S5.
C_DATA = "#999999"     # grey border, white fill
C_PROBE = "#56B4E9"    # sky blue (lightweight / cheap)
C_BUS = "#0072B2"      # blue (the shared signal spine)
C_REDUCE = "#009E73"   # bluish green (selection)
C_SCHEDULE = "#E69F00"  # orange (curriculum)
C_WEIGHT = "#CC79A7"   # reddish purple (weighting)
C_FINE = "#000000"     # black (the proposal / output)

FILL = {
    "data": "white",
    "probe": "#EAF3FB",
    "reduce": "#E2F3ED",
    "schedule": "#FDF0DC",
    "weight": "#F5E9F1",
    "fine": "#F5F5F5",
}
HATCH = {"reduce": None, "schedule": "///", "weight": "..."}
MODULE_COLOR = {"reduce": C_REDUCE, "schedule": C_SCHEDULE, "weight": C_WEIGHT}


def _box(ax, x0, y0, w, h, fc, ec, hatch=None, lw=0.9, ls="-") -> None:
    """Rounded box in data units."""
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.10",
        linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, hatch=hatch,
        zorder=2,
    ))


def _arrow(ax, xy, xytext, color, lw=1.0) -> None:
    ax.annotate(
        "", xy=xy, xytext=xytext,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                        shrinkA=0, shrinkB=0, mutation_scale=9,
                        joinstyle="miter"),
        zorder=3,
    )


def draw() -> plt.Figure:
    _style.apply_style()
    fig = plt.figure(figsize=(7.2, 3.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # --- geometry (x0, y0, w, h) ---------------------------------------------
    data = (0.30, 2.55, 1.65, 1.00)
    probe = (2.35, 2.20, 2.50, 1.70)
    stem = 5.05                          # x where the fan-out leaves the probe
    modules = {                           # x0, y0, w, h, centre-y
        "reduce":   (5.30, 4.10, 3.20, 1.25, 4.725),
        "schedule": (5.30, 2.40, 3.20, 1.25, 3.025),
        "weight":   (5.30, 0.70, 3.20, 1.25, 1.325),
    }
    fine = (8.90, 2.20, 2.20, 1.70)

    # --- left: data ----------------------------------------------------------
    _box(ax, *data, FILL["data"], C_DATA)
    ax.text(data[0] + data[2] / 2, data[1] + data[3] / 2 + 0.22,
            "training data", ha="center", va="center", fontsize=7.5)
    ax.text(data[0] + data[2] / 2, data[1] + data[3] / 2 - 0.24,
            r"$\mathcal{D}=\{(x_i,y_i)\}$", ha="center", va="center",
            fontsize=6.5)

    # --- probe (dashed = cheap) ---------------------------------------------
    _box(ax, *probe, FILL["probe"], C_PROBE, lw=1.0, ls=(0, (4, 2)))
    ax.text(probe[0] + probe[2] / 2, probe[1] + probe[3] / 2 + 0.38,
            "shared probe", ha="center", va="center", fontsize=8.0,
            fontweight="bold", color=C_BUS)
    ax.text(probe[0] + probe[2] / 2, probe[1] + probe[3] / 2 - 0.06,
            "TF-IDF + OOF\nlogistic regression",
            ha="center", va="center", fontsize=6.8, linespacing=1.3)
    ax.text(probe[0] + probe[2] / 2, probe[1] - 0.10,
            "~2--3\\% of total cost", ha="center", va="top",
            fontsize=6.5, color=C_DATA, style="italic")

    # data -> probe
    _arrow(ax, (probe[0], 3.05), (data[0] + data[2], 3.05), C_DATA, lw=1.0)

    # --- shared stem + fan-out ----------------------------------------------
    _arrow(ax, (stem, 3.05), (probe[0] + probe[2], 3.05), C_BUS, lw=2.6)
    ax.text(4.55, 5.80, "out-of-fold posteriors $\\mathbf{p}_i$",
            ha="center", va="center", fontsize=7.2, color=C_BUS)

    for key in ("reduce", "schedule", "weight"):
        x0, y0, w, h, cy = modules[key]
        _arrow(ax, (x0, cy), (stem, 3.05), C_BUS, lw=0.9)

    # --- three consumers -----------------------------------------------------
    def _module(key, title, lines):
        color = MODULE_COLOR[key]
        x0, y0, w, h, cy = modules[key]
        _box(ax, x0, y0, w, h, FILL[key], color, hatch=HATCH[key])
        ax.text(x0 + w / 2, cy + 0.34, title, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=color)
        ax.text(x0 + w / 2, cy - 0.26, lines, ha="center", va="center",
                fontsize=6.8, linespacing=1.4)

    _module("reduce", "SELECT",
            r"$\beta{=}0.3,\ \theta{=}0.2$" "\n"
            r"$\rightarrow\, \mathcal{D}_{\mathrm{IS}}$")
    _module("schedule", "SCHEDULE",
            r"$\tilde{d}_i=\max(d_i,\gamma_i)$" "\n"
            r"Clean $\subset$ Diverse $\subset$ Hard")
    _module("weight", "WEIGHT",
            r"$w_i=(1-\lambda_r r_i)(1-\lambda_n\gamma_i)$")

    # --- right: fine-tune ----------------------------------------------------
    _box(ax, *fine, FILL["fine"], C_FINE, lw=1.2)
    ax.text(fine[0] + fine[2] / 2, fine[1] + fine[3] / 2 + 0.20,
            "ModernBERT", ha="center", va="center", fontsize=8.0,
            fontweight="bold", color=C_FINE)
    ax.text(fine[0] + fine[2] / 2, fine[1] + fine[3] / 2 - 0.26,
            "fine-tune", ha="center", va="center", fontsize=7.5)
    ax.text(fine[0] + fine[2] / 2, fine[1] - 0.10,
            "time $-$51 to $-$61\\%", ha="center", va="top",
            fontsize=6.3, color=C_FINE)

    # consumers -> fine-tune (converging onto the left edge)
    _arrow(ax, (fine[0], 3.55),
           (modules["reduce"][0] + modules["reduce"][2], modules["reduce"][4]),
           C_DATA, lw=0.9)
    _arrow(ax, (fine[0], 3.05),
           (modules["schedule"][0] + modules["schedule"][2], modules["schedule"][4]),
           C_DATA, lw=0.9)
    _arrow(ax, (fine[0], 2.55),
           (modules["weight"][0] + modules["weight"][2], modules["weight"][4]),
           C_DATA, lw=0.9)

    return fig


def main() -> None:
    _style.assert_no_ml()
    fig = draw()
    _style.save_fig(fig, NAME)
    plt.close(fig)
    _style.assert_no_ml()
    print(f"{NAME}: schematic overview (1 -> 3 -> 1)")


if __name__ == "__main__":
    main()
