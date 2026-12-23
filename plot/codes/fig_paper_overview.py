#!/usr/bin/env python
"""Paper Figure 1 (overview): Two controls change the reading of SPURS.

Panel (a): Short full-data run on Yelp-2013 (ModernBERT, seed 42).
  Shows per-fold end-to-end time (seconds) and pooled macro-F1 for Raw@6,
  SPURS, and Raw@2.
Panel (b): Controlling class balance on Reuters-90 (ModernBERT & RoBERTa,
  seeds 42, 1042, 2042). Shows SPURS - Raw-min5 (pp) with paired 90%
  bootstrap intervals and a +/-1 pp descriptive band.

Follows the shared repository style in ``plot/codes/_style.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style  # noqa: E402  (installs no-torch guard)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAME = "fig_paper_overview"


def main() -> None:
    _style.apply_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(6.7, 2.35),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.36},
    )

    # ------------------------------------------------------------------
    # Panel (a): Yelp-2013 time vs. macro-F1 (ModernBERT, seed 42)
    # ------------------------------------------------------------------
    methods = ["Raw@6", "SPURS", "Raw@2"]
    times = [19981, 7775, 7137]
    f1s = [0.644, 0.652, 0.673]
    deltas = ["+0.007", "--", "-0.021"]
    colors_a = [
        _style.SERIES_COLOR["Raw@6"],
        _style.SERIES_COLOR["SPURS"],
        _style.OKABE_ITO["bluish_green"],
    ]
    y_pos = np.arange(len(methods))[::-1]

    bars = ax_a.barh(
        y_pos,
        [t / 1000.0 for t in times],
        height=0.52,
        color=colors_a,
        edgecolor="#222222",
        linewidth=0.6,
        alpha=0.9,
    )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(methods, fontweight="bold")
    ax_a.set_xlabel("End-to-end time per fold (×10³ s)")
    ax_a.set_xlim(0, 24.5)
    ax_a.set_title("(a) Short full-data run: Yelp-2013", loc="left", fontweight="bold", pad=6)

    for bar, t, f1, d in zip(bars, times, f1s, deltas):
        w = bar.get_width()
        label = f"{t:,} s · F1 {f1:.3f}" if d == "--" else f"{t:,} s · F1 {f1:.3f} (Δ {d})"
        if w > 15.0:
            ax_a.text(
                w - 0.5,
                bar.get_y() + bar.get_height() / 2.0,
                label,
                va="center",
                ha="right",
                fontsize=7.0,
                fontweight="bold",
                color="white",
            )
        else:
            ax_a.text(
                w + 0.45,
                bar.get_y() + bar.get_height() / 2.0,
                label,
                va="center",
                ha="left",
                fontsize=7.0,
                color="#111111",
            )

    # ------------------------------------------------------------------
    # Panel (b): Reuters-90 SPURS - Raw-min5 (pp, paired 90% CIs)
    # ------------------------------------------------------------------
    # (label, point, lo, hi, encoder)
    rows = [
        ("s42", -1.72, -2.74, -0.73, "ModernBERT"),
        ("s1042", -2.82, -3.92, -1.70, "ModernBERT"),
        ("s2042", -5.87, -6.90, -4.72, "ModernBERT"),
        ("s42", 2.54, 1.08, 3.72, "RoBERTa"),
        ("s1042", -0.54, -2.17, 1.13, "RoBERTa"),
        ("s2042", 1.32, -0.26, 2.51, "RoBERTa"),
    ]
    ys = [5.3, 4.3, 3.3, 2.0, 1.0, 0.0]

    ax_b.axvspan(-1.0, 1.0, color="#E8EEF2", zorder=0, label="±1 pp band")
    ax_b.axvline(0.0, color="#555555", linewidth=0.7, linestyle="--", zorder=1)
    ax_b.axhline(2.65, color="#CCCCCC", linewidth=0.5, linestyle=":", zorder=1)

    enc_style = {
        "ModernBERT": (_style.OKABE_ITO["vermillion"], "s"),
        "RoBERTa": (_style.OKABE_ITO["blue"], "o"),
    }

    for y, (seed, pt, lo, hi, enc) in zip(ys, rows):
        col, mk = enc_style[enc]
        ax_b.plot([lo, hi], [y, y], color=col, linewidth=1.35, zorder=2)
        ax_b.plot(
            pt, y,
            marker=mk,
            color=col,
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=3,
        )
        ax_b.text(
            5.85, y,
            f"{pt:+.2f}",
            va="center", ha="right",
            fontsize=7.2, fontweight="bold", color=col,
        )

    ax_b.text(-7.4, 5.75, "ModernBERT", fontsize=7.5, fontweight="bold", color=_style.OKABE_ITO["vermillion"])
    ax_b.text(-7.4, 2.40, "RoBERTa", fontsize=7.5, fontweight="bold", color=_style.OKABE_ITO["blue"])

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax_b.set_xlim(-7.6, 6.0)
    ax_b.set_ylim(-0.6, 6.2)
    ax_b.set_xticks([-6, -3, 0, 3])
    ax_b.set_xticklabels(["-6", "-3", "0", "+3"])
    ax_b.set_xlabel("SPURS − Raw-min5 (pp; paired 90% CI)")
    ax_b.set_title("(b) Controlling balance: Reuters-90", loc="left", fontweight="bold", pad=6)

    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.09, right=0.98)
    _style.save_fig(fig, NAME)
    plt.close(fig)


if __name__ == "__main__":
    main()
