#!/usr/bin/env python
"""Paper Figure 3 (time-quality): Balance control on Reuters-90 time--quality plane.

Two panels: (a) ModernBERT and (b) RoBERTa.
Each point averages the three seedwise fixed-90-class pooled macro-F1 scores
and mean end-to-end fold times (descriptive summary, matching Table 4).

Follows ``plot/codes/_style.py`` (Okabe-Ito palette + distinct shapes).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style  # noqa: E402  (installs no-torch guard)

import matplotlib.pyplot as plt  # noqa: E402

NAME = "fig_paper_time_quality"


def main() -> None:
    _style.apply_style()

    fig, (ax_m, ax_r) = plt.subplots(1, 2, figsize=(6.3, 2.25), gridspec_kw={"wspace": 0.28})

    # F1: three-seed means of Table 4. Times: mean total_run_time_s over 15 runs.
    # Recompute with analysis/paper/verify_paper_tables.py.
    # ModernBERT: SPURS 417.3s / .3248, Raw-min2 423.8s / .3565, Raw-min5 425.0s / .3595
    # RoBERTa:    SPURS 341.0s / .4213, Raw-min2 319.6s / .3935, Raw-min5 314.9s / .4103
    panels = [
        (
            ax_m,
            "(a) ModernBERT",
            {"SPURS": (417.3, 0.3248), "Raw-min2": (423.8, 0.3565), "Raw-min5": (425.0, 0.3595)},
            (402, 438),
            (0.30, 0.372),
            [405, 415, 425, 435],
            [0.30, 0.32, 0.34, 0.36],
            {"SPURS": (4, -10, "left"), "Raw-min2": (-5, -10, "right"), "Raw-min5": (5, 5, "left")},
        ),
        (
            ax_r,
            "(b) RoBERTa",
            {"SPURS": (341.0, 0.4213), "Raw-min2": (319.6, 0.3935), "Raw-min5": (314.9, 0.4103)},
            (300, 352),
            (0.38, 0.438),
            [305, 320, 335, 350],
            [0.38, 0.40, 0.42, 0.44],
            {"SPURS": (-6, 5, "right"), "Raw-min2": (5, -6, "left"), "Raw-min5": (-6, 5, "right")},
        ),
    ]

    raw_col = _style.OKABE_ITO["vermillion"]
    spurs_col = _style.SERIES_COLOR["SPURS"]

    for ax, title, pts, xlim, ylim, xticks, yticks, offsets in panels:
        ax.grid(True, linestyle=":", linewidth=0.45, alpha=0.5, zorder=0)

        # Dashed connector Raw-min2 -> Raw-min5
        ax.plot(
            [pts["Raw-min2"][0], pts["Raw-min5"][0]],
            [pts["Raw-min2"][1], pts["Raw-min5"][1]],
            color=raw_col,
            linestyle="--",
            linewidth=1.0,
            zorder=2,
        )

        # SPURS: black star (repo convention)
        ax.scatter(
            [pts["SPURS"][0]], [pts["SPURS"][1]],
            marker="*", s=95, color=spurs_col, edgecolor="white", linewidth=0.4, zorder=4,
        )
        # Raw-min2: filled circle
        ax.scatter(
            [pts["Raw-min2"][0]], [pts["Raw-min2"][1]],
            marker="o", s=38, color=raw_col, edgecolor="white", linewidth=0.4, zorder=3,
        )
        # Raw-min5: open circle
        ax.scatter(
            [pts["Raw-min5"][0]], [pts["Raw-min5"][1]],
            marker="o", s=46, facecolor="white", edgecolor=raw_col, linewidth=1.4, zorder=4,
        )

        for lbl, (x, y) in pts.items():
            dx, dy, ha = offsets[lbl]
            col = spurs_col if lbl == "SPURS" else raw_col
            ax.annotate(
                lbl,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color=col,
            )

        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{v:.2f}" for v in yticks])
        ax.set_xlabel("End-to-end time per fold (s)")

    ax_m.set_ylabel("Pooled macro-F1")
    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.10, right=0.98)
    _style.save_fig(fig, NAME)
    plt.close(fig)


if __name__ == "__main__":
    main()
