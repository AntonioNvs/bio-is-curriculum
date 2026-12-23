#!/usr/bin/env python
"""Paper Figure 2 (exposure): Entry phases, epoch visits, and token limits in SPURS.

Compact single-column ACL figure (~3.25 in wide) following ``plot/codes/_style.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style  # noqa: E402  (installs no-torch guard)

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

NAME = "fig_paper_exposure"


def main() -> None:
    _style.apply_style()

    fig, ax = plt.subplots(figsize=(3.3, 1.55))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.9, 4.7)
    ax.axis("off")

    # Header labels
    ax.text(0.1, 4.35, "Entry phase", fontsize=7.8, fontweight="bold", color=_style.OKABE_ITO["blue"], va="center")
    ax.text(5.4, 4.35, "Epochs", fontsize=7.8, fontweight="bold", color=_style.OKABE_ITO["blue"], ha="center", va="center")
    ax.text(9.65, 4.35, "Visits", fontsize=7.8, fontweight="bold", color=_style.OKABE_ITO["blue"], ha="center", va="center")

    x_epochs = [2.9 + i * 1.0 for i in range(6)]
    for ep, x in enumerate(x_epochs, start=1):
        ax.text(x, 3.72, str(ep), fontsize=7.4, ha="center", va="center", color="#222222")

    rows = [
        ("First", 1, 6, 3.0),
        ("Second", 3, 4, 2.15),
        ("Third", 5, 2, 1.3),
        ("Never", 7, 0, 0.45),
    ]

    fill_col = _style.OKABE_ITO["bluish_green"]
    for label, start_ep, visits, y in rows:
        ax.text(0.1, y, label, fontsize=7.5, va="center", color="#111111")
        ax.text(9.65, y, str(visits), fontsize=7.5, ha="center", va="center", color="#111111")
        for ep, x in enumerate(x_epochs, start=1):
            active = ep >= start_ep
            rect = mpatches.FancyBboxPatch(
                (x - 0.36, y - 0.27),
                0.72,
                0.54,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=fill_col if active else "white",
                edgecolor=fill_col if active else "#B0BCC4",
                linewidth=0.75,
            )
            ax.add_patch(rect)

    # Separator & token limits
    ax.plot([0.1, 10.3], [-0.08, -0.08], color="#888888", linewidth=0.6)
    ax.text(0.1, -0.52, "Token limit", fontsize=7.5, va="center", color="#222222")
    for tok, x_mid in [("96", 3.4), ("160", 5.4), ("256", 7.4)]:
        ax.text(x_mid, -0.52, tok, fontsize=7.5, ha="center", va="center", fontweight="bold", color="#222222")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    _style.save_fig(fig, NAME)
    plt.close(fig)


if __name__ == "__main__":
    main()
