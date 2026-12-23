#!/usr/bin/env python
"""Paper Figure 4 (class-support): Reuters-90 per-class F1 difference vs. support.

Plots three-seed mean class-F1 differences (pp) for the 90 classes in a 2x2 grid
(ModernBERT / RoBERTa x SPURS-min5 / min5-min2) with tercile dividers and group
means. Reads ``analysis/paper/out/class_counts_reuters90.csv``, the runs behind
Tables 4 and 5.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style  # noqa: E402  (installs no-torch guard)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAME = "fig_paper_reuters_class_support"
COUNTS = _style.REPO_ROOT / "analysis" / "paper" / "out" / "class_counts_reuters90.csv"


def _class_f1(counts: pd.DataFrame, encoder: str, seed: int, arm: str) -> np.ndarray:
    rows = counts[(counts.encoder == encoder) & (counts.seed == seed) & (counts.arm == arm)]
    c = rows.groupby("class_id")[["support", "predicted", "true_positive"]].sum()
    d = (c.support + c.predicted).to_numpy(float)
    return 100.0 * np.divide(2.0 * c.true_positive.to_numpy(float), d, out=np.zeros(len(d)), where=d > 0)


def main() -> None:
    _style.apply_style()

    counts = pd.read_csv(COUNTS)
    one = counts[(counts.encoder == "ModernBERT") & (counts.seed == 42) & (counts.arm == "SPURS")]
    sup = one.groupby("class_id").support.sum().to_numpy()
    data = {}
    for enc in ("ModernBERT", "RoBERTa"):
        for a, b in (("SPURS", "Raw-min5"), ("Raw-min5", "Raw-min2")):
            data[(enc, f"{a} − {b}")] = np.mean(
                [_class_f1(counts, enc, s, a) - _class_f1(counts, enc, s, b) for s in (42, 1042, 2042)],
                axis=0,
            )

    order = np.argsort(sup, kind="stable")
    b1 = float(np.sqrt(sup[order[29]] * sup[order[30]]))
    b2 = float(np.sqrt(sup[order[59]] * sup[order[60]]))

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.8), sharex=True, sharey=True)
    row_specs = [
        ("SPURS − Raw-min5", _style.OKABE_ITO["blue"]),
        ("Raw-min5 − Raw-min2", _style.OKABE_ITO["vermillion"]),
    ]
    cols = ["ModernBERT", "RoBERTa"]

    for r_idx, (comp, col) in enumerate(row_specs):
        for c_idx, enc in enumerate(cols):
            ax = axes[r_idx, c_idx]
            vals = data[(enc, comp)]
            ax.axvspan(1.6, b1, color="#EEF4F7", zorder=0)
            ax.axhline(0.0, color="#999999", linewidth=0.5, zorder=1)
            ax.axvline(b1, color="#888888", linewidth=0.6, linestyle="--", zorder=1)
            ax.axvline(b2, color="#888888", linewidth=0.6, linestyle="--", zorder=1)
            ax.scatter(sup, vals, s=13, color=col, alpha=0.65, edgecolors="none", zorder=2)

            bounds = [(1.8, b1, order[:30]), (b1, b2, order[30:60]), (b2, float(sup.max()) * 1.1, order[60:])]
            for x0, x1, idx in bounds:
                m = float(vals[idx].mean())
                ax.plot([x0, x1], [m, m], color=col, linewidth=1.8, zorder=3)

            ax.set_xscale("log")
            ax.set_xlim(1.6, 5200)
            ax.set_ylim(-35, 42)
            ax.set_title(f"{enc}: {comp}", loc="left", fontweight="bold", fontsize=8.2, pad=4)
            if c_idx == 0:
                ax.set_ylabel("Mean class-F1 diff. (pp)")
            if r_idx == 1:
                ax.set_xlabel("Test rows in class (log scale)")

    fig.tight_layout(h_pad=0.9, w_pad=0.8)
    _style.save_fig(fig, NAME)
    plt.close(fig)


if __name__ == "__main__":
    main()
