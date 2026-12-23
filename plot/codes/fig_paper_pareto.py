#!/usr/bin/env python
"""Paper appendix figure: macro-F1 against end-to-end time on eight benchmarks.

One panel per benchmark with a Raw@2 control (ModernBERT, seed 42):
  original : Medline, Yelp-2013, AG News, DBLP, Books  (Raw@2, SPURS, CL, IS, Raw@6)
  external : OHSUMED, Twitter, WOS11967                (Raw@2, SPURS, Raw@6)

  x = fold-mean recorded ``total_run_time_s`` (log scale)
  y = fold-mean final-phase macro-F1 with a 95% t half-width error bar

The step line joins the arms that no other plotted arm beats on both observed
means. Every point is recomputed from the per-fold artifacts in ``results/``
and checked against the values printed in the paper tables. Reuters-90 is left
out: its final grid has different arms and three seeds (paper Figure 3).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style  # noqa: E402  (installs no-torch guard)

import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import pandas as pd  # noqa: E402

NAME = "fig_paper_pareto"
RESULTS = _style.REPO_ROOT / "results"
FOLDS = range(5)
T_CRIT_95_DF4 = 2.776

ORIGINAL = ["medline", "yelp_2013", "agnews", "dblp", "books"]
EXTERNAL = ["ohsumed", "twitter", "wos11967"]
LABEL = {**_style.DATASET_LABEL, "ohsumed": "OHSUMED (ext.)",
         "twitter": "Twitter (ext.)", "wos11967": "WOS11967 (ext.)"}

# arm -> (directory suffix, shard prefix)
ARMS_ORIGINAL = {
    "Raw@2": ("raw_ep2", "raw"),
    "SPURS": ("factorial_matched", "is_cl"),
    "CL": ("factorial_matched", "cl"),
    "IS": ("factorial_matched", "is"),
    "Raw@6": ("factorial_matched", "raw"),
}
ARMS_EXTERNAL = {
    "Raw@2": ("atc_ext_raw2", "raw"),
    "SPURS": ("atc_ext_spurs", "is_cl"),
    "Raw@6": ("atc_ext_raw6", "raw"),
}

# Paper values: (time in s, fold-mean F1 or None where only pooled F1 is printed).
PAPER = {
    ("medline", "Raw@6"): (51934, 0.8328), ("medline", "IS"): (37532, 0.8265),
    ("medline", "CL"): (30977, 0.8242), ("medline", "SPURS"): (21740, 0.8155),
    ("medline", "Raw@2"): (17759, None),
    ("yelp_2013", "Raw@6"): (19981, 0.644), ("yelp_2013", "IS"): (13077, 0.632),
    ("yelp_2013", "CL"): (11203, 0.660), ("yelp_2013", "SPURS"): (7775, 0.652),
    ("yelp_2013", "Raw@2"): (7137, 0.6727),
    ("agnews", "Raw@6"): (3599, 0.947), ("agnews", "IS"): (2561, 0.944),
    ("agnews", "CL"): (2406, 0.946), ("agnews", "SPURS"): (1767, 0.944),
    ("agnews", "Raw@2"): (1283, 0.9490),
    ("dblp", "Raw@6"): (2258, 0.814), ("dblp", "IS"): (1572, 0.803),
    ("dblp", "CL"): (1297, 0.818), ("dblp", "SPURS"): (928, 0.809),
    ("dblp", "Raw@2"): (826, None),
    ("books", "Raw@6"): (2059, 0.846), ("books", "IS"): (1431, 0.827),
    ("books", "CL"): (1179, 0.839), ("books", "SPURS"): (864, 0.825),
    ("books", "Raw@2"): (740, 0.8295),
    ("ohsumed", "Raw@2"): (475.0, None), ("ohsumed", "SPURS"): (580.5, None),
    ("ohsumed", "Raw@6"): (1335.3, None),
    ("twitter", "Raw@2"): (74.1, None), ("twitter", "SPURS"): (101.5, None),
    ("twitter", "Raw@6"): (204.1, None),
    ("wos11967", "Raw@2"): (310.8, None), ("wos11967", "SPURS"): (386.5, None),
    ("wos11967", "Raw@6"): (871.2, None),
}

COLOR = {
    "Raw@2": "#F2C14E",
    "Raw@6": _style.SERIES_COLOR["Raw@6"],
    "IS": _style.SERIES_COLOR["IS"],
    "CL": _style.SERIES_COLOR["CL"],
    "SPURS": _style.SERIES_COLOR["SPURS"],
}
SIZE = {"SPURS": 10.5, "CL": 6.0, "IS": 5.4, "Raw@2": 6.0, "Raw@6": 6.0}


def load_arm(root: Path, dataset: str, arm: str, suffix: str, prefix: str) -> dict:
    f1, total, extra_eval = [], [], []
    for fold in FOLDS:
        # The fixed-width timestamp keeps RoBERTa (``_rb_raw_ep2``) runs out. As in
        # analysis/paper/build_index.py, the newest complete duplicate wins.
        stamp = "????????-??????"
        shards = [p for p in sorted(root.glob(f"{dataset}-5cv-{stamp}_{suffix}/{prefix}_fold{fold}"))
                  if (p / "phase_metrics.csv").exists() and (p / "timings.csv").exists()]
        if not shards:
            raise SystemExit(f"{dataset}/{arm} fold {fold}: no complete shard")
        phases = pd.read_csv(shards[-1] / "phase_metrics.csv")
        timings = pd.read_csv(shards[-1] / "timings.csv").set_index("name")["seconds"]
        f1.append(float(phases["macro_f1"].iloc[-1]))
        total.append(float(timings["total_run_time_s"]))
        extra_eval.append(float(phases["pred_time_s"].iloc[:-1].sum()))
    f1_s = pd.Series(f1)
    row = {
        "dataset": dataset, "arm": arm,
        "time": sum(total) / 5,
        "time_adj": (sum(total) - sum(extra_eval)) / 5,
        "f1": f1_s.mean(),
        "half": T_CRIT_95_DF4 * f1_s.std(ddof=1) / math.sqrt(5),
    }
    want_time, want_f1 = PAPER[dataset, arm]
    time_tol = 0.06 if isinstance(want_time, float) else 0.6
    if abs(row["time"] - want_time) > time_tol:
        raise SystemExit(f"{dataset}/{arm}: time {row['time']:.2f} != paper {want_time}")
    if want_f1 is not None:
        f1_tol = 0.00006 if round(want_f1, 3) != want_f1 else 0.0006
        if abs(row["f1"] - want_f1) > f1_tol:
            raise SystemExit(f"{dataset}/{arm}: F1 {row['f1']:.5f} != paper {want_f1}")
    return row


def load_points() -> pd.DataFrame:
    rows = [load_arm(RESULTS, ds, arm, *spec)
            for ds in ORIGINAL for arm, spec in ARMS_ORIGINAL.items()]
    rows += [load_arm(RESULTS / "atcbench_extension", ds, arm, *spec)
             for ds in EXTERNAL for arm, spec in ARMS_EXTERNAL.items()]
    return pd.DataFrame(rows)


def frontier(sub: pd.DataFrame, time_col: str) -> list[str]:
    """Arms not beaten by another arm on both observed means, fastest first."""
    keep, best = [], -math.inf
    for _, r in sub.sort_values(time_col).iterrows():
        if r["f1"] > best:
            keep.append(r["arm"])
            best = r["f1"]
    return keep


def ticks_for(lo: float, hi: float) -> list[float]:
    out = []
    for v in (lo, math.sqrt(lo * hi), hi):
        digits = 1 - math.floor(math.log10(v))
        out.append(round(v, digits))
    return out


def main() -> None:
    pts = load_points()
    _style.apply_style()
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8.0, "axes.labelsize": 7.8,
                         "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
                         "legend.fontsize": 7.8})

    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.0))
    for ax, ds in zip(axes.flat, ORIGINAL + EXTERNAL):
        sub = pts[pts.dataset == ds].set_index("arm", drop=False)
        front = frontier(sub, "time")
        if frontier(sub, "time_adj") != front:
            raise SystemExit(f"{ds}: frontier changes with evaluation-adjusted times")
        print(f"{ds:10s} frontier: {', '.join(front)}")

        lo, hi = sub["time"].min(), sub["time"].max()
        xlim = (lo * (lo / hi) ** 0.13, hi * (hi / lo) ** 0.13)
        xs = [*sub.loc[front, "time"], xlim[1]]
        ys = [*sub.loc[front, "f1"] * 100, sub.loc[front[-1], "f1"] * 100]
        ax.step(xs, ys, where="post", color="#8A8A8A", lw=0.9, ls=(0, (3, 2)), zorder=1)

        for arm, r in sub.iterrows():
            ax.errorbar(
                r["time"], r["f1"] * 100, yerr=r["half"] * 100, fmt=_style.SHAPE[arm],
                color=COLOR[arm], ecolor=COLOR[arm], markersize=SIZE[arm],
                markeredgecolor="black", markeredgewidth=0.4, elinewidth=0.8,
                capsize=1.6, capthick=0.6, zorder=4 if arm == "SPURS" else 3,
            )
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ticks = ticks_for(lo, hi)
        ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.margins(y=0.12)
        ax.grid(True, axis="both")
        ax.set_title(LABEL[ds])

    handles = [mlines.Line2D([], [], marker=_style.SHAPE[a], linestyle="none", color=COLOR[a],
                             markersize=SIZE[a], markeredgecolor="black",
                             markeredgewidth=0.4, label=a)
               for a in ("Raw@2", "Raw@6", "SPURS", "CL", "IS")]
    handles.append(mlines.Line2D([], [], color="#8A8A8A", lw=0.9, ls=(0, (3, 2)),
                                 label="Observed frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.015),
               handletextpad=0.4, columnspacing=1.5)
    fig.tight_layout(rect=(0.022, 0.095, 1, 1), w_pad=0.7, h_pad=0.9)
    # Added after tight_layout, which would otherwise reserve space for them twice.
    fig.text(0.012, 0.56, "Fold-mean macro-F1 (%)", rotation=90, ha="center", va="center",
             fontsize=7.8)
    fig.text(0.52, 0.085, "End-to-end time per fold (s, log scale)", ha="center", va="center",
             fontsize=7.8)
    _style.save_fig(fig, NAME)
    plt.close(fig)
    print(pts.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
