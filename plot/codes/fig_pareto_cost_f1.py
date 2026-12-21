#!/usr/bin/env python
"""S5 figure: macro-F1 against end-to-end cost (Pareto scatter, no lines).

Reads the validated S1 index ``analysis/paper/out/runs_index.csv`` and adds
the December Raw@2 Yelp/DBLP folds and Y7 Reuters-90 Raw@3 using the S1 row
extractor. F1 and time are recomputed from saved fold artifacts; no
summary.csv is read.

Panels: Yelp-2013, AG News, DBLP, Books, Reuters-90 (one per dataset).
  x = fold-mean ``total_run_time_s`` (seconds, log scale)
  y = fold-mean ``f1_final`` (macro-F1) with a 95% t half-width error bar
  8 endpoints, all separate runs; only measured dataset/arm cells are shown.
No lines are drawn: the points are endpoints of separate runs, not a curve.
A dashed vertical guide marks the Raw@6 (full-budget) cost per panel; it is a
reference line, not a series.

Variants:
  fig_pareto_cost_f1         : the complete 5-dataset version (appendix).
  fig_pareto_cost_f1_3       : 3-dataset version (AG News, Books, Reuters-90),
      a single row for the main text, where the same-budget controls live.
  fig_pareto_cost_f1__adjusted : x = total_run_time_s - nonfinal_pred_time_s
      (removes the in-loop non-final evaluations CL/SPURS pay, V9).

Nothing here trains, fits, evaluates or selects. ``torch`` / ``transformers``
are asserted absent by ``_style``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _style  # noqa: E402  (installs the no-torch guard)

sys.path.insert(0, str(_style.REPO_ROOT / "analysis" / "paper"))
import build_index as _build_index  # noqa: E402  (shared Y7 row extraction)

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAME = "fig_pareto_cost_f1"
NAME_MAIN = "fig_pareto_cost_f1_3"
PANELS = ["yelp_2013", "agnews", "dblp", "books", "reuters90"]
PANELS_MAIN = ["agnews", "books", "reuters90"]
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}

# (label, campaign, arm-regex)
ENDPOINTS = [
    ("Raw@2", "Y2", r"^raw_ep2$"),
    ("Raw@3", "Y2", r"^raw_ep3$"),
    ("Raw@4", "Y2", r"^raw_ep4$"),
    ("Raw@6", "Y1", r"^raw$"),
    ("IS", "Y1", r"^is$"),
    ("CL", "Y1", r"^cl$"),
    ("SPURS", "Y1", r"^is_cl$"),
    ("Random@ret", "Y4", r"^raw_rand"),
]
PANEL_ENDPOINTS = {
    "Raw@2": set(PANELS),
    "Raw@3": {"reuters90"},
    "Raw@4": {"agnews", "books", "reuters90"},
    "Raw@6": set(PANELS),
    "IS": set(PANELS),
    "CL": set(PANELS),
    "SPURS": set(PANELS),
    "Random@ret": {"agnews", "books", "reuters90"},
}


def t_halfwidth(vals: np.ndarray) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    return T_CRIT_95.get(n - 1, 1.96) * se


def nice_ticks(lo: float, hi: float, k: int = 4) -> list[float]:
    """Evenly log-spaced ticks in [lo, hi], rounded to 2 significant figures.

    Round decade multiples bunch at the top of a wide range, so space the
    ticks geometrically first and round them afterwards.
    """
    ticks: list[float] = []
    for v in np.geomspace(lo, hi, k):
        e = math.floor(math.log10(v))
        ticks.append(round(float(v), -(e - 1)))
    return sorted(set(ticks))


def _december_raw2_rows() -> pd.DataFrame:
    """Extract the December Yelp/DBLP Raw@2 folds with the S1 parser."""
    results_dir = (_style.REPO_ROOT / "december-results").resolve()
    campaign = _build_index.campaign_of("raw_ep2")
    rows = []
    opened_before = len(_build_index.OPENED_FILES)
    for dataset in ("yelp_2013", "dblp"):
        folds = []
        for experiment_dir in sorted(results_dir.glob(f"{dataset}-5cv-*_raw_ep2")):
            for shard in sorted(experiment_dir.glob("raw_fold*")):
                config_path = shard / "config.json"
                if not config_path.exists():
                    continue
                cfg = _build_index._read_json(config_path)
                if cfg["dataset"] != dataset or cfg["mode"] != "raw":
                    raise SystemExit(f"unexpected Raw@2 shard configuration: {shard}")
                rec = {
                    "campaign": campaign, "dataset": dataset, "arm": "raw_ep2",
                    "fold": int(cfg["fold"]), "dir": str(shard.resolve()),
                    "has_pred": (shard / "predictions_test.csv").exists(),
                }
                if not rec["has_pred"]:
                    raise SystemExit(f"missing Raw@2 predictions: {shard}")
                row = _build_index.extract_row(rec)
                row["retention_effective"] = 1.0
                rows.append(row)
                folds.append(rec["fold"])
        if sorted(folds) != list(range(5)):
            raise SystemExit(f"December {dataset} Raw@2 requires folds 0-4; found {sorted(folds)}")
    opened = _build_index.OPENED_FILES[opened_before:]
    if any(Path(path).name == "summary.csv" for path in opened):
        raise AssertionError("December Raw@2 plot extraction must not read summary.csv")
    return pd.DataFrame(rows)


def _review2_raw3_rows() -> pd.DataFrame:
    """Extract Reuters-90 Raw@3 folds from Y7 with the S1 parser."""
    results_dir = (_style.REPO_ROOT / "y7_transfer").resolve()
    candidates = _build_index.discover_shards(results_dir)
    candidates = {
        key: value for key, value in candidates.items()
        if key[:3] == ("Y2", "reuters90", "raw_ep3")
    }
    resolved, _ = _build_index.resolve(candidates)
    folds = {key[3] for key in resolved}
    if folds != set(range(5)):
        raise SystemExit(f"Y7 Reuters-90 Raw@3 requires folds 0-4; found {sorted(folds)}")

    opened_before = len(_build_index.OPENED_FILES)
    rows = []
    for rec in sorted(resolved.values(), key=lambda row: row["fold"]):
        rec = {**rec, "dir": str((results_dir.parent / rec["dir"]).resolve())}
        row = _build_index.extract_row(rec)
        row["retention_effective"] = 1.0
        rows.append(row)
    opened = _build_index.OPENED_FILES[opened_before:]
    if any(Path(path).name == "summary.csv" for path in opened):
        raise AssertionError("Y7 plot extraction must not read summary.csv")
    return pd.DataFrame(rows)


def load_points() -> pd.DataFrame:
    idx = pd.read_csv(_style.OUT_DIR / "runs_index.csv")
    raw2 = _december_raw2_rows()
    raw3 = _review2_raw3_rows()
    is_supplemented = (
        (idx.campaign == "Y2") & (idx.arm == "raw_ep2")
        & idx.dataset.isin({"yelp_2013", "dblp"})
    ) | (
        (idx.campaign == "Y2") & (idx.dataset == "reuters90")
        & (idx.arm == "raw_ep3")
    )
    idx = pd.concat([idx.loc[~is_supplemented], raw2, raw3],
                    ignore_index=True, sort=False)
    rows = []
    for label, campaign, arm_re in ENDPOINTS:
        for ds in PANELS:
            if ds not in PANEL_ENDPOINTS[label]:
                continue
            sub = idx[(idx.campaign == campaign) & (idx.dataset == ds)
                      & idx.arm.str.match(arm_re)]
            if sub.empty:
                raise SystemExit(f"MISSING {label} for {ds} ({campaign} ~ {arm_re})")
            if len(sub) != 5:
                raise SystemExit(f"INCOMPLETE {label} for {ds}: expected 5 folds, found {len(sub)}")
            f1 = sub["f1_final"].to_numpy(dtype=float)
            rows.append({
                "dataset": ds,
                "series": label,
                "n_folds": len(sub),
                "x_total_s": float(sub["total_run_time_s"].mean()),
                "nonfinal_pred_s": float(sub["nonfinal_pred_time_s"].mean()),
                "y_f1": float(f1.mean()),
                "y_half": t_halfwidth(f1),
                "retention": float(sub["retention_effective"].mean()),
            })
    return pd.DataFrame(rows)


def draw(pts: pd.DataFrame, adjusted: bool, panels: list[str]) -> plt.Figure:
    _style.apply_style()
    n = len(panels)
    if n == 5:
        fig = plt.figure(figsize=(7.0, 4.35))
        grid = fig.add_gridspec(2, 6)
        axes = [
            fig.add_subplot(grid[0, 0:2]),
            fig.add_subplot(grid[0, 2:4]),
            fig.add_subplot(grid[0, 4:6]),
            fig.add_subplot(grid[1, 1:3]),
            fig.add_subplot(grid[1, 3:5]),
        ]
        legend_rect = (0, 0.11, 1, 1)
    elif n == 3:
        fig = plt.figure(figsize=(7.0, 2.8))
        grid = fig.add_gridspec(1, 3)
        axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
        legend_rect = (0, 0.17, 1, 1)
    else:
        raise ValueError(f"unsupported panel count: {n}")

    for ax, ds in zip(axes, panels):
        sub = pts[pts.dataset == ds]
        x = (sub["x_total_s"] - sub["nonfinal_pred_s"]) if adjusted else sub["x_total_s"]
        for _, r in sub.iterrows():
            lab = r["series"]
            xv = (r["x_total_s"] - r["nonfinal_pred_s"]) if adjusted else r["x_total_s"]
            # draw a zero-half-width bar as a tiny cap, kept for uniformity
            ax.errorbar(
                xv, r["y_f1"], yerr=r["y_half"],
                fmt=_style.SHAPE[lab], color=_style.SERIES_COLOR[lab],
                markersize=_style.MARKERSIZE.get(lab, _style.DEFAULT_MARKERSIZE),
                markeredgecolor="black", markeredgewidth=0.4,
                elinewidth=0.8, capsize=1.8, capthick=0.6, linestyle="none",
                zorder=3,
            )
        # Reference: the full-budget Raw@6 cost (dashed vertical guide).
        raw6 = sub.loc[sub.series == "Raw@6"].iloc[0]
        x_ref = (raw6["x_total_s"] - raw6["nonfinal_pred_s"]) if adjusted else raw6["x_total_s"]
        ax.axvline(x_ref, color="#999999", lw=0.6, ls=(0, (4, 3)), zorder=1)
        ax.set_xscale("log")
        ax.set_title(_style.DATASET_LABEL[ds])
        ax.set_xlabel("Time per fold (s, log)")
        # Explicit round-second ticks; auto-scaled log decade labels collide
        # on these narrow ranges, so choose a handful inside the data envelope
        # and format them as plain integers.
        lo, hi = float(x.min()), float(x.max())
        ticks = nice_ticks(lo, hi, k=3)
        ax.set_xlim(min(lo, ticks[0]) * 0.90, max(hi, ticks[-1]) * 1.10)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,.0f}" for t in ticks])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.grid(True, which="major", axis="both")
        ax.margins(y=0.18)
    axes[0].set_ylabel("Macro-F1 (fold mean $\\pm$95% CI)")

    handles = [
        mlines.Line2D([], [], marker=_style.SHAPE[l], linestyle="none",
                      color=_style.SERIES_COLOR[l],
                      markersize=_style.MARKERSIZE.get(l, _style.DEFAULT_MARKERSIZE),
                      markeredgecolor="black", markeredgewidth=0.4, label=l)
        for l, _, _ in ENDPOINTS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=legend_rect)
    return fig


def main() -> None:
    pts = load_points()
    _style.assert_no_ml()

    pts_main = pts[pts.dataset.isin(PANELS_MAIN)]
    fig = draw(pts_main, adjusted=False, panels=PANELS_MAIN)
    _style.save_fig(fig, NAME_MAIN)
    plt.close(fig)

    fig = draw(pts, adjusted=False, panels=PANELS)
    _style.save_fig(fig, NAME)
    plt.close(fig)

    fig = draw(pts, adjusted=True, panels=PANELS)
    _style.save_fig(fig, NAME, variant="adjusted")
    plt.close(fig)
    _style.assert_no_ml()
    print(f"{NAME}: {len(pts)} end points over {len(PANELS)} panels")
    print(f"{NAME_MAIN}: {len(pts_main)} end points over {len(PANELS_MAIN)} panels")


if __name__ == "__main__":
    main()
