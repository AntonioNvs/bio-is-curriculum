"""Export per-class confusion counts for the runs behind Tables 4-6 of the paper.

Raw per-row predictions are not tracked in git. These counts (support, predicted,
true positives per class, fold and arm) are sufficient to recompute per-class F1
and pooled macro-F1; they are not sufficient for the row-level bootstrap CIs.

Needs local ``predictions_test.csv`` files under ``results/``; the exported CSVs
are tracked, so readers only need ``verify_paper_tables.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "analysis" / "paper" / "out"


def reuters_runs():
    for suffix, arm in (("lf_spurs", "SPURS"), ("y18_raw_min2_926", "Raw-min2"),
                        ("y18_raw_min5_926", "Raw-min5")):
        for path in RESULTS.glob(f"reuters90-5cv-*_{suffix}/*_fold*/predictions_test.csv"):
            yield arm, path


def atcbench_runs():
    for suffix, arm in (("raw2", "Raw@2"), ("spurs", "SPURS"), ("raw6", "Raw@6")):
        for path in (RESULTS / "atcbench_extension").glob(f"*_atc_ext_{suffix}/*_fold*/predictions_test.csv"):
            yield arm, path


def export(runs, name: str, expected: int) -> None:
    frames, seen, truth = [], set(), {}
    for arm, path in runs:
        cfg = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        encoder = "RoBERTa" if "roberta" in cfg["hf_model"].lower() else "ModernBERT"
        seed = cfg.get("train_seed") or cfg["random_state"]
        key = (cfg["dataset"], encoder, seed, arm, cfg["fold"])
        if key in seen:
            raise ValueError(f"duplicate run for {key}: {path}")
        seen.add(key)
        pred = pd.read_csv(path).sort_values("idx")
        y, p = pred.y_true.to_numpy(int), pred.y_pred.to_numpy(int)
        reference = truth.setdefault((cfg["dataset"], cfg["fold"]), y)
        if not np.array_equal(reference, y):
            raise ValueError(f"test rows are not paired: {path}")
        k = int(max(y.max(), p.max())) + 1
        seconds = pd.read_csv(path.parent / "timings.csv").set_index("name").seconds
        frames.append(pd.DataFrame({
            "dataset": cfg["dataset"], "encoder": encoder, "seed": seed, "arm": arm,
            "fold": cfg["fold"], "class_id": np.arange(k),
            "support": np.bincount(y, minlength=k), "predicted": np.bincount(p, minlength=k),
            "true_positive": np.bincount(y[y == p], minlength=k),
            "total_run_time_s": round(float(seconds["total_run_time_s"]), 3),
        }))
    if len(seen) != expected:
        raise ValueError(f"{name}: expected {expected} runs, found {len(seen)}")
    table = pd.concat(frames).sort_values(["dataset", "encoder", "seed", "arm", "fold", "class_id"])
    table.to_csv(OUT / name, index=False)
    print(f"{name}: {len(seen)} runs, {len(table)} rows")


if __name__ == "__main__":
    export(reuters_runs(), "class_counts_reuters90.csv", 90)
    export(atcbench_runs(), "class_counts_atcbench.csv", 60)
