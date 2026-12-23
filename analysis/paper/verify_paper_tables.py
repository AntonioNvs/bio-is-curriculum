"""Recompute the point estimates of Tables 4, 5 and 6 from tracked class counts.

Usage: uv run python analysis/paper/verify_paper_tables.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"


def class_f1(rows: pd.DataFrame) -> pd.Series:
    """Per-class F1 (%) after pooling confusion counts over the outer folds."""
    c = rows.groupby("class_id")[["support", "predicted", "true_positive"]].sum()
    denominator = c.support + c.predicted
    return 100.0 * (2 * c.true_positive).div(denominator.where(denominator > 0)).fillna(0.0)


def mean_time(rows: pd.DataFrame) -> float:
    return rows.drop_duplicates(["seed", "fold"]).total_run_time_s.mean()


def main() -> None:
    reuters = pd.read_csv(OUT / "class_counts_reuters90.csv")
    f1 = {key: class_f1(rows) for key, rows in reuters.groupby(["encoder", "seed", "arm"])}
    arms = ["SPURS", "Raw-min2", "Raw-min5"]
    seeds = [42, 1042, 2042]
    first = reuters[(reuters.encoder == "ModernBERT") & (reuters.seed == 42) & (reuters.arm == "SPURS")]
    support = first.groupby("class_id").support.sum()
    order = np.argsort(support.to_numpy(), kind="stable")

    print("Table 4: Reuters-90 pooled macro-F1")
    for enc in ("ModernBERT", "RoBERTa"):
        for seed in seeds:
            s = {a: f1[enc, seed, a].mean() for a in arms}
            print(f"  {enc:10} {seed:4} " + " ".join(f"{a}={s[a] / 100:.4f}" for a in arms)
                  + f"  SPURS-min5={s['SPURS'] - s['Raw-min5']:+.3f} min5-min2={s['Raw-min5'] - s['Raw-min2']:+.3f} pp")
        print(f"  {enc:10} mean s/fold " + " ".join(
            f"{a}={mean_time(reuters[(reuters.encoder == enc) & (reuters.arm == a)]):.1f}" for a in arms))

    print("Table 5: mean class-F1 differences by support third (low/mid/high, pp)")
    for enc in ("ModernBERT", "RoBERTa"):
        for a, b in (("SPURS", "Raw-min5"), ("Raw-min5", "Raw-min2")):
            diff = np.mean([(f1[enc, s, a] - f1[enc, s, b]).to_numpy() for s in seeds], axis=0)[order]
            print(f"  {enc:10} {a}-{b}: " + " ".join(f"{v:+.2f}" for v in diff.reshape(3, 30).mean(axis=1)))

    print("Table 6 (and TREC coarse sensitivity): pooled macro-F1 (%) and s/fold")
    for dataset, data in pd.read_csv(OUT / "class_counts_atcbench.csv").groupby("dataset"):
        parts = {a: data[data.arm == a] for a in ("Raw@2", "SPURS", "Raw@6")}
        score = {a: class_f1(rows).mean() for a, rows in parts.items()}
        print(f"  {dataset:9} " + " ".join(f"{a}={score[a]:.2f}/{mean_time(parts[a]):.1f}s" for a in parts)
              + f"  SPURS-Raw@2={score['SPURS'] - score['Raw@2']:+.2f} pp")


if __name__ == "__main__":
    main()
