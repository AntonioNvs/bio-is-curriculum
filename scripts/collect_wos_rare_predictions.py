#!/usr/bin/env python3
"""Lay out the Y19 predictions the way avaliar_wos.py expects.

The advisor's evaluator reads, for one encoder and one training seed, five
directories ``fold0``..``fold4``, each holding ``min2.csv``, ``min5.csv`` and
``spurs.csv`` — the project's own ``predictions_test.csv`` under another name.
This script finds those files under the Y19 results tree and copies them into
that shape. It copies; it never edits a prediction.

    uv run python scripts/collect_wos_rare_predictions.py
    uv run python scripts/collect_wos_rare_predictions.py --out analysis/paper/out/wos_rare_preds

Then, per encoder and seed:

    cd experiments/protocols/wos11967_rare
    uv run python avaliar_wos.py ../../../datasets/wos11967 \\
        ../../../analysis/paper/out/wos_rare_preds/modernbert/42 --saida resumo_mb_42

Nothing here computes a metric: the evaluator does that, and it checks the
indices and the gold labels against the original data itself.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

for _mod in ("torch", "transformers"):
    assert _mod not in sys.modules, f"{_mod} must not be imported by this script"

REPO_ROOT = Path(__file__).resolve().parents[1]

# experiment_id suffix -> (arm filename, run subdirectory mode)
ARMS = {
    "rare_raw_min2": ("min2.csv", "raw"),
    "rare_raw_min5": ("min5.csv", "raw"),
    "rare_spurs": ("spurs.csv", "is_cl"),
}
ENCODERS = {"": "modernbert", "rb_": "roberta"}
SEEDS = ("42", "1042", "2042")
FOLDS = range(5)

DIR_RE = re.compile(
    r"^wos11967-5cv-(?P<ts>[0-9\-]+)_s(?P<seed>\d+)_(?P<enc>rb_)?(?P<arm>rare_(?:raw_min[25]|spurs))$"
)


def collect(results_dir: Path, out_dir: Path, *, overwrite: bool) -> int:
    # (encoder, seed, arm, fold) -> newest run directory
    newest: dict[tuple[str, str, str, int], tuple[str, Path]] = {}
    for d in sorted(results_dir.iterdir()) if results_dir.is_dir() else []:
        m = DIR_RE.match(d.name)
        if not m:
            continue
        encoder = ENCODERS[m.group("enc") or ""]
        arm = m.group("arm")
        _, mode = ARMS[arm]
        for fold in FOLDS:
            pred = d / f"{mode}_fold{fold}" / "predictions_test.csv"
            if not pred.is_file():
                continue
            key = (encoder, m.group("seed"), arm, fold)
            ts = m.group("ts")
            if key not in newest or ts > newest[key][0]:
                newest[key] = (ts, pred)

    if not newest:
        raise SystemExit(
            f"no Y19 predictions under {results_dir}. Run campaign y19 first."
        )

    copied = 0
    missing: list[str] = []
    for encoder in sorted(set(ENCODERS.values())):
        for seed in SEEDS:
            for fold in FOLDS:
                for arm, (filename, _) in ARMS.items():
                    key = (encoder, seed, arm, fold)
                    if key not in newest:
                        missing.append(f"{encoder}/{seed}/fold{fold}/{filename}")
                        continue
                    dest_dir = out_dir / encoder / seed / f"fold{fold}"
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest = dest_dir / filename
                    if dest.exists() and not overwrite:
                        raise SystemExit(
                            f"{dest} exists; pass --overwrite to replace it."
                        )
                    shutil.copyfile(newest[key][1], dest)
                    copied += 1

    print(f"copied {copied} prediction file(s) into {out_dir}")
    if missing:
        print(f"\n{len(missing)} cell(s) not yet available:")
        for item in missing[:20]:
            print(f"  {item}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more")
        print("\navaliar_wos.py needs all three arms of all five folds of one "
              "(encoder, seed) before it can run on that combination.")
    return len(missing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path,
                        default=REPO_ROOT / "results" / "wos11967_rare")
    parser.add_argument("--out", type=Path,
                        default=REPO_ROOT / "analysis" / "paper" / "out" / "wos_rare_preds")
    parser.add_argument("--overwrite", action="store_true")
    opts = parser.parse_args()
    collect(opts.results_dir, opts.out, overwrite=opts.overwrite)


if __name__ == "__main__":
    main()
