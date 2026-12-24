#!/usr/bin/env python3
"""Check the WOS11967 rare-class protocol before any GPU time is spent.

``load_rare_fold`` verifies the sha256 of ``texts.txt``, ``score.txt`` and
``splits/split_5.pkl`` and refuses to read anything else. That check fires inside
the first fold of the campaign — after the bootstrap, the dataset preparation and
the model download. This runs the same check in seconds, on CPU, so a dataset
build that does not match the advisor's 22/12 extension fails before the pod
starts training.

It also reports, per fold, what the masks will hand the runner: the reduced
training set, the +22 copies, the untouched validation and test sets, the rare
test rows and the update count three epochs will produce. Those are the numbers
to compare against the training logs.

    uv run python scripts/preflight_wos_rare.py
    uv run python scripts/preflight_wos_rare.py --data-dir datasets

Exit code 0 means the campaign can run; anything else names what is wrong.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

for _mod in ("torch", "transformers"):
    assert _mod not in sys.modules, f"{_mod} must not be imported by this script"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_MASKS = REPO_ROOT / "experiments" / "protocols" / "wos11967_rare" / "wos11967"
BATCH = 32
EXPECTED_RARE_SUPPORT = [2] * 4 + [3] * 3 + [4] * 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--dataset", default="wos11967")
    parser.add_argument("--masks", type=Path, default=DEFAULT_MASKS)
    opts = parser.parse_args()

    dataset_dir = opts.data_dir / opts.dataset
    if not dataset_dir.is_dir():
        print(f"FAIL: {dataset_dir} does not exist. Prepare it first:\n"
              "  uv run --isolated --no-project --with 'pandas<3' --with pyarrow \\\n"
              "    python scripts/prepare_atcbench.py --datasets wos11967", file=sys.stderr)
        return 1
    if not (opts.masks / "indices.npz").is_file():
        print(f"FAIL: no indices.npz under {opts.masks}", file=sys.stderr)
        return 1

    from bio_is_curriculum.data.wos_raro import load_rare_fold, read_xy

    try:
        texts, y = read_xy(dataset_dir)
    except ValueError as exc:
        print(f"FAIL: {exc}\n"
              "The dataset under {dataset_dir} is not the 22/12 extension build the "
              "masks were drawn from. Rebuild it with scripts/prepare_atcbench.py, or "
              "regenerate the masks against this build with\n"
              "  uv run python src/bio_is_curriculum/data/wos_raro.py "
              f"{dataset_dir} --saida conferido", file=sys.stderr)
        return 1
    print(f"  hashes ok: {len(texts)} texts, {len(set(texts))} distinct, "
          f"{len(np.unique(y))} classes")

    summary = []
    for fold in range(5):
        split, X_test, y_test, texts_test = load_rare_fold(dataset_dir, opts.masks, fold)
        y_train = np.asarray(split["y_train"])
        support = np.bincount(y_train, minlength=33)
        rare = sorted(support[support < 5].tolist())
        if rare != EXPECTED_RARE_SUPPORT:
            print(f"FAIL: fold {fold} rare support is {rare}, expected "
                  f"{EXPECTED_RARE_SUPPORT}", file=sys.stderr)
            return 1
        rare_labels = {int(c) for c in range(33) if support[c] < 5}
        n_copies = sum(5 - support[c] for c in rare_labels)
        batches_min2 = (len(y_train) + BATCH - 1) // BATCH
        batches_min5 = (len(y_train) + n_copies + BATCH - 1) // BATCH
        if batches_min2 != batches_min5:
            print(f"FAIL: fold {fold} gains a batch from the {n_copies} copies "
                  f"({batches_min2} -> {batches_min5})", file=sys.stderr)
            return 1
        test_rare = int(np.isin(np.asarray(y_test), sorted(rare_labels)).sum())
        row = {
            "fold": fold,
            "train": int(len(y_train)),
            "copies_to_min5": int(n_copies),
            "val": int(len(split["y_val"])),
            "test": int(len(y_test)),
            "test_rare": test_rare,
            "tfidf_features": int(split["X_train"].shape[1]),
            "raw_updates_3_epochs": 3 * batches_min2,
            "rare_labels": sorted(rare_labels),
        }
        summary.append(row)
        print(f"  fold{fold}: train={row['train']} (+{row['copies_to_min5']} copies) "
              f"val={row['val']} test={row['test']} test_rare={test_rare} "
              f"updates@3ep={row['raw_updates_3_epochs']}")

    # The design: 55 class-fold pairs, every class rare once or twice.
    pair_count = sum(len(r["rare_labels"]) for r in summary)
    seen = Counter(c for r in summary for c in r["rare_labels"])
    if pair_count != 55 or set(seen) != set(range(33)) or set(seen.values()) - {1, 2}:
        print(f"FAIL: {pair_count} class-fold pairs over {len(seen)} classes, "
              "expected 55 over 33, each once or twice", file=sys.stderr)
        return 1
    total_rare_test = sum(r["test_rare"] for r in summary)
    print(f"\n  {pair_count} class-fold pairs over {len(seen)} classes, "
          f"{total_rare_test} rare test rows")
    if total_rare_test != 3981:
        print(f"FAIL: expected 3981 rare test rows, got {total_rare_test}",
              file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    print("\nPREFLIGHT OK — campaign y19 can run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
