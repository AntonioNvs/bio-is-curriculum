#!/usr/bin/env python3
"""Materialize the public atcBench release for the SPURS text loader.

Each derived five-fold test set pairs two disjoint official ten-fold test sets:
(0, 1), (2, 3), ..., (8, 9). The corresponding train set is the complement.
This is a *derived* five-fold protocol, not an upstream split_5.pkl release.
No text preprocessing, label remapping, or row reordering is performed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

import pandas as pd
import numpy as np


DATASETS = (
    "20ng", "acm", "mpqa", "movie_review", "ohsumed", "pang_movie_2L",
    "sst1", "sst2", "subj", "trec", "twitter", "vader_movie_2L",
    "webkb", "wos11967", "wos5736", "yelp_reviews_2L",
)
REPO_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "spurs-atcbench-adapter/1.0"


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_official(dataset: str, filename: str, cache_root: Path, offline: bool) -> Path:
    path = cache_root / dataset / filename
    if path.is_file() and path.stat().st_size:
        return path
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/waashk/{dataset}/resolve/main/{filename}"
    for attempt in range(3):
        temporary = path.with_suffix(path.suffix + ".download")
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=90) as response:
                with temporary.open("wb") as target:
                    shutil.copyfileobj(response, target)
            if not temporary.stat().st_size:
                raise ValueError(f"Empty upstream file: {url}")
            os.replace(temporary, path)
            return path
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def indices(raw: object, n: int, name: str) -> list[int]:
    try:
        vals = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} is not a sequence") from exc
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in vals):
        raise ValueError(f"{name} has a noninteger index")
    result = [int(x) for x in vals]
    if len(result) != len(set(result)) or any(x < 0 or x >= n for x in result):
        raise ValueError(f"{name} has a duplicate or out-of-range index")
    if result != sorted(result):
        raise ValueError(f"{name} does not follow source row order")
    return result


def source_folds(split_path: Path, n: int) -> list[tuple[list[int], list[int]]]:
    split = pd.read_pickle(split_path)
    if not isinstance(split, pd.DataFrame) or not {"train_idxs", "test_idxs"} <= set(split.columns):
        raise ValueError("Official split_10.pkl has an unexpected schema")
    if len(split) != 10:
        raise ValueError("Expected exactly ten official folds")
    if "fold_id" in split:
        if sorted(split.fold_id.tolist()) != list(range(10)):
            raise ValueError("Unexpected official fold_id values")
        split = split.sort_values("fold_id")
    universe = set(range(n))
    folds: list[tuple[list[int], list[int]]] = []
    all_tests: list[int] = []
    for fold_id, row in enumerate(split.itertuples()):
        train = indices(row.train_idxs, n, f"fold {fold_id} train")
        test = indices(row.test_idxs, n, f"fold {fold_id} test")
        if set(train) != universe.difference(test):
            raise ValueError(f"Official fold {fold_id} train is not test complement")
        folds.append((train, test))
        all_tests.extend(test)
    if len(all_tests) != n or set(all_tests) != universe:
        raise ValueError("Official test folds do not partition all source rows exactly once")
    return folds


def materialize(dataset: str, cache_root: Path, output_root: Path, offline: bool) -> dict:
    parquet_path = download_official(dataset, "data.parquet", cache_root, offline)
    source_split_path = download_official(dataset, "split_10.pkl", cache_root, offline)
    df = pd.read_parquet(parquet_path)
    if list(df.columns) != ["text", "label"] or df.isna().any().any():
        raise ValueError(f"{dataset}: expected non-null columns [text, label]")
    texts = df.text.tolist()
    labels = df.label.tolist()
    n = len(texts)
    if not n or any(not isinstance(text, str) for text in texts):
        raise ValueError(f"{dataset}: empty table or nonstring text")
    if any(not isinstance(label, (int, np.integer)) for label in labels):
        raise ValueError(f"{dataset}: noninteger label")
    labels = [int(label) for label in labels]

    # SPURS' texts.txt is one line per row. Preserve the exact source text where
    # it already contains a record-final newline; add a delimiter only if absent.
    # An internal LF cannot be represented without modifying content. CR is
    # retained verbatim: SPURS opens texts.txt with newline='\n'.
    internal_newline = [i for i, text in enumerate(texts) if "\n" in text.rstrip("\n")]
    if internal_newline:
        raise ValueError(f"{dataset}: internal LF newline in rows {internal_newline[:10]}")
    if any(text.count("\n") > 1 for text in texts):
        raise ValueError(f"{dataset}: more than one terminal newline in a source row")
    missing_delimiter = sum(not text.endswith("\n") for text in texts)
    empty_texts = sum(not text.strip() for text in texts)

    original = source_folds(source_split_path, n)
    derived = []
    fold_audit = []
    all_derived_tests: list[int] = []
    universe = set(range(n))
    for fold in range(5):
        a, b = 2 * fold, 2 * fold + 1
        test = sorted(original[a][1] + original[b][1])
        if len(test) != len(set(test)):
            raise ValueError(f"{dataset}: official paired test folds {a}, {b} overlap")
        train = sorted(universe.difference(test))
        train_classes = set(labels[i] for i in train)
        test_classes = set(labels[i] for i in test)
        if not test_classes <= train_classes:
            raise ValueError(f"{dataset}: class occurs in fold {fold} test, not train")
        derived.append({"fold_id": fold, "train_idxs": train, "test_idxs": test})
        all_derived_tests.extend(test)
        fold_audit.append({
            "fold_id": fold,
            "official_test_folds_pooled": [a, b],
            "n_train": len(train),
            "n_test": len(test),
            "train_class_counts": dict(sorted(Counter(labels[i] for i in train).items())),
            "test_class_counts": dict(sorted(Counter(labels[i] for i in test).items())),
            "min_train_class_support": min(Counter(labels[i] for i in train).values()),
        })
    if len(all_derived_tests) != n or set(all_derived_tests) != universe:
        raise ValueError(f"{dataset}: derived test coverage is not exactly once")

    dest = output_root / dataset
    split_dir = dest / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    text_path = dest / "texts.txt"
    labels_path = dest / "score.txt"
    derived_path = split_dir / "split_5.pkl"
    copied_source_split = split_dir / "split_10.pkl"
    with text_path.open("w", encoding="utf-8", newline="\n") as target:
        for text in texts:
            target.write(text)
            if not text.endswith("\n"):
                target.write("\n")
    with labels_path.open("w", encoding="utf-8", newline="\n") as target:
        for label in labels:
            target.write(f"{label}\n")
    pd.DataFrame(derived, columns=["fold_id", "train_idxs", "test_idxs"]).to_pickle(derived_path)
    shutil.copyfile(source_split_path, copied_source_split)

    with text_path.open("r", encoding="utf-8", newline="\n") as source:
        serialized = source.readlines()
    if len(serialized) != n or any(
        line != text + ("" if text.endswith("\n") else "\n")
        for line, text in zip(serialized, texts)
    ):
        raise ValueError(f"{dataset}: text roundtrip changed a source row")
    with labels_path.open("r", encoding="utf-8") as source:
        if [int(x) for x in source] != labels:
            raise ValueError(f"{dataset}: label roundtrip changed a source row")

    audit = {
        "dataset": dataset,
        "source_repo": f"https://huggingface.co/datasets/waashk/{dataset}",
        "source_files_sha256": {"data.parquet": file_sha256(parquet_path), "split_10.pkl": file_sha256(source_split_path)},
        "output_files_sha256": {"texts.txt": file_sha256(text_path), "score.txt": file_sha256(labels_path),
                                "splits/split_5.pkl": file_sha256(derived_path),
                                "splits/split_10.pkl": file_sha256(copied_source_split)},
        "n_rows": n,
        "n_classes": len(set(labels)),
        "class_counts": dict(sorted(Counter(labels).items())),
        "source_texts_lacking_final_newline": missing_delimiter,
        "source_texts_with_internal_newline": 0,
        "source_texts_containing_carriage_return_preserved": sum("\r" in text for text in texts),
        "source_texts_empty_after_spurs_loader_strip": empty_texts,
        "source_rows_recovered_exactly_from_texts_txt": n - missing_delimiter,
        "row_order_and_label_roundtrip_verified": True,
        "official_ten_test_folds_partition_all_rows_once": True,
        "derived_five_test_folds_partition_all_rows_once": True,
        "split_5_protocol": "Pair disjoint official test folds (0+1, 2+3, 4+5, 6+7, 8+9); sorted test row indices; train is sorted complement. This five-fold file is derived, not published upstream.",
        "folds": fold_audit,
    }
    with (dest / "atcbench_audit.json").open("w", encoding="utf-8") as target:
        json.dump(audit, target, indent=2, ensure_ascii=False)
        target.write("\n")
    return audit


def main() -> None:
    if int(pd.__version__.split(".", 1)[0]) >= 3:
        raise RuntimeError("Use pandas 2.x to write split_5.pkl compatible with the SPURS loader environment")
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="Materialize all sixteen official atcBench repositories")
    choice.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--cache-root", type=Path, default=REPO_ROOT / "datasets" / "_atcbench_cache")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--offline", action="store_true", help="Use only previously downloaded official files")
    args = parser.parse_args()
    names = DATASETS if args.all else args.datasets
    args.output_root.mkdir(parents=True, exist_ok=True)
    for dataset in names:
        audit = materialize(dataset, args.cache_root, args.output_root, args.offline)
        print(f"{dataset}: {audit['n_rows']} rows, {audit['n_classes']} classes, "
              f"5 derived folds; exact text rows {audit['source_rows_recovered_exactly_from_texts_txt']}", flush=True)
    audits = sorted(args.output_root.glob("*/atcbench_audit.json"))
    with (args.output_root / "atcbench_manifest.json").open("w", encoding="utf-8") as target:
        json.dump([json.loads(path.read_text(encoding="utf-8")) for path in audits], target, indent=2)
        target.write("\n")


if __name__ == "__main__":
    main()
