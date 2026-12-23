#!/usr/bin/env python3
"""Prepare a pinned, flat WikiVitals leaf classification diagnostic for SPURS.

The official hierarchy and splits are retained as provenance; this derived
single-label task is not comparable with hierarchical WikiVitals scores.
No GPU is used. The `probe_feasible` variant excludes labels with fewer than
six independent training texts, since the unchanged grouped five-fold BIO-IS
probe cannot estimate out-of-fold scores for those labels reliably.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pandas as pd


COMMIT = "611703235b2483834316c494db5748bbe0061194"
SHA256 = {
    "train": "3309c494ca3cf2f4960c7a6ab089603390f106fd3ce9a6499d8262f223db38be",
    "val": "167a478252dd6ea5073ef3467dfaeb091227ccae11be4d0dc76977d550922a5e",
    "test": "c0df0e52febd4d4dc734467e93bc45e39d92641491934417d71b5202a10f94ca",
}


def load(source: Path):
    splits = {}
    for split, digest in SHA256.items():
        path = source / f"hwv_{split}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source hash mismatch: {path}")
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        if any(not isinstance(x.get("token"), list) or len(x["token"]) != 1 or
               not isinstance(x.get("label"), list) or not x["label"] for x in rows):
            raise ValueError(f"Unexpected official format: {path}")
        splits[split] = [(x["token"][0].strip(), x["label"][-1], i)
                         for i, x in enumerate(rows)]
    return splits


def make(source: Path, output: Path, variant: str):
    splits = load(source)
    train_all, val_all, test_all = (splits[s] for s in ("train", "val", "test"))
    train_counts = Counter(label for _, label, _ in train_all)
    test_counts = Counter(label for _, label, _ in test_all)
    if variant == "full":
        labels = set(train_counts)
    elif variant == "probe_feasible":
        labels = {y for y, n in train_counts.items() if n >= 6 and test_counts[y]}
    else:
        raise ValueError(variant)

    train = [r for r in train_all if r[1] in labels]
    val = [r for r in val_all if r[1] in labels]
    test = [r for r in test_all if r[1] in labels]

    # Reject ambiguous exact test text rather than assigning its incompatible
    # gold labels to the same input. Keep a source-row audit of every exclusion.
    test_labels_by_text = defaultdict(set)
    for text, y, _ in test:
        test_labels_by_text[text].add(y)
    conflict_texts = {t for t, ys in test_labels_by_text.items() if len(ys) > 1}
    excluded = [row for row in test if row[0] in conflict_texts]
    test = [row for row in test if row[0] not in conflict_texts]

    tr_texts = {text for text, _, _ in train}
    overlap = [row for row in test if row[0] in tr_texts]
    if overlap:
        raise ValueError(f"Official train/test exact text overlap: {len(overlap)} rows")
    if any(not t or "\n" in t or "\r" in t for t, _, _ in train + test):
        raise ValueError("One or more texts are empty or multiline")
    distinct = Counter(y for y, _ in set((y, text) for text, y, _ in train))
    if variant == "probe_feasible" and min(distinct.values()) < 6:
        raise ValueError("Probe-feasible subset has fewer than six independent texts")

    output.mkdir(parents=True, exist_ok=True)
    (output / "splits").mkdir(exist_ok=True)
    all_rows = train + test
    (output / "texts.txt").write_text("\n".join(r[0] for r in all_rows) + "\n", encoding="utf-8")
    (output / "score.txt").write_text("\n".join(r[1] for r in all_rows) + "\n", encoding="utf-8")
    pd.DataFrame([{"fold_id": 0, "train_idxs": list(range(len(train))),
                   "test_idxs": list(range(len(train), len(all_rows)))}]).to_pickle(output / "splits" / "split_1.pkl")
    manifest = {
        "source": "RomanPlaud/revisitingHTC", "commit": COMMIT,
        "source_sha256": SHA256, "variant": variant,
        "derived_task": "flat final-path-label single-label classification",
        "official_splits": {s: len(v) for s, v in splits.items()},
        "train_rows": len(train), "test_rows": len(test),
        "official_validation_rows_unused": len(val_all),
        "train_classes": len(labels),
        "test_supported_classes": len(set(y for _, y, _ in test)),
        "test_rows_excluded_ambiguous": [(i, y) for _, y, i in excluded],
        "test_rows_excluded_unseen_or_filtered": [i for _, y, i in test_all if y not in labels],
        "train_label_counts": dict(sorted(Counter(y for _, y, _ in train).items())),
        "test_label_counts": dict(sorted(Counter(y for _, y, _ in test).items())),
        "train_distinct_text_label_groups_min": min(distinct.values()),
        "test_rows_train_support_2_to_4": sum(1 for _, y, _ in test if 2 <= train_counts[y] <= 4),
        "test_rows_train_support_6_to_10": sum(1 for _, y, _ in test if 6 <= train_counts[y] <= 10),
        "notes": [
            "Official validation is retained as provenance but not added to training.",
            "The existing SPURS pipeline derives an internal stratified 10% validation from official training.",
            "The probe_feasible variant is a feasibility sensitivity analysis; it does not validate the floor on original 2-4-shot classes.",
            "Use a fixed, predeclared set of test-supported labels for macro-F1; stratify by original training support.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "source_row_ids.json").write_text(json.dumps({"train": [i for _, _, i in train],
        "test": [i for _, _, i in test], "val_unused": [i for _, _, i in val]}, indent=2) + "\n")
    print(json.dumps({k: (len(v) if k.startswith("test_rows_excluded") else v)
        for k, v in manifest.items() if k not in {"train_label_counts", "test_label_counts", "notes", "source_sha256"}}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variant", choices=["full", "probe_feasible"], required=True)
    a = p.parse_args()
    make(a.source, a.output, a.variant)


if __name__ == "__main__":
    main()
