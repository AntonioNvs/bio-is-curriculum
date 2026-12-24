#!/usr/bin/env python3
"""Derive the Y20 step caps from the Y20a side-by-side measurement.

WHY THIS EXISTS
The external same-budget control (raw_budget_external_stage2.yaml, Y20) trains
full data for exactly the time SPURS spends. The advisor's package records that
budget per fold on the 22/12 machine (experiments/protocols/intervalos/
tempos_por_fold.csv, column ``target_s``: SPURS's total minus its two
intermediate evaluations only). Those seconds are that machine's. The protocol
says to calibrate the steps with the LOCAL throughput and, if the machine
changed, to measure SPURS side by side. Y20a does that measurement; this script
turns it into a step cap.

THE ARITHMETIC, per corpus, from fold 0 of Y20a
    budget_s       = spurs total_run_time_s - the two intermediate pred_time_s
                     (the clean and diverse phases; the hard phase's prediction
                     is the final test evaluation, which Raw also pays)
    overhead_s     = raw2 total_run_time_s - raw2 model_train_time_s
    s_per_step     = raw2 model_train_time_s / raw2 n_iter
    max_steps      = floor((budget_s - overhead_s) / s_per_step)

Nothing here reads a test score: only ``timings.csv`` (seconds) and
``phase_metrics.csv`` (step counts and prediction seconds). The script asserts
that neither torch nor transformers is imported, like the other analysis tools.

USAGE
    uv run python scripts/calibrate_budget_steps.py --results-dir results/raw_budget_external
    uv run python scripts/calibrate_budget_steps.py --results-dir results/raw_budget_external --write

Without --write it prints the table and changes nothing. With --write it
replaces the three ``TODO(placeholder)`` caps of
experiments/campaigns/raw_budget_external_stage2.yaml in place, in the order the
jobs declare their corpora, and writes the full derivation to
analysis/paper/out/budget_steps_external.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

for _mod in ("torch", "transformers"):
    assert _mod not in sys.modules, f"{_mod} must not be imported by this script"

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE2_YAML = REPO_ROOT / "experiments" / "campaigns" / "raw_budget_external_stage2.yaml"
OUT_CSV = REPO_ROOT / "analysis" / "paper" / "out" / "budget_steps_external.csv"
PLACEHOLDER = "TODO(placeholder)"

# The corpora, in the order raw_budget_external_stage2.yaml declares its jobs.
CORPORA = ("ohsumed", "twitter", "wos11967")

# The 22/12 reference, for the deviation column only. Never used as the cap.
REFERENCE_TARGET_S = {"ohsumed": 541.0, "twitter": 96.0, "wos11967": 360.8}

SPURS_SUFFIX = "budget_cal_spurs"
RAW2_SUFFIX = "budget_cal_raw2"
FOLD = 0


def _rel(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise (a results dir elsewhere)."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_timings(run_dir: Path) -> dict[str, float]:
    path = run_dir / "timings.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    out: dict[str, float] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            # A run writes one row per timing; the last write wins.
            out[row["name"]] = float(row["seconds"])
    return out


def _read_phases(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / "phase_metrics.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _find_run(results_dir: Path, dataset: str, suffix: str, mode: str) -> Path:
    """The newest run directory for one (corpus, arm) of Y20a, fold 0."""
    pattern = re.compile(rf"^{re.escape(dataset)}-5cv-(?P<ts>[0-9\-]+)_{re.escape(suffix)}$")
    candidates: list[tuple[str, Path]] = []
    for d in sorted(results_dir.iterdir()) if results_dir.is_dir() else []:
        m = pattern.match(d.name)
        if not m:
            continue
        run_dir = d / f"{mode}_fold{FOLD}"
        if (run_dir / "timings.csv").is_file() and (run_dir / "config.json").is_file():
            candidates.append((m.group("ts"), run_dir))
    if not candidates:
        raise SystemExit(
            f"no completed {suffix} run for {dataset} under {results_dir}. "
            "Run campaign y20a first."
        )
    return max(candidates)[1]


def _spurs_budget_s(run_dir: Path) -> tuple[float, float]:
    """SPURS's total minus its two intermediate evaluations.

    phase_metrics.csv carries one row per phase. The final row's prediction is
    the test evaluation that Raw pays too, so only the earlier phases'
    ``pred_time_s`` is subtracted — the same definition as ``target_s`` in
    tempos_por_fold.csv.
    """
    total = _read_timings(run_dir)["total_run_time_s"]
    phases = _read_phases(run_dir)
    if len(phases) < 2:
        raise SystemExit(f"{run_dir}: expected the three SPURS phases, found {len(phases)}")
    extra_eval = sum(float(r["pred_time_s"] or 0.0) for r in phases[:-1])
    return total - extra_eval, extra_eval


def _raw2_throughput(run_dir: Path) -> tuple[float, float, int]:
    timings = _read_timings(run_dir)
    total = timings["total_run_time_s"]
    train = timings["model_train_time_s"]
    phases = _read_phases(run_dir)
    n_iter = int(float(phases[-1]["n_iter"]))
    if n_iter <= 0:
        raise SystemExit(f"{run_dir}: n_iter is {n_iter}")
    return total - train, train / n_iter, n_iter


def calibrate(results_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in CORPORA:
        spurs_dir = _find_run(results_dir, dataset, SPURS_SUFFIX, "is_cl")
        raw_dir = _find_run(results_dir, dataset, RAW2_SUFFIX, "raw")
        budget_s, extra_eval_s = _spurs_budget_s(spurs_dir)
        overhead_s, s_per_step, raw2_steps = _raw2_throughput(raw_dir)
        trainable_s = budget_s - overhead_s
        if trainable_s <= 0:
            raise SystemExit(
                f"{dataset}: SPURS's budget ({budget_s:.1f} s) does not cover Raw's "
                f"own overhead ({overhead_s:.1f} s); nothing to cap."
            )
        max_steps = int(math.floor(trainable_s / s_per_step))
        reference = REFERENCE_TARGET_S[dataset]
        rows.append({
            "dataset": dataset,
            "spurs_run": _rel(spurs_dir),
            "raw2_run": _rel(raw_dir),
            "spurs_total_s": round(budget_s + extra_eval_s, 3),
            "spurs_extra_eval_s": round(extra_eval_s, 3),
            "budget_s": round(budget_s, 3),
            "raw2_overhead_s": round(overhead_s, 3),
            "raw2_steps_2_epochs": raw2_steps,
            "s_per_step": round(s_per_step, 6),
            "max_steps": max_steps,
            "approx_epochs": round(max_steps / (raw2_steps / 2), 4),
            "reference_target_s_20261222": reference,
            "budget_vs_reference_pct": round(100.0 * (budget_s / reference - 1.0), 3),
        })
    return rows


def write_caps(rows: list[dict[str, object]]) -> None:
    text = STAGE2_YAML.read_text(encoding="utf-8")
    # Count the caps themselves, not the header prose that names the marker.
    found = len(re.findall(rf"max_steps: \[{re.escape(PLACEHOLDER)}\]", text))
    if found != len(CORPORA):
        raise SystemExit(
            f"{STAGE2_YAML.name} holds {found} {PLACEHOLDER} entries, expected "
            f"{len(CORPORA)}. The caps were filled already, or the file changed; "
            "revert it before calibrating again."
        )
    # The placeholders sit one per job, in CORPORA order (each job names its own
    # dataset, so the order is checked rather than trusted).
    for row in rows:
        dataset = str(row["dataset"])
        job = re.search(
            rf"- datasets: \[{dataset}\].*?training\.max_steps: \[{re.escape(PLACEHOLDER)}\]",
            text,
            re.DOTALL,
        )
        if job is None:
            raise SystemExit(f"{STAGE2_YAML.name}: no placeholder job for {dataset}")
        text = text[: job.start()] + job.group(0).replace(
            f"[{PLACEHOLDER}]", f"[{row['max_steps']}]"
        ) + text[job.end():]
    STAGE2_YAML.write_text(text, encoding="utf-8")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path,
                        default=REPO_ROOT / "results" / "raw_budget_external")
    parser.add_argument("--write", action="store_true",
                        help="fill the Y20 caps in place and write the derivation CSV")
    opts = parser.parse_args()

    rows = calibrate(opts.results_dir)
    print(json.dumps(rows, indent=2))
    if opts.write:
        write_caps(rows)
        print(f"\nwrote caps into {_rel(STAGE2_YAML)}")
        print(f"wrote derivation to {_rel(OUT_CSV)}")
    else:
        print("\n(dry run: pass --write to fill the caps)")


if __name__ == "__main__":
    main()
