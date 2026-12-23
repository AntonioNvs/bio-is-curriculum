# SPURS — Shared-Probe Unified Reduction and Scheduling

Data-efficient Transformer fine-tuning for text classification. SPURS reuses a single lightweight TF-IDF + Logistic Regression weak-classifier probe to jointly **reduce** the training set (bi-objective instance selection, BIOIS) and **schedule** discrete curriculum phases (Clean -> Diverse -> Hard with progressive sequence lengths 96 -> 160 -> 256), without training an extra PLM difficulty estimator.

> Internal package/CLI names (`bio_is_curriculum`, mode `is_cl`, curriculum method `biois_discrete`) are preserved for compatibility with recorded experiment configs.

## Installation

```sh
uv sync
```

## Datasets

Datasets are fetched from Zenodo and stored under `datasets/<name>/`:

```sh
uv run python download_datasets.py webkb reuters90 books dblp agnews medline yelp_2013
```

The external atcBench corpora use a separate preparation step, which downloads the public release and derives the five outer folds by pairing adjacent official ten-fold test splits. It needs pandas 2 and pyarrow, so run it in an isolated environment:

```sh
uv run --isolated --no-project --with 'pandas<3' --with pyarrow \
  python scripts/prepare_atcbench.py --datasets ohsumed twitter wos11967 trec
```

Do not use the Zenodo `twitter` and `ohsumed` records for this extension: the reported folds come from `prepare_atcbench.py`.

## Running SPURS

### 1. Smoke test (single fold, YAML-first)

```sh
uv run bio-experiment experiments/campaigns/smoke_docker.yaml --folds 0
```

### 2. Single-fold SPURS (`is_cl`)

```sh
uv run bio-run webkb --data_dir datasets --fold 0 --mode is_cl \
  --epochs-per-phase 2 --beta 0.3 --theta 0.2
```

### 3. Multi-fold campaign (YAML)

```sh
# 2x2 factorial (raw, is, cl, is_cl)
uv run bio-experiment experiments/campaigns/factorial_matched_2x2.yaml

# Reuters-90: SPURS with the grouped probe, then the Raw-min2 / Raw-min5 controls
uv run bio-experiment experiments/campaigns/leakfree_spurs_reuters90.yaml
uv run bio-experiment experiments/campaigns/raw_bracket_reuters90.yaml

# External atcBench corpora (one corpus shown)
uv run bio-experiment experiments/campaigns/atcbench_extension_5cv.yaml --dataset ohsumed
```

For environments without Docker (e.g., single-GPU cloud pods), pass `--no-docker` or run via `scripts/run_campaign.py`:

```sh
uv run python scripts/run_campaign.py --campaign y17
```

## Execution Modes

| Mode | Instance Selection (BIOIS) | Curriculum (CL) | Description |
|------|---------------------------|-----------------|-------------|
| `raw` | No | No | Standard fine-tuning on full training set |
| `is` | Yes | No | BIOIS reduction + single-stage fine-tuning |
| `cl` | Signals only | Yes | Phased curriculum on full training set |
| `is_cl` | Yes | Yes | **SPURS** (BIOIS reduction + phased curriculum) |

Literature baselines (`b1` Bengio 2009, `b2` SPDCL, `self_adaptive_pmd`) and alternative curriculum signals (`loss_discrete`, `lrc_discrete`, `td_discrete`, `spcl_soft`, `spcl_loss`) are configured via `--baseline N` or `--curriculum-method`.

## Repository Layout

```
├── src/bio_is_curriculum/   # Core package (CLI, config, selection, signals, curriculum, models, pipeline, results)
├── experiments/campaigns/   # Campaign YAML definitions
├── scripts/                 # Campaign runner and pod utilities
├── analysis/paper/          # Statistical bootstrap, table generation, and leakage audits
├── plot/                    # Paper figure generators and rendered figures
├── results/                 # Unified experiment metrics and configs (heavy per-fold dumps gitignored)
├── docs/                    # Technical documentation
└── tests/                   # Unit and integration tests
```

## Aggregating Results

```sh
uv run bio-summary results/<experiment_id>/
```

## Checking the Paper's Numbers

The point estimates and mean times of Tables 4, 5, and 6 can be recomputed without a GPU from tracked per-class counts:

```sh
uv run python analysis/paper/verify_paper_tables.py
```

[Experimental Matrix](docs/EXPERIMENTS.md) maps each paper table to its campaign and results. Row-level predictions are not included, so the bootstrap intervals cannot be recomputed from this repository alone.

## Documentation

- [Project Overview](docs/PROJECT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Configuration Reference](docs/CONFIGURATION.md)
- [Experimental Matrix](docs/EXPERIMENTS.md)
- [Baselines Catalog](docs/BASELINES.md) & [Implementing Baselines](docs/IMPLEMENTING_BASELINES.md)
