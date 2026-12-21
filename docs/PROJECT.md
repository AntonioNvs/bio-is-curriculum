# Project Overview

## Goal

**SPURS** (*Shared-Probe Unified Reduction and Scheduling*) fine-tunes Transformer classifiers (ModernBERT-base and RoBERTa-base) on text classification benchmarks using **Bi-Objective Instance Selection (BIOIS)** and **Curriculum Learning (CL)** to improve the **efficiency–quality Pareto frontier**. A single lightweight TF-IDF weak-classifier probe supplies the statistics for both stages.

## Core Mechanism

Weak-classifier signals (redundancy, noise, margin, and bounded entropy from BIOIS) are reused to:

1. **Prune** redundant and noisy training instances via stochastic bi-objective IS (`beta`, `theta`), with optional leak-free internal CV and rare-class floor (`min5`).
2. **Pace** difficulty during PLM fine-tuning across three discrete phases (`clean` -> `diverse` -> `hard`) with progressive sequence lengths (`96 -> 160 -> 256` tokens). Confident weak-classifier errors are deferred to the hard phase and softly downweighted.

## Experiment Matrix (2x2 Factorial)

| Mode | Instance Selection | Curriculum | Role |
|------|--------------------|------------|------|
| `raw` | No | No | Full-data reference (including time-matched budget controls) |
| `is` | Yes | No | Instance-selection ablation |
| `cl` | Signals only | Yes | Curriculum-only ablation |
| `is_cl` | Yes | Yes | **Main method (SPURS)** |

Literature baselines (`b1` Bengio 2009, `b2` SPDCL, `self_adaptive_pmd`) and alternative difficulty signals (`loss_discrete`, `lrc_discrete`, `td_discrete`, `spcl_soft`, `spcl_loss`) are evaluated under the same harness.

## Datasets

| Dataset | Role | CV |
|---------|------|----|
| `webkb`, `reuters90` | Imbalanced / extreme-imbalance benchmarks | 5/10-fold |
| `books`, `dblp` | Medium-scale text classification | 5-fold |
| `agnews`, `yelp_2013`, `medline` | Large-scale efficiency benchmarks | 5-fold |

Download: `uv run python download_datasets.py webkb reuters90 books dblp agnews yelp_2013`

## Key Metrics

- **Macro-F1** (primary quality metric) and **Hard-slice Macro-F1**
- **Total run time (`total_run_time_s`)** and **model train time (`model_train_time_s`)**
- **Data retention / reduction ratio**
