# Experiments

Campaign YAMLs live in [`experiments/campaigns/`](../experiments/campaigns/). All experiments share the same 5-fold stratified CV harness, ModernBERT-base default backbone (with RoBERTa-base transfer campaigns), and paired bootstrap evaluation (`analysis/paper/`).

## Core Experimental Blocks

| Block | Purpose | Representative Campaigns |
|-------|---------|--------------------------|
| **2x2 Factorial (`raw`, `is`, `cl`, `is_cl`)** | Isolate instance selection, curriculum scheduling, and their combination (SPURS) | `factorial_matched_2x2.yaml`, `factorial_matched_medline.yaml`, `dblp_books_factorial.yaml` |
| **Time- & Step-Budget Controls** | Compare SPURS against full-data `raw` matched to SPURS's wall-clock / step budget | `raw_budget_reuters90.yaml`, `raw_bracket_reuters90.yaml`, `short_budget_bracket.yaml`, `elicit_followup.yaml` |
| **Leak-Free & Min-5 Controls** | Verify internal-CV leak-free probe and rare-class floor (`min5`) | `leakfree_spurs_reuters90.yaml`, `raw_min5_reuters90.yaml`, `roberta_books_min5.yaml` |
| **Selection & Signal Controls** | Compare BIOIS selection vs random/stratified subsets and alternative difficulty signals | `controls_random_stratified.yaml`, `controls_signal_same_selection.yaml`, `curriculum_ablations_multi.yaml` |
| **Hyperparameter Sensitivity** | Sweep BIOIS reduction rates (`beta`, `theta`) and curriculum parameters | `beta_theta_sweep.yaml`, `cl_params_ablation_multi.yaml` |
| **Literature Baselines** | Compare against Bengio 2009 (`b1`), SPDCL (`b2`), and Self-Adaptive PMD | `b1_is_ablation.yaml`, `spdcl_is_ablation.yaml`, `self_adaptive_pmd.yaml` |
| **Backbone Transfer (RoBERTa-base)** | Validate SPURS across a second Transformer backbone | `roberta_books_stage1.yaml`, `roberta_books_stage2.yaml`, `roberta_reuters_stage1.yaml`, `roberta_reuters_stage2.yaml` |

## Running Campaigns

```sh
# Local / Docker
uv run bio-experiment experiments/campaigns/factorial_matched_2x2.yaml

# Single-GPU without Docker
uv run bio-experiment experiments/campaigns/leakfree_spurs_reuters90.yaml --no-docker
```

## Statistical Analysis & Tables

Aggregated bootstrap CIs, gates, time calibration, and LaTeX tables are produced by the pipeline in `analysis/paper/`:

```sh
uv run python analysis/paper/build_index.py
uv run python analysis/paper/stats_bootstrap.py
uv run python analysis/paper/make_tables.py
```
