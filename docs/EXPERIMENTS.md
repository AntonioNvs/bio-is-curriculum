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
| **External atcBench Extension** | Check the short full-data control on further corpora | `atcbench_extension_5cv.yaml`, `wikivitals_probe_feasible.yaml` (exploratory) |
| **Induced Scarcity (WOS11967)** | Ask the rare-class question on a corpus with no train/test text overlap: 11 of 33 classes reduced in training only, Raw-min2 / Raw-min5 / SPURS | `wos11967_rare_classes.yaml` |
| **External Same-Budget & Seed Stability** | Full-data Raw at SPURS's own measured budget on the three external corpora, and both arms under two further training seeds | `raw_budget_external_stage1.yaml`, `raw_budget_external_stage2.yaml`, `stability_seeds_external.yaml` |
| **Literature Baselines** | Compare against Bengio 2009 (`b1`), SPDCL (`b2`), and Self-Adaptive PMD | `b1_is_ablation.yaml`, `spdcl_is_ablation.yaml`, `self_adaptive_pmd.yaml` |
| **Backbone Transfer (RoBERTa-base)** | Validate SPURS across a second Transformer backbone | `roberta_books_stage1.yaml`, `roberta_books_stage2.yaml`, `roberta_reuters_stage1.yaml`, `roberta_reuters_stage2.yaml` |

## Paper Tables, Campaigns, and Results

| Paper item | Campaign | Tracked results |
|------------|----------|-----------------|
| Reuters-90 SPURS (Tables 4-5, Figures 1b, 3, 4) | `leakfree_spurs_reuters90.yaml` | `results/reuters90-5cv-*_lf_spurs/` |
| Reuters-90 Raw-min2 and Raw-min5 (same items) | `raw_bracket_reuters90.yaml` | `results/reuters90-5cv-*_y18_raw_min{2,5}_926/` |
| External corpora (Table 6) and TREC coarse | `atcbench_extension_5cv.yaml` | `results/atcbench_extension/`, `analysis/paper/out/atcbench_{results,folds}.csv` |
| TREC-50 diagnostic (appendix) | configuration saved with each run | `results/trec50_diagnostic/` |
| WikiVitals pilot (appendix) | `wikivitals_probe_feasible.yaml` | `results/wikivitals_probe_feasible/` |

The `*_raw_budget` and `*_raw_min5_budget` Reuters-90 runs are earlier controls with other step caps. They are **not** the runs reported in the paper.

### The 24/12 extension package (Y19-Y21)

The advisor's 24/12 review asks three further experiments. They reuse the existing harness; only the fold load of Y19 is new.

| Campaign | Short name | Scope | Budget |
|---|---|---|---|
| `wos11967_rare_classes.yaml` | `y19` | 3 arms x 2 encoders x 3 seeds x 5 folds = 90 fits | ~12 GPU-h |
| `raw_budget_external_stage1.yaml` | `y20a` | SPURS + Raw@2 on fold 0 of three corpora = 6 fits | ~0.6 GPU-h |
| `raw_budget_external_stage2.yaml` | `y20` | capped Raw on 3 corpora x 5 folds = 15 fits | ~1.4 GPU-h |
| `stability_seeds_external.yaml` | `y21` | 2 arms x 3 corpora x 2 seeds x 5 folds = 60 fits | ~5.4 GPU-h |

**Y19, induced scarcity on WOS11967.** The Reuters-90 rare-class slice is partly contaminated: 130 of the 175 test rows of its lowest-support group repeat a training text under another label. WOS11967's 11,967 texts are all distinct, so the same question can be asked with an intact test set and scarcity induced on the training side. Eleven of the 33 classes are reduced per fold (four to two texts, three to three, four to four); the 55 class-fold pairs cover all 33 classes and 3,981 test rows. The masks are shared across models, methods and seeds and live in `experiments/protocols/wos11967_rare/wos11967/`; `rare_mask_dir` makes `pipeline/runner.py` load them in place of `load_aligned_fold` + `split_train_val`, so validation and test are untouched and the removed texts take no part in the probe, the vocabulary or the IDF. The +22 copies reach Raw-min5 through `raw_upsample_min_count: 5` and SPURS through `maybe_upsample_for_biois`. Both Raw arms keep the same update count per fold (543/528/561/540/552); SPURS is **not** step-matched and its measured time is reported beside them.

```sh
uv run python scripts/preflight_wos_rare.py                 # hashes + masks, CPU, seconds
uv run python scripts/run_campaign.py --campaign y19 --only wos11967:0   # fold 0 first
uv run python scripts/run_campaign.py --campaign y19
uv run python scripts/collect_wos_rare_predictions.py
cd experiments/protocols/wos11967_rare && uv run python avaliar_wos.py \
    ../../../datasets/wos11967 ../../../analysis/paper/out/wos_rare_preds/modernbert/42 \
    --saida resumo_mb_42
```

Read `resumo.csv`'s `rare` row, column `min5_minus_min2_pp`, before anything else; then `spurs_minus_min5_pp`, the `other`/`k2`/`k3`/`k4` rows and `pooled_all`. Folds and the 55 cells are not independent replicates.

**Y20a + Y20, the external same-budget control.** `experiments/protocols/intervalos/tempos_por_fold.csv` records SPURS's budget per fold on the 22/12 machine (`target_s`: 541.0 s OHSUMED, 96.0 s Twitter, 360.8 s WOS11967, i.e. 2.31 / 2.67 / 2.36 interpolated passes). Those seconds belong to that machine, so Y20a measures SPURS and Raw@2 side by side on fold 0 here, and `scripts/calibrate_budget_steps.py --write` derives the per-corpus step cap from `timings.csv` and `phase_metrics.csv` — never from a test score — and fills Y20's three `TODO(placeholder)` caps. `run_campaign.py` refuses Y20 until that is done.

**Y21, seed stability.** SPURS and Raw@2 on the three original external corpora under training seeds 1042 and 2042, with `random_state` fixed at 42, so the split, the BIO-IS fit and the curriculum stay exactly as Table 6 reports them and only the fine-tuning varies. The seed-42 cells are read from `results/atcbench_extension/` and are not repeated.

### One pod per experiment

Each experiment runs on its own pod, and the pod stops itself when there is nothing left to run:

```sh
# On a fresh pod the repo has to be there first, at the revision you want:
# the bootstrap checks out main, which does not carry these campaigns until
# the branch is merged.
export REPO_REF=feat/extension-24dez-experiments
mkdir -p /workspace/logs && git clone --branch "$REPO_REF" \
    https://github.com/AntonioNvs/bio-is-curriculum.git /workspace/bio-is-curriculum

cd /workspace/bio-is-curriculum
nohup bash scripts/run_pod_experiment.sh rare > /workspace/logs/rare.nohup.log 2>&1 &
```

`scripts/run_pod_experiment.sh {rare|budget|stability}` bootstraps the pod, prepares the atcBench corpora it needs, runs the campaign(s) through the resumable runner, wedges the calibration between Y20a and Y20, collects Y19's predictions, and chains `scripts/stop_pod.sh` with `;` so a failed campaign stops the pod too. Every log lands in `/workspace/logs/`.

Each run keeps its configuration, timings, and phase metrics. Row-level predictions are not tracked; `analysis/paper/out/class_counts_*.csv` holds per-class support, predicted, and true-positive counts, from which `analysis/paper/verify_paper_tables.py` recomputes Tables 4-6 (point estimates and mean times).

### External data preparation

- `scripts/prepare_atcbench.py` derives five outer folds from the ten official ones (0+1, ..., 8+9). These are not official atcBench scores.
- `scripts/prepare_wikivitals.py` builds the 340-class flat WikiVitals subset from the source files pinned by hash in the script.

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
