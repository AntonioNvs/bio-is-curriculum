# Architecture

## Layer Diagram

```
YAML / CLI  -->  ExperimentConfig  -->  pipeline/runner.py
                                            |
          +---------------------------------+---------------------------------+
          v                                 v                                 v
     data/loader                     selection/biois                   models/modernbert
     preprocessing                  (TF-IDF weak clf)                  models/roberta
          |                                 |                          models/logistic_regression
          +---------------------------------+---------------------------------+
                                            |
                    +-----------------------+-----------------------+
                    v                       v                       v
               raw / is             curriculum/methods         baselines/bN
            (single stage)             (phased CL)          (phased or dynamic)
                    |                       |                       |
                    +-----------------------+-----------------------+
                                            v
                                   results/recorder.py
```

## Module Boundaries (`src/bio_is_curriculum/`)

| Package | Responsibility |
|---------|----------------|
| `cli/` | Console entry points (`bio-run`, `bio-experiment`, `bio-summary`, `bio-significance`, `bio-equivalence`, `bio-identify-latest`) |
| `config/` | `ExperimentConfig` schema, YAML campaign expansion, defaults, CUDA device configuration |
| `data/` | Dataset I/O, stratified CV splits, validation split, rare-class upsampling |
| `selection/` | BIOIS bi-objective instance selection (including leak-free probe support) |
| `signals/` | Difficulty scorers shared by CL and baselines (`biois`, `lrc`, `loss`, `training_dynamics`, `oracle_margin`, `nuclear_norm`, `self_adaptive`, `heuristics`) |
| `curriculum/` | Curriculum orchestrator, class-balance helpers, and methods (`biois_discrete`, `spcl_soft`, `spcl_loss`, `self_adaptive_pmd`, heuristics) |
| `baselines/` | Literature CL baselines (`b1_bengio2009`, `b2_spdcl`) |
| `models/` | ModernBERT, RoBERTa, and Logistic Regression training backends |
| `training/` | Phased, dynamic, and PMD batch-sampling training loops |
| `pipeline/` | Mode dispatch (`raw`, `is`, `cl`, `is_cl`, `bN`) and single-fold execution |
| `results/` | Per-fold artifact recording, cross-fold aggregation, bootstrap/significance, and summary export |

## Trainer Kinds

| Kind | Used by | API |
|------|---------|-----|
| `phased` | `biois_discrete`, `spcl_*`, `b1` | `model.fit_stage()` per phase |
| `dynamic` | `b2` SPDCL | `model.fit_epoch()` + per-epoch reorder |
| `pmd_sampling` | `self_adaptive_pmd` | Single `fit_stage()` with `PMDBatchSampler` |

## Extension Points

- New **curriculum method**: subclass `BIOISCurriculumBase`, register in `curriculum/methods/registry.py`.
- New **baseline**: see [IMPLEMENTING_BASELINES.md](IMPLEMENTING_BASELINES.md).
- New **difficulty signal**: implement under `signals/`.
