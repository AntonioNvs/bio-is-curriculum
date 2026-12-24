"""Single source of truth for experiment defaults."""

SCHEMA_VERSION = "1.0.0"

DEFAULTS: dict = {
    "schema_version": SCHEMA_VERSION,
    "model": "modernbert",
    "hf_model": "answerdotai/ModernBERT-base",
    "train_fraction": 1.0,
    "results_dir": "results",
    "data_dir": "datasets",
    "random_state": 42,
    # Seed of the fine-tuned model only (init, dropout, shuffle). None = random_state.
    # The split, BIO-IS fit and curriculum stay on random_state, so changing it
    # repeats training over the same selection.
    "train_seed": None,
    "hard_slice_quantile": 0.8,
    "beta": 0.3,
    "theta": 0.2,
    # Group the BIO-IS weak classifier's internal 5-fold CV by (text, label), so
    # the min-2/min-5 copies of a document (and natural same-label duplicates)
    # never sit on both sides of a probe fold. False = original StratifiedKFold.
    "biois_group_duplicates": False,
    "epochs": 6,
    "epochs_per_phase": 2,
    "max_steps": None,
    "batch_size": 32,
    "eval_batch_size": 64,
    "max_length": 256,
    "lr": 2.0e-5,
    "weight_decay": 1.0e-3,
    "warmup_ratio": 0.06,
    "imbalance_method": "inverse_freq_ce",
    "effective_num_beta": 0.9999,
    "dist_bal_tau": 1.0,
    "dist_bal_logit_bias": 0.1,
    "aug_target_min_count": 5,
    "aug_ratio": 0.25,
    "aug_random_swap": 0.2,
    "aug_random_delete": 0.1,
    # If set, the raw (full-training) arm upsamples its training set to at least
    # this many examples per class before fine-tuning — the same min-per-class
    # replacement rule the BIO-IS arms apply, so a Raw control can be matched to
    # SPURS's rare-class handling (advisor's duplication check). None = off.
    "raw_upsample_min_count": None,
    # Induced-scarcity protocol (WOS11967 rare classes, advisor's 24/12 package).
    # When set, the fold load and the train/val split come from
    # experiments/protocols/wos11967_rare/wos11967 (indices.npz) instead of
    # DatasetLoader.load_aligned_fold + split_train_val, so validation and test
    # stay intact and 11 of the 33 classes are reduced in training only.
    # None = off (every other campaign).
    "rare_mask_dir": None,
    "curriculum_method": "biois_discrete",
    "curriculum_beta": 0.5,
    "curriculum_q_low": 0.3,
    "curriculum_q_mid": 0.6,
    "curriculum_q_high": 0.95,
    "curriculum_margin_weight": 0.6,
    "curriculum_entropy_weight": 0.4,
    "curriculum_length_weight": 0.25,
    "curriculum_noise_weight_phases": ("hard",),
    "curriculum_phase_max_lengths": (96, 160, 256),
    "curriculum_n_steps": 6,
    "curriculum_alpha_decay": 10.0,
    "curriculum_soft_lambda_init": 0.25,
    "curriculum_soft_lambda_growth": 1.4,
    "curriculum_soft_lambda_max": 1.0,
    "curriculum_soft_min_weight": 1e-3,
    "curriculum_soft_stability_tol": 5e-3,
    "curriculum_soft_saturation_patience": 2,
    "curriculum_soft_max_effective_steps": 6,
    "curriculum_loss_scheme": "linear",
    "curriculum_lambda_init": 0.5,
    "curriculum_lambda_step": 0.5,
    "curriculum_lambda_mult": 1.0,
    "curriculum_lambda_max": None,
    "curriculum_lambda2": None,
    "curriculum_loss_prior_reliability": True,
    "curriculum_min_weight": 1e-3,
    "curriculum_loss_recompute_every": 2,
    "td_probe_epochs": 2,
    "td_metric": "confidence",
    "sa_prompt_suffix": " This text is [MASK].",
    "sa_hard_fraction": 0.6,
    "sa_rank_exponent": 2.0,
    "sa_score_batch_size": 64,
    "spdcl_n_bins": 5,
    "spdcl_curriculum_epochs": None,
    "spdcl_anneal_epochs": 1,
    "spdcl_norm_subsample": None,
    "b1_easy_fraction": 0.5,
    "b1_use_global_quantile": True,
    "class_balanced_loss": None,
    "cuda_device_id": 7,
    "docker_image": "bio-is-curriculum:latest",
    "docker_gpu_id": 7,
    "docker_cpus": 16,
    "docker_memory": "32g",
    "docker_container_workdir": "/app",
}
