"""Tests over the shipped control-campaign YAMLs.

These read the real files under experiments/campaigns/ rather than inline YAML,
so the artifacts the runbook depends on cannot drift silently. The loader has no
unknown-key validation (see docs/experimentos_maquina.md), so a typo in a
campaign file falls back to DEFAULTS with no error — exactly the failure mode
these tests exist to catch.
"""

from pathlib import Path

from bio_is_curriculum.config.campaign import expand_campaign
from bio_is_curriculum.config.loader import load_experiment_spec

CAMPAIGNS = Path(__file__).resolve().parents[2] / "experiments" / "campaigns"
TIMESTAMP = "20260101-120000"


def _expand(name: str):
    spec = load_experiment_spec(str(CAMPAIGNS / name))
    assert spec.campaign is not None
    return expand_campaign(spec.campaign, timestamp=TIMESTAMP)


def test_y3_expands_to_four_arms_per_dataset():
    batches = _expand("controls_signal_same_selection.yaml")
    # 3 datasets x 4 jobs (composite, margin-only, entropy-only, random phases)
    assert len(batches) == 12

    arms = {b.experiment_id.rsplit("_sel_", 1)[-1] for b in batches}
    assert arms == {"composite", "margin_only", "entropy_only", "random_phases"}

    for batch in batches:
        assert batch.modes == ["is_cl"]
        assert batch.folds == [0, 1, 2, 3, 4]


def test_y3_freezes_selection_across_arms():
    """All four arms must share beta/theta/random_state, or the control is void.

    The whole point is that BIOIS picks the same survivors in every arm, so the
    difficulty score is the only variable.
    """
    batches = _expand("controls_signal_same_selection.yaml")
    signatures = {
        (b.run.beta, b.run.theta, b.run.random_state, b.run.dataset) for b in batches
    }
    # One signature per dataset, not per arm.
    assert len(signatures) == 3
    assert {s[:3] for s in signatures} == {(0.3, 0.2, 42)}


def test_y3_random_phases_method_reaches_the_config():
    """curriculum.method: [random_discrete] must survive into ExperimentConfig.

    Guards the silent-key failure mode: if the key were misspelled the loader
    would keep the default biois_discrete and the arm would silently duplicate
    the composite reference instead of testing random ordering.
    """
    batches = _expand("controls_signal_same_selection.yaml")
    random_arms = [b for b in batches if b.experiment_id.endswith("_sel_random_phases")]

    assert len(random_arms) == 3
    for batch in random_arms:
        assert batch.run.curriculum_method == "random_discrete"


def test_y3_score_arms_carry_their_weights():
    batches = _expand("controls_signal_same_selection.yaml")
    by_arm = {b.experiment_id.rsplit("_sel_", 1)[-1]: b for b in batches if "books" in b.experiment_id}

    assert by_arm["composite"].run.curriculum_method == "biois_discrete"
    assert (by_arm["composite"].run.curriculum_margin_weight,
            by_arm["composite"].run.curriculum_entropy_weight) == (0.6, 0.4)

    assert (by_arm["margin_only"].run.curriculum_margin_weight,
            by_arm["margin_only"].run.curriculum_entropy_weight) == (1.0, 0.0)

    assert (by_arm["entropy_only"].run.curriculum_margin_weight,
            by_arm["entropy_only"].run.curriculum_entropy_weight) == (0.0, 1.0)

    # The random-phases arm keeps the composite weights: only the ordering score
    # changes, so its margin/entropy inputs must stay identical to the reference.
    assert (by_arm["random_phases"].run.curriculum_margin_weight,
            by_arm["random_phases"].run.curriculum_entropy_weight) == (0.6, 0.4)


def test_y3_quantiles_are_not_dropped():
    """q_low/q_mid/q_high must reach the config for every arm, including random."""
    batches = _expand("controls_signal_same_selection.yaml")
    for batch in batches:
        assert tuple(batch.run.curriculum_q) == (0.3, 0.6, 0.95)


def test_y1_excludes_medline_and_the_raw_epoch_job():
    """Y1 is scoped to five datasets and one job; medline is deferred by design."""
    batches = _expand("factorial_matched_2x2.yaml")
    datasets = {b.dataset for b in batches}
    assert datasets == {"reuters90", "books", "dblp", "agnews", "yelp_2013"}
    assert "medline" not in datasets

    # 5 datasets x 1 job = 5 batches, each with all four modes -> 25 shards of 4.
    assert len(batches) == 5
    for batch in batches:
        assert batch.modes == ["raw", "is", "cl", "is_cl"]


def test_y2_covers_three_raw_budgets():
    batches = _expand("raw_curve_diagnostic.yaml")
    assert len(batches) == 6  # 3 datasets x 2 epoch budgets
    assert {b.run.epochs for b in batches} == {2, 4}
    for batch in batches:
        assert batch.modes == ["raw"]
        assert batch.run.curriculum_method == "biois_discrete"


def test_y5_drops_dblp():
    batches = _expand("beta_theta_sweep.yaml")
    assert {b.dataset for b in batches} == {"reuters90", "books"}
    assert len(batches) == 18  # 2 datasets x 9 grid cells
    for batch in batches:
        assert batch.folds == [0, 1, 2]


def test_y4_expands_to_one_run_per_dataset_at_its_measured_retention():
    """The random-subsample control, filled in from Y1's measured retention.

    One job per dataset rather than one shared matrix value: the retention
    genuinely differs by dataset, and a single constant would give two of the
    three controls the wrong denominator — silently, since the run still
    completes and only the comparison is void.
    """
    batches = _expand("controls_random_stratified.yaml")

    assert len(batches) == 3  # 3 datasets x 1 job x 1 matrix value
    assert {b.dataset for b in batches} == {"books", "reuters90", "agnews"}

    measured = {"reuters90": 0.6370, "books": 0.6596, "agnews": 0.6831}
    for batch in batches:
        assert batch.modes == ["raw"]
        assert batch.folds == [0, 1, 2, 3, 4]
        assert batch.run.train_fraction == measured[batch.dataset]


def _y6_by_arm():
    batches = _expand("short_budget_bracket.yaml")
    by_arm: dict[str, dict[str, object]] = {}
    for b in batches:
        arm = b.experiment_id.rsplit("_", 2)[-2] + "_" + b.experiment_id.rsplit("_", 1)[-1]
        by_arm.setdefault(arm, {})[b.dataset] = b
    return batches, by_arm


def test_y6_expands_to_raw2_on_two_datasets_and_spurs3_on_five():
    batches, by_arm = _y6_by_arm()
    assert len(batches) == 7  # 2 Raw@2 + 5 SPURS@3
    assert set(by_arm) == {"raw_ep2", "spurs_epp1"}
    assert set(by_arm["raw_ep2"]) == {"yelp_2013", "dblp"}
    assert set(by_arm["spurs_epp1"]) == {"reuters90", "books", "dblp", "agnews", "yelp_2013"}
    for batch in batches:
        assert batch.folds == [0, 1, 2, 3, 4]


def test_y6_budget_keys_reach_the_config():
    """The epoch budget is the only variable; a dropped key would rerun Y1 silently."""
    _, by_arm = _y6_by_arm()
    for batch in by_arm["raw_ep2"].values():
        assert batch.modes == ["raw"]
        assert batch.run.epochs == 2
    for batch in by_arm["spurs_epp1"].values():
        assert batch.modes == ["is_cl"]
        assert batch.run.epochs_per_phase == 1
        assert batch.run.epochs == 3


def test_y6_matches_y1_except_the_budget():
    """The new arms pair with the Y1 cells, so every other knob must equal Y1's.

    build_index.py re-asserts this on the run configs (I12); this catches it
    before any GPU time is spent.
    """
    from dataclasses import asdict

    y1 = {b.dataset: b for b in _expand("factorial_matched_2x2.yaml")}
    _, by_arm = _y6_by_arm()
    ignore = {"epochs", "epochs_per_phase", "experiment_id", "timestamp", "run_id"}
    for arm in by_arm.values():
        for dataset, batch in arm.items():
            ref = asdict(y1[dataset].run)
            got = asdict(batch.run)
            diff = {k for k in set(ref) | set(got) if k not in ignore and ref.get(k) != got.get(k)}
            assert not diff, f"{batch.experiment_id}: differs from Y1 on {sorted(diff)}"


def _y9_by_suffix():
    batches = _expand("elicit_followup.yaml")
    return batches, {b.experiment_id.split(f"{TIMESTAMP}_", 1)[1]: b for b in batches}


def test_y9_expands_to_seed_replicates_and_the_books_budget():
    batches, by_suffix = _y9_by_suffix()
    assert len(batches) == 7  # 3 arms x 2 seeds on reuters90 + 1 on books
    assert set(by_suffix) == {
        "s1042_spurs", "s2042_spurs",
        "s1042_raw_ep2", "s2042_raw_ep2",
        "s1042_raw_budget", "s2042_raw_budget",
        "raw_budget",
    }
    for suffix, batch in by_suffix.items():
        assert batch.dataset == ("books" if suffix == "raw_budget" else "reuters90")
        assert batch.folds == [0, 1, 2, 3, 4]


def test_y9_budget_and_seed_keys_reach_the_config():
    """A dropped key would silently rerun the seed-42 arm or an uncapped Raw@3."""
    _, by_suffix = _y9_by_suffix()
    for seed in (1042, 2042):
        spurs = by_suffix[f"s{seed}_spurs"]
        assert spurs.modes == ["is_cl"]
        assert (spurs.run.train_seed, spurs.run.epochs, spurs.run.max_steps) == (seed, 6, None)

        raw2 = by_suffix[f"s{seed}_raw_ep2"]
        assert raw2.modes == ["raw"]
        assert (raw2.run.train_seed, raw2.run.epochs, raw2.run.max_steps) == (seed, 2, None)

        capped = by_suffix[f"s{seed}_raw_budget"]
        assert capped.modes == ["raw"]
        assert (capped.run.train_seed, capped.run.epochs, capped.run.max_steps) == (seed, 3, 840)

    books = by_suffix["raw_budget"]
    assert books.modes == ["raw"]
    assert (books.run.train_seed, books.run.epochs, books.run.max_steps) == (None, 3, 1790)


def test_y9_keeps_the_selection_seed_and_matches_y1():
    """Selection must be frozen: random_state stays 42 and every other knob is Y1's."""
    from dataclasses import asdict

    y1 = {b.dataset: b for b in _expand("factorial_matched_2x2.yaml")}
    batches, _ = _y9_by_suffix()
    ignore = {"epochs", "max_steps", "train_seed", "experiment_id", "timestamp", "run_id"}
    for batch in batches:
        assert batch.run.random_state == 42
        ref = asdict(y1[batch.dataset].run)
        got = asdict(batch.run)
        diff = {k for k in set(ref) | set(got) if k not in ignore and ref.get(k) != got.get(k)}
        assert not diff, f"{batch.experiment_id}: differs from Y1 on {sorted(diff)}"


def test_y10_is_raw2_on_medline_matching_y1_medline():
    from dataclasses import asdict

    batches = _expand("raw_ep2_medline.yaml")
    assert len(batches) == 1
    batch = batches[0]
    assert batch.dataset == "medline"
    assert batch.modes == ["raw"]
    assert batch.experiment_id.endswith("_raw_ep2")
    assert batch.run.epochs == 2

    ref = asdict(_expand("factorial_matched_medline.yaml")[0].run)
    got = asdict(batch.run)
    ignore = {"epochs", "experiment_id", "timestamp", "run_id"}
    diff = {k for k in set(ref) | set(got) if k not in ignore and ref.get(k) != got.get(k)}
    assert not diff, f"differs from y1-medline on {sorted(diff)}"


def test_y13_expands_to_books_roberta_spurs_and_raw2():
    """RoBERTa Books Stage 1: SPURS (is_cl, 6 epochs) + Raw@2 (raw, 2 epochs)."""
    from dataclasses import asdict

    batches = _expand("roberta_books_stage1.yaml")
    assert len(batches) == 2
    by_arm = {b.experiment_id.split(f"{TIMESTAMP}_", 1)[1]: b for b in batches}
    assert set(by_arm) == {"rb_spurs", "rb_raw_ep2"}
    for b in batches:
        assert b.dataset == "books"
        assert b.folds == [0, 1, 2, 3, 4]
        assert b.run.hf_model == "roberta-base"
        assert b.run.random_state == 42
    assert by_arm["rb_spurs"].modes == ["is_cl"] and by_arm["rb_spurs"].run.epochs == 6
    assert by_arm["rb_raw_ep2"].modes == ["raw"] and by_arm["rb_raw_ep2"].run.epochs == 2

    # matches Y1 books except the encoder and the epoch budget
    y1_books = next(b for b in _expand("factorial_matched_2x2.yaml") if b.dataset == "books")
    ignore = {"hf_model", "epochs", "experiment_id", "timestamp", "run_id"}
    for b in batches:
        ref = asdict(y1_books.run)
        got = asdict(b.run)
        diff = {k for k in set(ref) | set(got) if k not in ignore and ref.get(k) != got.get(k)}
        assert not diff, f"{b.experiment_id}: differs from Y1 books on {sorted(diff)}"


def test_y14_books_budget_cap_is_filled_from_y13():
    """Stage 2's Raw-budget cap must equal the value measured from y13's timings."""
    batches = _expand("roberta_books_stage2.yaml")
    assert len(batches) == 1
    batch = batches[0]
    assert batch.dataset == "books"
    assert batch.modes == ["raw"]
    assert batch.run.hf_model == "roberta-base"
    assert batch.run.epochs == 3
    assert batch.run.max_steps == 1794
    # The runner refuses any campaign still carrying the placeholder marker.
    text = (CAMPAIGNS / "roberta_books_stage2.yaml").read_text(encoding="utf-8")
    assert "TODO(placeholder)" not in text


def test_y4_is_no_longer_a_placeholder():
    """The runner refuses any campaign still carrying the marker.

    Y4 is runnable now, so the marker must be gone — and it must not creep back
    in by being quoted in the file's own prose, which would block the campaign
    just as effectively as leaving it in the job.
    """
    text = (CAMPAIGNS / "controls_random_stratified.yaml").read_text(encoding="utf-8")
    assert "TODO(placeholder)" not in text


def test_y15_raw_min5_control_reaches_the_config():
    """The min-5 replacement rule must survive into the run config.

    Guards the silent-key failure mode: if raw_upsample_min_count were dropped
    (misspelled in the YAML, or absent from training_keys), the loader would keep
    the default None and the control would silently rerun plain Raw-budget —
    voiding the whole duplication check.
    """
    batches = _expand("raw_min5_reuters90.yaml")
    assert len(batches) == 6  # 2 encoders x 3 seeds (base 42 + 1042/2042)

    for batch in batches:
        assert batch.modes == ["raw"]
        assert batch.run.raw_upsample_min_count == 5
        assert batch.run.random_state == 42

    # Per-encoder caps: 840 for ModernBERT, 873 for RoBERTa.
    cap_by_hf = {}
    for b in batches:
        cap_by_hf.setdefault(b.run.hf_model, set()).add(b.run.max_steps)
    assert cap_by_hf == {
        "answerdotai/ModernBERT-base": {840},
        "roberta-base": {873},
    }

    # Seeds: the base arm keeps train_seed None (=> random_state 42); the seed
    # arms carry 1042/2042 explicitly, matching y9/y12.
    seeds = {(b.run.hf_model, b.run.train_seed) for b in batches}
    assert seeds == {
        ("answerdotai/ModernBERT-base", None),
        ("answerdotai/ModernBERT-base", 1042),
        ("answerdotai/ModernBERT-base", 2042),
        ("roberta-base", None),
        ("roberta-base", 1042),
        ("roberta-base", 2042),
    }


def test_y16_books_min5_cap_is_filled_and_reaches_config():
    """RoBERTa Books min-5 control: the flag must reach the config, and the budget
    equals y14's (min-5 is a no-op on Books, so the cap is unchanged)."""
    batches = _expand("roberta_books_min5.yaml")
    assert len(batches) == 1
    batch = batches[0]
    assert batch.dataset == "books"
    assert batch.modes == ["raw"]
    assert batch.run.hf_model == "roberta-base"
    assert batch.run.raw_upsample_min_count == 5
    assert batch.run.max_steps == 1794

    text = (CAMPAIGNS / "roberta_books_min5.yaml").read_text(encoding="utf-8")
    assert "TODO(placeholder)" not in text


def test_y17_leakfree_spurs_group_duplicates_reaches_config_and_argv():
    """SPURS leak-free: the grouped-probe flag must survive YAML -> config -> argv.

    Guards the silent-key failure mode (see campaign-silent-key-drop): if
    ``instance_selection.group_duplicates`` were misspelled or unforwarded, the
    y17 arms would silently re-run the leaky SPURS and the whole re-run would be
    void.  Also pins the 6-arm shape (2 encoders x 3 seeds) and that the only
    things differing across arms are hf_model and train_seed.
    """
    from bio_is_curriculum.cli.args import args_to_config, build_parser
    from bio_is_curriculum.cli.experiment import _build_cli_args

    batches = _expand("leakfree_spurs_reuters90.yaml")
    assert len(batches) == 6

    for batch in batches:
        assert batch.modes == ["is_cl"]
        assert batch.run.biois_group_duplicates is True
        assert batch.run.beta == 0.3 and batch.run.theta == 0.2
        assert batch.run.random_state == 42
        argv = _build_cli_args(batch.run, "is_cl", 0, batch.experiment_id)
        assert "--biois-group-duplicates" in argv
        sub = args_to_config(build_parser().parse_args(argv[3:]))
        assert sub.biois_group_duplicates is True

    cap = {(b.run.hf_model, b.run.train_seed) for b in batches}
    assert cap == {
        ("answerdotai/ModernBERT-base", None),
        ("answerdotai/ModernBERT-base", 1042),
        ("answerdotai/ModernBERT-base", 2042),
        ("roberta-base", None),
        ("roberta-base", 1042),
        ("roberta-base", 2042),
    }

    # SPURS is 6 epochs (epochs_per_phase=2), no max_steps, for every arm.
    assert all(b.run.epochs == 6 and b.run.epochs_per_phase == 2 for b in batches)
    assert all(b.run.max_steps is None for b in batches)


def test_y18_expands_to_matched_raw_min2_and_min5_arms():
    """Y18 has both Raw controls across encoders, seeds and identical folds."""
    batches = _expand("raw_bracket_reuters90.yaml")
    assert len(batches) == 12  # 2 arms x 2 encoders x 3 training seeds

    min2 = [b for b in batches if "_raw_min2_926" in b.experiment_id]
    min5 = [b for b in batches if "_raw_min5_926" in b.experiment_id]
    assert len(min2) == len(min5) == 6

    for batch in batches:
        assert batch.dataset == "reuters90"
        assert batch.modes == ["raw"]
        assert batch.folds == [0, 1, 2, 3, 4]
        assert batch.run.random_state == 42
        assert batch.run.max_steps == 926

    # The ordinary min-2 stabilization is already part of split_train_val.
    # The min-2 control therefore leaves the optional second pass disabled.
    assert all(b.run.raw_upsample_min_count is None for b in min2)
    assert all(b.run.raw_upsample_min_count == 5 for b in min5)

    expected_encoders_seeds = {
        ("answerdotai/ModernBERT-base", None),
        ("answerdotai/ModernBERT-base", 1042),
        ("answerdotai/ModernBERT-base", 2042),
        ("roberta-base", None),
        ("roberta-base", 1042),
        ("roberta-base", 2042),
    }
    assert {(b.run.hf_model, b.run.train_seed) for b in min2} == expected_encoders_seeds
    assert {(b.run.hf_model, b.run.train_seed) for b in min5} == expected_encoders_seeds


def test_y18_raw_upsample_flag_round_trips_and_is_off_for_min2():
    """Guard the YAML -> subprocess argv -> parser path that once dropped min-5."""
    from bio_is_curriculum.cli.args import args_to_config, build_parser
    from bio_is_curriculum.cli.experiment import _build_cli_args

    batches = _expand("raw_bracket_reuters90.yaml")
    for batch in batches:
        argv = _build_cli_args(batch.run, "raw", 0, batch.experiment_id)
        flag = "--raw-upsample-min-count"
        if batch.run.raw_upsample_min_count is None:
            assert flag not in argv
        else:
            flag_i = argv.index(flag)
            assert argv[flag_i + 1] == "5"

        parsed = args_to_config(build_parser().parse_args(argv[3:]))
        assert parsed.raw_upsample_min_count == batch.run.raw_upsample_min_count


# --------------------------------------------------------------------------- #
# Advisor's 24/12 package: Y19 (WOS11967 induced scarcity), Y20a/Y20 (external
# same-budget control), Y21 (seed stability on the external corpora).
# --------------------------------------------------------------------------- #
def test_y19_rare_mask_dir_round_trips_and_arms_are_shaped():
    """The induced-scarcity masks must survive YAML -> config -> argv -> parser.

    Guards the silent-key failure mode (see campaign-silent-key-drop): if
    ``rare_mask_dir`` were misspelled or unforwarded, every arm would silently
    train on the FULL WOS11967 folds, the 11 reduced classes would not be
    reduced, and the whole experiment would answer a different question while
    looking healthy.
    """
    from bio_is_curriculum.cli.args import args_to_config, build_parser
    from bio_is_curriculum.cli.experiment import _build_cli_args

    batches = _expand("wos11967_rare_classes.yaml")
    assert len(batches) == 18  # 3 arms x 2 encoders x 3 training seeds

    mask_dir = "experiments/protocols/wos11967_rare/wos11967"
    for batch in batches:
        assert batch.dataset == "wos11967"
        assert batch.folds == [0, 1, 2, 3, 4]
        assert batch.run.random_state == 42
        assert batch.run.train_fraction == 1.0
        assert batch.run.rare_mask_dir == mask_dir
        mode = batch.modes[0]
        argv = _build_cli_args(batch.run, mode, 0, batch.experiment_id)
        flag_i = argv.index("--rare-mask-dir")
        assert argv[flag_i + 1] == mask_dir
        sub = args_to_config(build_parser().parse_args(argv[3:]))
        assert sub.rare_mask_dir == mask_dir

    # The masks exist, and so does the module that reads them.
    assert (CAMPAIGNS.parents[1] / mask_dir / "indices.npz").is_file()

    min2 = [b for b in batches if b.experiment_id.endswith("rare_raw_min2")]
    min5 = [b for b in batches if b.experiment_id.endswith("rare_raw_min5")]
    spurs = [b for b in batches if b.experiment_id.endswith("rare_spurs")]
    assert len(min2) == len(min5) == len(spurs) == 6

    # Both Raw arms: three epochs, no cap, so the 3-epoch limit is what binds and
    # the two arms keep the same update count (543/528/561/540/552 by fold).
    for batch in min2 + min5:
        assert batch.modes == ["raw"]
        assert batch.run.epochs == 3
        assert batch.run.max_steps is None
    assert all(b.run.raw_upsample_min_count is None for b in min2)
    assert all(b.run.raw_upsample_min_count == 5 for b in min5)

    # SPURS: the paper's three phases of two epochs, grouped probe CV. The +22
    # copies come from maybe_upsample_for_biois (min_count=5), not from
    # raw_upsample_min_count, which the runner applies to the raw arm only.
    for batch in spurs:
        assert batch.modes == ["is_cl"]
        assert batch.run.epochs == 6 and batch.run.epochs_per_phase == 2
        assert batch.run.biois_group_duplicates is True
        assert batch.run.beta == 0.3 and batch.run.theta == 0.2

    encoders_seeds = {
        ("answerdotai/ModernBERT-base", 42),
        ("answerdotai/ModernBERT-base", 1042),
        ("answerdotai/ModernBERT-base", 2042),
        ("roberta-base", 42),
        ("roberta-base", 1042),
        ("roberta-base", 2042),
    }
    for arm in (min2, min5, spurs):
        assert {(b.run.hf_model, b.run.train_seed) for b in arm} == encoders_seeds


def test_y19_masks_match_the_declared_design():
    """55 class-fold pairs, 4x2 + 3x3 + 4x4 per fold, batch count preserved.

    If the masks ever drift from the design the step equality between the two Raw
    arms breaks, and `min5 - min2` stops measuring replacement alone.
    """
    import csv

    import numpy as np

    protocol = CAMPAIGNS.parents[1] / "experiments" / "protocols" / "wos11967_rare" / "wos11967"
    with (protocol / "mascaras.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 55
    assert len({r["label"] for r in rows}) == 33
    for fold in range(5):
        ks = sorted(int(r["k_unique"]) for r in rows if int(r["fold"]) == fold)
        assert ks == [2] * 4 + [3] * 3 + [4] * 4

    with np.load(protocol / "indices.npz", allow_pickle=False) as arrays:
        test_rows = 0
        for fold in range(5):
            train = arrays[f"train_{fold}"]
            full = arrays[f"train_full_{fold}"]
            val = arrays[f"val_{fold}"]
            test = arrays[f"test_{fold}"]
            # Validation and test are untouched; training is a subset of the full one.
            assert np.array_equal(np.sort(np.r_[full, val, test]), np.arange(11967))
            assert np.isin(train, full).all()
            assert len(np.unique(train)) == len(train)
            # +22 copies must not add a batch, in any fold (batch size 32).
            batches_min2 = (len(train) + 31) // 32
            batches_min5 = (len(train) + 22 + 31) // 32
            assert batches_min2 == batches_min5
            test_rows += len(test)
    assert test_rows == 11967  # the five test sets partition the corpus


def test_y20a_measures_spurs_and_raw2_side_by_side_on_fold_zero():
    batches = _expand("raw_budget_external_stage1.yaml")
    assert len(batches) == 6  # 3 corpora x 2 arms
    assert {b.dataset for b in batches} == {"ohsumed", "twitter", "wos11967"}
    for batch in batches:
        assert batch.folds == [0]
        assert batch.run.hf_model == "answerdotai/ModernBERT-base"
        assert batch.run.train_seed == 42
        assert batch.run.max_steps is None
        assert batch.run.rare_mask_dir is None   # no class reduction here
    spurs = [b for b in batches if b.modes == ["is_cl"]]
    raw2 = [b for b in batches if b.modes == ["raw"]]
    assert len(spurs) == len(raw2) == 3
    assert all(b.run.epochs == 6 and b.run.biois_group_duplicates for b in spurs)
    assert all(b.run.epochs == 2 for b in raw2)


def test_y20_budget_caps_are_still_gated_on_the_measurement():
    """Y20's caps are measured, not assumed, so they start as placeholders.

    run_campaign.py refuses a campaign whose text carries the marker, which is
    what keeps the same-budget control from running on a guessed budget.
    scripts/calibrate_budget_steps.py --write fills the three caps from Y20a.
    """
    text = (CAMPAIGNS / "raw_budget_external_stage2.yaml").read_text(encoding="utf-8")
    assert text.count("max_steps: [TODO(placeholder)]") == 3

    batches = _expand("raw_budget_external_stage2.yaml")
    assert len(batches) == 3  # one capped Raw job per corpus
    assert {b.dataset for b in batches} == {"ohsumed", "twitter", "wos11967"}
    for batch in batches:
        assert batch.modes == ["raw"]
        assert batch.folds == [0, 1, 2, 3, 4]
        assert batch.run.train_seed == 42
        assert batch.run.hf_model == "answerdotai/ModernBERT-base"
        assert batch.run.warmup_ratio == 0.06   # schedule shape unchanged
        # epochs is nominal; the per-corpus cap is what binds once filled.
        assert batch.run.epochs == 6


def test_y21_varies_only_the_training_seed():
    """Seed stability: train_seed moves, random_state does not.

    If random_state moved too, the split, the BIO-IS fit and the curriculum would
    change with it and the runs would no longer repeat Table 6's selection.
    """
    batches = _expand("stability_seeds_external.yaml")
    assert len(batches) == 12  # 3 corpora x 2 arms x 2 seeds
    assert {b.dataset for b in batches} == {"ohsumed", "twitter", "wos11967"}

    for batch in batches:
        assert batch.folds == [0, 1, 2, 3, 4]
        assert batch.run.random_state == 42
        assert batch.run.train_seed in (1042, 2042)
        assert batch.run.hf_model == "answerdotai/ModernBERT-base"
        assert batch.run.max_steps is None
        assert batch.run.rare_mask_dir is None

    spurs = [b for b in batches if b.modes == ["is_cl"]]
    raw2 = [b for b in batches if b.modes == ["raw"]]
    assert len(spurs) == len(raw2) == 6
    # Byte-identical to atcbench_extension_5cv's atc_ext_spurs / atc_ext_raw2.
    assert all(b.run.epochs == 6 and b.run.epochs_per_phase == 2 for b in spurs)
    assert all(b.run.biois_group_duplicates and b.run.beta == 0.3 for b in spurs)
    assert all(b.run.epochs == 2 for b in raw2)


def test_new_campaigns_are_registered_in_the_runner():
    """A campaign the runner cannot name cannot be resumed after a preemption."""
    import importlib.util
    import sys

    runner_path = CAMPAIGNS.parents[1] / "scripts" / "run_campaign.py"
    spec = importlib.util.spec_from_file_location("run_campaign_for_test", runner_path)
    module = importlib.util.module_from_spec(spec)
    # Must be registered before exec_module: @dataclass resolves string
    # annotations through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    expected = {
        "y19": "wos11967_rare_classes.yaml",
        "y20a": "raw_budget_external_stage1.yaml",
        "y20": "raw_budget_external_stage2.yaml",
        "y21": "stability_seeds_external.yaml",
    }
    for short, filename in expected.items():
        assert module.CAMPAIGNS[short] == filename
        campaign = module.load_campaign(short)
        # Every shard must carry a declared budget: NaN sorts last and voids the
        # calibration gate.
        for shard in campaign.shards:
            assert shard.declared_hours == shard.declared_hours, (short, shard.key)

    assert len(module.load_campaign("y19").shards) == 5    # one per fold
    assert len(module.load_campaign("y20a").shards) == 3   # fold 0 of three corpora
    assert len(module.load_campaign("y20").shards) == 15
    assert len(module.load_campaign("y21").shards) == 15
