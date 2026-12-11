"""`train_seed` must reach the fine-tuned model and nothing else.

The seed-robustness campaign (y9) repeats training over a FIXED selection, so the
train/val split, the BIO-IS fit and the curriculum have to stay on
`random_state` while only the model seed moves. A dropped key would rerun the
seed-42 arm silently; a key that leaked into `random_state` would change the
selection and void the pairing. These tests pin both directions.
"""

from types import SimpleNamespace

from bio_is_curriculum.cli.args import args_to_config, build_parser
from bio_is_curriculum.cli.experiment import _build_cli_args
from bio_is_curriculum.config.loader import merge_yaml_to_experiment_config
from bio_is_curriculum.config.schema import ExperimentConfig
from bio_is_curriculum.pipeline.runner import _build_model

_RECORDER = SimpleNamespace(log_train_step=lambda *a, **k: None)


def test_default_is_none_and_the_cli_omits_the_flag():
    cfg = ExperimentConfig(dataset="reuters90")
    assert cfg.train_seed is None
    # Existing campaigns must emit byte-identical command lines.
    assert "--train-seed" not in _build_cli_args(cfg, "is_cl", 0, "x")


def test_yaml_value_reaches_the_cli():
    cfg = merge_yaml_to_experiment_config(
        {"dataset": "reuters90", "random_state": 42, "train_seed": 1042}
    )
    args = _build_cli_args(cfg, "raw", 0, "x")
    assert args[args.index("--train-seed") + 1] == "1042"
    assert args[args.index("--random-state") + 1] == "42"


def test_cli_round_trip_keeps_random_state():
    cfg = ExperimentConfig(dataset="reuters90", train_seed=2042)
    argv = _build_cli_args(cfg, "is_cl", 0, "x")[3:]  # drop `python -m <module>`
    parsed = args_to_config(build_parser().parse_args(argv))
    assert parsed.train_seed == 2042
    assert parsed.random_state == 42


def test_model_seed_follows_train_seed_and_falls_back_to_random_state():
    base = ExperimentConfig(dataset="reuters90", model="modernbert")
    assert _build_model(base, _RECORDER).random_state == 42

    seeded = ExperimentConfig(dataset="reuters90", model="modernbert", train_seed=1042)
    assert _build_model(seeded, _RECORDER).random_state == 1042
    # The split / BIO-IS / curriculum seed is untouched.
    assert seeded.random_state == 42
