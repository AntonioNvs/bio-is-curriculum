"""Leak-free BIO-IS probe: the internal 5-fold CV grouped by (text, label).

The min-2/min-5 upsampling runs before the weak classifier's StratifiedKFold, so
a copy of a document can be trained on while another copy is scored. With
``biois_group_duplicates`` the folds come from StratifiedGroupKFold over
``duplicate_groups``. These tests pin (a) the grouping key, (b) that grouped OOF
never scores a row with a copy of itself in training, (c) that ``groups=None``
is the original split, and (d) that the flag survives YAML -> config -> argv ->
subprocess config (the silent-key failure mode of the campaign runner).
"""

import numpy as np
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from bio_is_curriculum.cli.args import args_to_config, build_parser
from bio_is_curriculum.cli.experiment import _build_cli_args
from bio_is_curriculum.config.loader import merge_yaml_to_experiment_config
from bio_is_curriculum.data.preprocessing import duplicate_groups
from bio_is_curriculum.selection.biois import BIOIS
from bio_is_curriculum.signals import oracle_margin
from bio_is_curriculum.signals.oracle_margin import oof_lr_probas


def _data_with_singleton_class():
    X, y = make_classification(
        n_samples=120, n_features=12, n_informative=8, n_classes=3,
        n_clusters_per_class=1, random_state=0,
    )
    # class 3 = five copies of ONE document (what min-5 makes of a 1-doc class)
    X = np.vstack([X, np.repeat(X[:1] + 3.0, 5, axis=0)])
    y = np.concatenate([y, np.full(5, 3)])
    return X, y


def test_duplicate_groups_key_is_text_and_label():
    texts = ["a", "a", "b", "a", "b"]
    y = np.array([0, 0, 0, 1, 0])
    g = duplicate_groups(y, texts=texts)
    assert g[0] == g[1]          # copy: same text, same label
    assert g[2] == g[4]          # natural same-label duplicate
    assert g[0] != g[3]          # same text, other label: flattened multi-label row
    assert g[0] != g[2]


def test_duplicate_groups_tfidf_fallback_matches_rows():
    X = sparse.csr_matrix(np.array([[0, 1.5, 0], [0, 1.5, 0], [2.0, 0, 0], [0, 1.5, 0]]))
    y = np.array([1, 1, 1, 2])
    g = duplicate_groups(y, X=X)
    assert g[0] == g[1] and g[0] != g[2] and g[0] != g[3]


def test_grouped_oof_never_scores_a_row_with_its_copy_in_training():
    X, y = _data_with_singleton_class()
    groups = duplicate_groups(y, X=X)
    leaky = oof_lr_probas(X, y, random_state=42)
    clean = oof_lr_probas(X, y, random_state=42, groups=groups)
    copies = np.flatnonzero(y == 3)
    # Ungrouped: the copies straddle folds and the LR recognises its own copy.
    assert leaky[copies, 3].min() > 0.5
    # Grouped: all five copies are held out together, so the LR never saw class 3.
    assert np.all(clean[copies, 3] == 0.0)
    assert np.allclose(clean.sum(axis=1), 1.0)


def test_groups_none_is_the_original_stratified_kfold():
    X, y = _data_with_singleton_class()
    expected = np.zeros((len(y), 4))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(X[tr], y[tr])
        expected[va] = clf.predict_proba(X[va])
    assert np.array_equal(oof_lr_probas(X, y, random_state=42), expected)


def test_biois_fit_forwards_groups_to_the_probe(monkeypatch):
    X, y = _data_with_singleton_class()
    seen = {}
    real = oracle_margin.oof_lr_probas

    def spy(X_, y_, **kw):
        seen["groups"] = kw.get("groups")
        return real(X_, y_, **kw)

    monkeypatch.setattr(oracle_margin, "oof_lr_probas", spy)
    g = duplicate_groups(y, X=X)
    BIOIS(beta=0.3, theta=0.2, random_state=42).fit(X, y, groups=g)
    assert seen["groups"] is g
    BIOIS(beta=0.3, theta=0.2, random_state=42).fit(X, y)
    assert seen["groups"] is None


def test_flag_survives_yaml_config_argv_and_subprocess_parse():
    cfg = merge_yaml_to_experiment_config({
        "dataset": "reuters90", "n_splits": 5, "model": "modernbert",
        "hf_model": "roberta-base",
        "instance_selection": {"beta": 0.3, "theta": 0.2, "group_duplicates": True},
    })
    assert cfg.biois_group_duplicates is True

    argv = _build_cli_args(cfg, "is_cl", 0, "exp")
    assert "--biois-group-duplicates" in argv
    sub = args_to_config(build_parser().parse_args(argv[3:]))
    assert sub.biois_group_duplicates is True

    # raw never fits BIO-IS: the flag is not emitted there.
    assert "--biois-group-duplicates" not in _build_cli_args(cfg, "raw", 0, "exp")

    off = merge_yaml_to_experiment_config({"dataset": "reuters90", "model": "modernbert"})
    argv_off = _build_cli_args(off, "is_cl", 0, "exp")
    assert "--biois-group-duplicates" not in argv_off
    assert args_to_config(build_parser().parse_args(argv_off[3:])).biois_group_duplicates is False
