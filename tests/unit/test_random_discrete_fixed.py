"""Tests for random phase ordering with BIOIS membership held fixed."""

from types import SimpleNamespace

import numpy as np

from bio_is_curriculum.curriculum.class_balance import per_class_low_quantile_mask
from bio_is_curriculum.curriculum.methods.random_discrete import RandomDiscreteCurriculum
from bio_is_curriculum.curriculum.methods.random_discrete_fixed import (
    RandomDiscreteFixedCurriculum,
)
from bio_is_curriculum.curriculum.methods.registry import (
    REGISTRY,
    build_curriculum_kwargs,
    resolve_method_id,
)


def _selector(y, seed=0):
    rng = np.random.default_rng(seed)
    n_classes = int(np.max(y)) + 1
    probas = rng.random((len(y), n_classes))
    probas /= probas.sum(axis=1, keepdims=True)
    pred = probas.argmax(axis=1)
    return SimpleNamespace(
        _probaEveryone=probas,
        _pred=pred,
        _y_proba_of_pred=probas[np.arange(len(y)), pred],
    )


def _signals(cur, y, seed=0):
    cur._y_build = y
    cur._texts_build = ["example words" for _ in y]
    return cur._extract_signals(_selector(y, seed), y)


def _class_sizes(mask, y):
    return {int(cls): int(mask[y == cls].sum()) for cls in np.unique(y)}


def test_random_discrete_fixed_is_registered_and_receives_biois_kwargs():
    assert REGISTRY["random_discrete_fixed"] is RandomDiscreteFixedCurriculum
    assert resolve_method_id("random_fixed") == "random_discrete_fixed"

    args = SimpleNamespace(
        curriculum_beta=0.5,
        hard_slice_quantile=0.8,
        random_state=42,
        curriculum_q=(0.3, 0.6, 0.95),
        curriculum_phase_max_lengths=(96, 160, 256),
        curriculum_margin_weight=0.6,
        curriculum_entropy_weight=0.4,
        curriculum_length_weight=0.25,
        curriculum_noise_weight_phases=("hard",),
    )
    kwargs = build_curriculum_kwargs("random_discrete_fixed", args)
    assert kwargs["q_high"] == 0.95
    assert kwargs["margin_weight"] == 0.6
    assert kwargs["noise_weight_phases"] == ("hard",)


def test_fixed_variant_preserves_biois_eligible_set_and_per_class_quotas():
    y = np.repeat(np.arange(4), [4, 6, 11, 27])
    fixed = RandomDiscreteFixedCurriculum(q_low=0.3, q_mid=0.6, q_high=0.9)
    r, e_random = _signals(fixed, y, seed=9)
    masks = fixed._phase_masks(r, e_random, y)

    biois_signal = fixed._e_biois
    assert biois_signal is not None
    expected = [
        per_class_low_quantile_mask(biois_signal, y, q)
        for q in (fixed.q_low, fixed.q_mid, fixed.q_high)
    ]
    assert np.array_equal(masks[2], expected[2])
    for actual, reference in zip(masks, expected):
        assert _class_sizes(actual, y) == _class_sizes(reference, y)

    # Classes at/below the rare pinning threshold remain fully present in every phase.
    for mask in masks:
        assert mask[y == 0].all()

    # The random phase assignment changes membership in the early phases.
    assert not np.array_equal(masks[0], expected[0])


def test_fixed_variant_is_deterministic_for_same_random_state():
    y = np.repeat(np.arange(3), 20)
    first = RandomDiscreteFixedCurriculum(
        q_low=0.3, q_mid=0.6, q_high=0.95, random_state=123
    )
    second = RandomDiscreteFixedCurriculum(
        q_low=0.3, q_mid=0.6, q_high=0.95, random_state=123
    )
    r1, e1 = _signals(first, y, seed=4)
    r2, e2 = _signals(second, y, seed=4)

    masks1 = first._phase_masks(r1, e1, y)
    masks2 = second._phase_masks(r2, e2, y)
    assert all(np.array_equal(a, b) for a, b in zip(masks1, masks2))


def test_fixed_variant_handles_plateau_without_changing_excluded_set():
    y = np.repeat(np.arange(2), 20)
    e_random = np.linspace(0.0, 1.0, len(y))

    fixed = RandomDiscreteFixedCurriculum(q_low=0.3, q_mid=0.6, q_high=0.95)
    fixed._e_biois = np.zeros(len(y))
    fixed_masks = fixed._phase_masks(np.ones(len(y)), e_random, y)

    ordinary = RandomDiscreteCurriculum(q_low=0.3, q_mid=0.6, q_high=0.95)
    ordinary_masks = ordinary._phase_masks(np.ones(len(y)), e_random, y)

    # BIOIS's tied q_high masks include each whole class; only the fixed variant
    # retains that exact eligible set when the random signal has no plateau.
    assert fixed_masks[2].all()
    assert not ordinary_masks[2].all()
    assert np.array_equal(
        fixed_masks[2],
        per_class_low_quantile_mask(np.zeros(len(y)), y, 0.95),
    )
