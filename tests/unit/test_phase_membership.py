"""Effective per-class phase exposure artifact tests."""

import json

import numpy as np

from bio_is_curriculum.curriculum.methods.random_discrete_fixed import (
    RandomDiscreteFixedCurriculum,
)
from bio_is_curriculum.results.recorder import RunRecorder


class _DummyModel:
    n_iter = 1

    def set_phase(self, phase, max_length=None):
        self.phase = phase

    def fit_stage(self, X, y, *, sample_weight, X_val=None, y_val=None):
        self.last_y = np.asarray(y)


def test_phase_membership_records_effective_indices_after_balancing(tmp_path):
    y = np.repeat([0, 1], 6)
    recorder = RunRecorder(base_dir=str(tmp_path), run_id="membership")
    curriculum = RandomDiscreteFixedCurriculum(model=_DummyModel())
    curriculum._coverage_score = np.zeros(len(y))

    curriculum._run_phase_loop(
        [
            {"name": "clean", "indices": np.array([0, 1, 2]), "weights": np.ones(3)},
            {"name": "hard", "indices": np.array([6, 7, 8]), "weights": np.ones(3)},
        ],
        np.arange(len(y))[:, None],
        y,
        recorder=recorder,
    )

    with open(recorder.path("phase_membership.json"), encoding="utf-8") as f:
        payload = json.load(f)

    assert payload["total_train_instances"] == 12
    assert payload["selected_by_class"] == {"0": 6, "1": 6}
    assert payload["per_phase_by_class"] == {
        "clean": {"0": 3, "1": 1},
        "hard": {"0": 1, "1": 3},
    }
    assert payload["never_trained_by_class"] == {"0": 3, "1": 3}
