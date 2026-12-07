"""Orquestrador compartilhado para estrategias de curriculum learning.

Centraliza extracao de sinais BIOIS, loop de treino faseado e registro de
metricas. Subclasses implementam apenas `_build_phases(r, e)` (ou sobrescrevem
`fit` quando precisam de feedback de loss por amostra).
"""
from __future__ import annotations

import time
from abc import abstractmethod
from typing import TYPE_CHECKING, Optional

import numpy as np

from bio_is_curriculum.curriculum.base import CurriculumBase
from bio_is_curriculum.curriculum.class_balance import balance_phase_indices
from bio_is_curriculum.models.base import CurriculumModel
from bio_is_curriculum.models.logistic_regression import LogisticRegressionModel
from bio_is_curriculum.results.metrics import build_phase_metrics_row
from bio_is_curriculum.signals.biois import extract_biois_signals

if TYPE_CHECKING:
    from bio_is_curriculum.results.recorder import RunRecorder


class BIOISCurriculumBase(CurriculumBase):
    """Base comum a todos os metodos de curriculum guiados por BIOIS."""

    def __init__(
        self,
        model: Optional[CurriculumModel] = None,
        beta: float = 0.5,
        hard_slice_quantile: float = 0.8,
        random_state: int = 42,
    ):
        self.model = model
        self.beta = beta
        self.hard_slice_quantile = hard_slice_quantile
        self.random_state = random_state
        self._coverage_score: np.ndarray | None = None

    def _coverage_score_from_signals(self, r: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Maior score = amostra preferida ao injetar cobertura de classe."""
        return -np.asarray(e, dtype=np.float64)

    def _extract_signals(self, selector, y):
        """Deriva (r_i, e_i) normalizados a partir de um BIOIS ja ajustado."""
        r, e, _noise = extract_biois_signals(selector, y)
        return r, e

    @abstractmethod
    def _build_phases(self, r, e):
        """Constroi lista de fases: [{name, indices, weights}, ...]."""
        ...

    def _init_model(self) -> CurriculumModel:
        return (
            self.model
            if self.model is not None
            else LogisticRegressionModel(random_state=self.random_state)
        )

    def _run_phase_loop(
        self,
        phases: list[dict],
        X,
        y,
        *,
        X_test=None,
        y_test=None,
        X_val=None,
        y_val=None,
        X_text=None,
        X_val_text=None,
        X_test_text=None,
        recorder: Optional["RunRecorder"] = None,
    ) -> list[dict]:
        """Executa treino e avaliacao para cada fase do schedule."""
        self.model_ = self._init_model()
        has_set_phase = hasattr(self.model_, "set_phase")
        use_text = X_text is not None

        history: list[dict] = []
        trained_mask = np.zeros(len(y), dtype=bool)
        per_phase_by_class: dict[str, dict[str, int]] = {}
        t0_cl = time.perf_counter()
        metric_eval_total = 0.0

        for phase in phases:
            indices = phase["indices"]
            weights = phase["weights"]

            indices, weights, balance_stats = balance_phase_indices(
                indices,
                y,
                weights,
                score=self._coverage_score,
            )
            trained_mask[indices] = True
            phase_labels, phase_counts = np.unique(y[indices], return_counts=True)
            per_phase_by_class[str(phase["name"])] = {
                str(label): int(count)
                for label, count in zip(phase_labels, phase_counts)
            }

            if has_set_phase:
                phase_max_len = phase.get("max_length")
                if phase_max_len is not None:
                    self.model_.set_phase(phase["name"], max_length=int(phase_max_len))
                else:
                    self.model_.set_phase(phase["name"])

            if use_text:
                X_phase = [X_text[i] for i in indices]
            else:
                X_phase = X[indices]
            y_phase = y[indices]

            t0_train = time.perf_counter()
            X_phase_val = X_val_text if use_text else X_val
            self.model_.fit_stage(
                X_phase,
                y_phase,
                sample_weight=weights,
                X_val=X_phase_val,
                y_val=y_val,
            )
            train_time = time.perf_counter() - t0_train

            row = {
                "phase": phase["name"],
                "n_samples": int(len(indices)),
                "n_train_samples": balance_stats["n_train_samples"],
                "n_classes_present": balance_stats["n_classes_present"],
                "n_classes_total": balance_stats["n_classes_total"],
                "n_classes_missing": balance_stats["n_classes_missing"],
                "n_rare_classes_pinned": balance_stats["n_rare_classes_pinned"],
                "n_iter": self.model_.n_iter,
                "train_time_s": float(train_time),
                "pred_time_s": float("nan"),
                "micro_f1": float("nan"),
                "macro_f1": float("nan"),
                "f1_weighted": float("nan"),
                "accuracy": float("nan"),
                "hard_slice_quantile": float(self.hard_slice_quantile),
                "hard_slice_macro_f1": float("nan"),
                "avg_seq_len": float("nan"),
                "compute_proxy": float("nan"),
                "best_val_macro_f1": float("nan"),
                "best_val_epoch": float("nan"),
                "steps_to_best_val": float("nan"),
                "phase_max_length": float("nan"),
            }

            if X_test is not None and y_test is not None:
                X_eval = X_test_text if use_text else X_test

                t0_pred = time.perf_counter()
                proba = self.model_.predict_proba(X_eval)
                preds = np.argmax(proba, axis=1)
                pred_time = time.perf_counter() - t0_pred
                metric_eval_total += float(pred_time)

                training_stats = {}
                if hasattr(self.model_, "get_training_stats"):
                    training_stats = self.model_.get_training_stats()
                row = build_phase_metrics_row(
                    phase=phase["name"],
                    y_true=y_test,
                    y_pred=preds,
                    proba=proba,
                    n_iter=self.model_.n_iter,
                    train_time_s=train_time,
                    pred_time_s=pred_time,
                    hard_slice_quantile=self.hard_slice_quantile,
                    training_stats=training_stats,
                    balance_stats=balance_stats,
                    n_train_instances=len(indices),
                )

            history.append(row)
            if recorder is not None:
                recorder.log_phase(row)

        cl_total = time.perf_counter() - t0_cl
        if recorder is not None:
            selected_labels, selected_counts = np.unique(y, return_counts=True)
            recorder.save_phase_membership(
                total_train_instances=len(y),
                selected_by_class={
                    str(label): int(count)
                    for label, count in zip(selected_labels, selected_counts)
                },
                per_phase_by_class=per_phase_by_class,
                never_trained_by_class={
                    str(label): int(np.count_nonzero((y == label) & ~trained_mask))
                    for label in selected_labels
                },
            )
            recorder.log_timing("model_train_time_s", cl_total)
            recorder.log_timing("metric_eval_time_s", metric_eval_total)

        return history

    def fit(
        self,
        selector,
        X,
        y,
        X_test=None,
        y_test=None,
        X_val=None,
        y_val=None,
        X_text=None,
        X_val_text=None,
        X_test_text=None,
        recorder: Optional["RunRecorder"] = None,
    ):
        """Executa o curriculum: sinais -> schedule -> treino faseado."""
        t0_signals = time.perf_counter()
        r, e = self._extract_signals(selector, y)
        self._coverage_score = self._coverage_score_from_signals(r, e)
        signal_time = time.perf_counter() - t0_signals

        t0_phases = time.perf_counter()
        self.phases_ = self._build_phases(r, e)
        phases_time = time.perf_counter() - t0_phases

        if recorder is not None:
            recorder.log_timing("cl_signal_extract", signal_time)
            recorder.log_timing("cl_phase_build", phases_time)

        self.history_ = self._run_phase_loop(
            self.phases_,
            X,
            y,
            X_test=X_test,
            y_test=y_test,
            X_val=X_val,
            y_val=y_val,
            X_text=X_text,
            X_val_text=X_val_text,
            X_test_text=X_test_text,
            recorder=recorder,
        )
        return self
