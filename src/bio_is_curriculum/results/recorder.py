"""Gravacao estruturada de resultados de execucao.

Cada execucao gera um `run_id` unico e salva todos os artefatos em
`results/<run_id>/`, de modo que multiplas execucoes (4 modos, N seeds)
possam ser comparadas carregando os CSVs diretamente.
"""
import csv
import json
import os
import subprocess
from datetime import datetime
from typing import Any
from uuid import uuid4

import numpy as np
from scipy import stats


class RunRecorder:
    """Grava config, metricas, historico de treino, timings e predicoes
    em `<base_dir>/<run_id>/`.

    Arquivos gerados:
    - config.json            -- hyperparametros + dataset + fold + commit git
    - timings.csv            -- colunas: name, seconds
    - phase_metrics.csv      -- colunas principais:
                                phase, n_samples, n_iter, train_time_s, pred_time_s,
                                micro_f1, macro_f1, f1_weighted, accuracy,
                                hard_slice_quantile, hard_slice_macro_f1,
                                avg_seq_len, compute_proxy,
                                best_val_macro_f1, best_val_epoch, steps_to_best_val
    - train_history.csv      -- colunas principais:
                                event, phase, epoch, step, loss, lr,
                                val_macro_f1, val_micro_f1, val_f1_weighted, val_accuracy,
                                avg_seq_len, compute_proxy
    - predictions_test.csv   -- colunas: idx, y_true, y_pred, pred_entropy
    - instance_selection.json -- metricas de selecao de instancias (IS)
    """

    PHASE_METRICS_COLS = [
        "phase", "n_samples", "n_test_samples", "n_train_instances",
        "n_train_samples", "n_classes_present", "n_classes_total",
        "n_classes_missing", "n_rare_classes_pinned",
        "n_iter",
        "train_time_s", "pred_time_s",
        "micro_f1", "macro_f1", "f1_weighted", "accuracy",
        "hard_slice_quantile", "hard_slice_macro_f1",
        "avg_seq_len", "compute_proxy",
        "best_val_macro_f1", "best_val_epoch", "steps_to_best_val",
        "phase_max_length",
    ]
    TRAIN_HISTORY_COLS = [
        "event", "phase", "epoch", "step", "loss", "lr",
        "val_macro_f1", "val_micro_f1", "val_f1_weighted", "val_accuracy",
        "avg_seq_len", "compute_proxy",
    ]
    TIMINGS_COLS = ["name", "seconds"]
    PREDICTIONS_COLS = ["idx", "y_true", "y_pred", "pred_entropy"]

    def __init__(self, base_dir: str = "results", run_id: str | None = None):
        if run_id is None:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            short = uuid4().hex[:6]
            run_id = f"{ts}-{short}"
        self.run_id = run_id
        self.run_dir = os.path.join(base_dir, run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        self._initialized_files: set[str] = set()

    def path(self, filename: str) -> str:
        """Retorna o caminho absoluto de um arquivo dentro de run_dir."""
        return os.path.join(self.run_dir, filename)

    def save_config(self, d: dict[str, Any]) -> None:
        """Salva config.json com todos os parametros da execucao."""
        config = dict(d)
        config["run_id"] = self.run_id
        config["timestamp"] = datetime.now().isoformat()
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True,
            )
            config["git_commit"] = result.stdout.strip()
        except Exception:
            config["git_commit"] = None

        with open(self.path("config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)

    def update_config(self, extra: dict[str, Any]) -> None:
        """Merge keys into config.json (e.g. is_stats after BIOIS)."""
        path = self.path("config.json")
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
        config.update(extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)

    def save_train_subsample(
        self,
        *,
        train_fraction: float,
        n_train_before: int,
        n_train_after: int,
    ) -> None:
        """Save train-fraction subsampling stats."""
        payload = {
            "train_fraction": float(train_fraction),
            "n_train_before": int(n_train_before),
            "n_train_after": int(n_train_after),
        }
        with open(self.path("train_subsample.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def log_timing(self, name: str, seconds: float) -> None:
        """Appenda uma linha a timings.csv."""
        self._append_csv("timings.csv", self.TIMINGS_COLS, {"name": name, "seconds": seconds})

    def log_phase(self, row: dict[str, Any]) -> None:
        """Appenda uma linha a phase_metrics.csv."""
        self._append_csv("phase_metrics.csv", self.PHASE_METRICS_COLS, row)

    def log_train_step(self, row: dict[str, Any]) -> None:
        """Appenda uma linha a train_history.csv."""
        self._append_csv("train_history.csv", self.TRAIN_HISTORY_COLS, row)

    def save_instance_selection(
        self,
        *,
        n_train_before: int,
        n_train_after: int,
        reduction: float,
        beta: float,
        theta: float,
        removed_by_class: dict,
        total_by_class: dict,
    ) -> None:
        """Salva metricas de instance selection em instance_selection.json."""
        payload = {
            "n_train_before": int(n_train_before),
            "n_train_after": int(n_train_after),
            "n_removed": int(n_train_before - n_train_after),
            "reduction": float(reduction),
            "beta": float(beta),
            "theta": float(theta),
            "removed_by_class": {str(k): int(v) for k, v in removed_by_class.items()},
            "total_by_class": {str(k): int(v) for k, v in total_by_class.items()},
        }
        with open(self.path("instance_selection.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_phase_membership(
        self,
        *,
        total_train_instances: int,
        selected_by_class: dict,
        per_phase_by_class: dict,
        never_trained_by_class: dict,
    ) -> None:
        """Save effective curriculum exposure counts by class."""
        def as_counts(counts: dict) -> dict[str, int]:
            return {str(k): int(v) for k, v in counts.items()}

        payload = {
            "total_train_instances": int(total_train_instances),
            "selected_by_class": as_counts(selected_by_class),
            "per_phase_by_class": {
                str(phase): as_counts(counts)
                for phase, counts in per_phase_by_class.items()
            },
            "never_trained_by_class": as_counts(never_trained_by_class),
        }
        with open(self.path("phase_membership.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        proba: np.ndarray | None = None,
        name: str = "predictions_test",
    ) -> None:
        """Escreve <name>.csv com y_true, y_pred e entropia preditiva."""
        filepath = self.path(f"{name}.csv")
        ent = (
            np.array([stats.entropy(p) for p in proba], dtype=np.float64)
            if proba is not None
            else np.full(len(y_true), float("nan"))
        )
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.PREDICTIONS_COLS)
            writer.writeheader()
            for i, (yt, yp, e) in enumerate(zip(y_true, y_pred, ent)):
                writer.writerow({"idx": i, "y_true": int(yt), "y_pred": int(yp), "pred_entropy": float(e)})

    # ------------------------------------------------------------------
    def _append_csv(self, filename: str, cols: list[str], row: dict[str, Any]) -> None:
        filepath = self.path(filename)
        write_header = filename not in self._initialized_files and not os.path.exists(filepath)
        with open(filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._initialized_files.add(filename)
