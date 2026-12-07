"""Registry de metodos de curriculum learning."""
from __future__ import annotations

from typing import Any

from bio_is_curriculum.curriculum.methods.biois_discrete import BIOISDiscreteCurriculum
from bio_is_curriculum.curriculum.methods.heuristic_discrete import (
    LengthDiscreteCurriculum,
    LossDiscreteCurriculum,
    LRCDiscreteCurriculum,
    TfidfDiscreteCurriculum,
    TrainingDynamicsDiscreteCurriculum,
)
from bio_is_curriculum.curriculum.methods.random_discrete import (
    RandomDiscreteCurriculum,
)
from bio_is_curriculum.curriculum.methods.random_discrete_fixed import (
    RandomDiscreteFixedCurriculum,
)
from bio_is_curriculum.curriculum.methods.self_adaptive_pmd import (
    SelfAdaptivePMDCurriculum,
)
from bio_is_curriculum.curriculum.methods.spcl_loss import SPCLLossCurriculum
from bio_is_curriculum.curriculum.methods.spcl_soft import SPCLSoftCurriculum

REGISTRY: dict[str, type] = {
    BIOISDiscreteCurriculum.METHOD_ID: BIOISDiscreteCurriculum,
    RandomDiscreteCurriculum.METHOD_ID: RandomDiscreteCurriculum,
    RandomDiscreteFixedCurriculum.METHOD_ID: RandomDiscreteFixedCurriculum,
    LengthDiscreteCurriculum.METHOD_ID: LengthDiscreteCurriculum,
    LossDiscreteCurriculum.METHOD_ID: LossDiscreteCurriculum,
    TfidfDiscreteCurriculum.METHOD_ID: TfidfDiscreteCurriculum,
    LRCDiscreteCurriculum.METHOD_ID: LRCDiscreteCurriculum,
    TrainingDynamicsDiscreteCurriculum.METHOD_ID: TrainingDynamicsDiscreteCurriculum,
    SelfAdaptivePMDCurriculum.METHOD_ID: SelfAdaptivePMDCurriculum,
    SPCLSoftCurriculum.METHOD_ID: SPCLSoftCurriculum,
    SPCLLossCurriculum.METHOD_ID: SPCLLossCurriculum,
}

# Convenience aliases.
ALIASES: dict[str, str] = {
    "discrete": "biois_discrete",
    "biois": "biois_discrete",
    "random": "random_discrete",
    "random_fixed": "random_discrete_fixed",
    "length": "length_discrete",
    "tfidf": "tfidf_discrete",
    "lrc": "lrc_discrete",
    "td": "td_discrete",
    "self_adaptive": "self_adaptive_pmd",
    "pmd": "self_adaptive_pmd",
    "continuous": "spcl_soft",
    "spcl": "spcl_soft",
    "loss": "spcl_loss",
}


def resolve_method_id(method: str) -> str:
    """Normaliza ID ou alias para o identificador canonico."""
    key = method.strip().lower()
    if key in REGISTRY:
        return key
    if key in ALIASES:
        return ALIASES[key]
    disponiveis = sorted(REGISTRY) + sorted(ALIASES)
    raise ValueError(
        f"Metodo de curriculum {method!r} nao encontrado. "
        f"Disponiveis: {disponiveis}"
    )


def get_curriculum_method(method: str) -> type:
    """Retorna a classe do metodo de curriculum."""
    return REGISTRY[resolve_method_id(method)]


def build_curriculum_kwargs(method: str, args) -> dict[str, Any]:
    """Monta kwargs do construtor a partir dos argumentos CLI."""
    method_id = resolve_method_id(method)
    common = {
        "beta": args.curriculum_beta,
        "hard_slice_quantile": args.hard_slice_quantile,
        "random_state": args.random_state,
    }
    if method_id in {
        "biois_discrete",
        "random_discrete",
        "random_discrete_fixed",
        "length_discrete",
        "loss_discrete",
        "tfidf_discrete",
        "lrc_discrete",
        "td_discrete",
    }:
        q_low, q_mid, q_high = args.curriculum_q
        kwargs = {
            **common,
            "q_low": q_low,
            "q_mid": q_mid,
            "q_high": q_high,
            "phase_max_lengths": getattr(
                args, "curriculum_phase_max_lengths", (96, 160, 256)
            ),
        }
        if method_id == "td_discrete":
            kwargs["td_probe_epochs"] = getattr(args, "td_probe_epochs", 2)
            kwargs["td_metric"] = getattr(args, "td_metric", "confidence")
        # The random-phase controls reuse BIOIS signals for coverage ordering,
        # redundancy weights and noise downweighting.
        if method_id in {"biois_discrete", "random_discrete", "random_discrete_fixed"}:
            kwargs.update(
                {
                    "margin_weight": getattr(args, "curriculum_margin_weight", 0.6),
                    "entropy_weight": getattr(args, "curriculum_entropy_weight", 0.4),
                    "length_weight": getattr(args, "curriculum_length_weight", 0.25),
                    "noise_weight_phases": getattr(
                        args, "curriculum_noise_weight_phases", ("hard",)
                    ),
                }
            )
        return kwargs
    if method_id == "self_adaptive_pmd":
        return {
            **common,
            "prompt_suffix": getattr(
                args, "sa_prompt_suffix", " This text is [MASK]."
            ),
            "hard_fraction": getattr(args, "sa_hard_fraction", 0.6),
            "rank_exponent": getattr(args, "sa_rank_exponent", 2.0),
            "score_batch_size": getattr(args, "sa_score_batch_size", 64),
            "epochs": getattr(args, "epochs", 6),
        }
    if method_id == "spcl_soft":
        return {
            **common,
            "n_steps": args.curriculum_n_steps,
            "alpha_decay": args.curriculum_alpha_decay,
            "lambda_init": args.curriculum_soft_lambda_init,
            "lambda_growth": args.curriculum_soft_lambda_growth,
            "lambda_max": args.curriculum_soft_lambda_max,
            "min_weight": args.curriculum_soft_min_weight,
            "stability_tol": args.curriculum_soft_stability_tol,
            "saturation_patience": args.curriculum_soft_saturation_patience,
            "max_effective_steps": args.curriculum_soft_max_effective_steps,
        }
    if method_id == "spcl_loss":
        return {
            **common,
            "scheme": getattr(args, "curriculum_loss_scheme", "linear"),
            "n_steps": args.curriculum_n_steps,
            "lambda_init": args.curriculum_lambda_init,
            "lambda_mult": args.curriculum_lambda_mult,
            "lambda_step": getattr(args, "curriculum_lambda_step", 0.5),
            "lambda_max": getattr(args, "curriculum_lambda_max", None),
            "lambda2": getattr(args, "curriculum_lambda2", None),
            "prior_use_reliability": getattr(
                args, "curriculum_loss_prior_reliability", True
            ),
            "min_weight": args.curriculum_min_weight,
            "loss_recompute_every": getattr(
                args, "curriculum_loss_recompute_every", 2
            ),
        }
    raise ValueError(f"Metodo sem factory de kwargs: {method_id}")
