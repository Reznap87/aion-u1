"""Fail-closed checks for actual, finite LoRA learning.

Importing this module requires no GPU libraries. Tensor inspection happens
only after the training dependencies have been imported by the caller.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping

from .data import TrainingDataError

METRIC_NAMES = frozenset({"loss", "train_loss", "eval_loss", "grad_norm"})


def check_training_metrics(metrics: Mapping[str, Any]) -> None:
    """Never allow NaN/Inf training, validation losses or gradient norms."""
    for key in METRIC_NAMES & metrics.keys():
        value = metrics[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise TrainingDataError(
                f"Nicht-finite Trainingsmetrik {key}={value!r}; "
                "Lauf abgebrochen, Adapter wird nicht freigegeben."
            )


def validate_adapter_statistics(stats: Mapping[str, Any]) -> None:
    """A successful LoRA run must have finite and actually changed B matrices."""
    total = stats.get("lora_b_tensors")
    updated = stats.get("lora_b_nonzero_tensors")
    nonfinite = stats.get("nonfinite_tensors")
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        raise TrainingDataError("LoRA-B-Adaptertensors fehlen.")
    if not isinstance(updated, int) or isinstance(updated, bool) or not 0 <= updated <= total:
        raise TrainingDataError("LoRA-Adapterzählung ungültig.")
    if not isinstance(nonfinite, int) or nonfinite != 0:
        raise TrainingDataError("LoRA-Adapter enthält NaN/Inf-Werte.")
    if updated == 0:
        raise TrainingDataError(
            "Sämtliche LoRA-B-Matrizen sind null: "
            "kein nachweisbares Gewichtsupdate trotz Trainingslauf."
        )


def inspect_live_lora(model: Any, torch_module: Any) -> dict[str, int]:
    """Inspect adapter weights before saving or declaring success.

    Standard LoRA initializes all B matrices to zero. A nonzero, finite B is
    direct evidence that at least one trainable model weight actually changed.
    """
    totals = {
        "lora_tensors": 0,
        "lora_b_tensors": 0,
        "lora_b_nonzero_tensors": 0,
        "nonfinite_tensors": 0,
    }
    for name, parameter in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            continue
        totals["lora_tensors"] += 1
        weight = parameter.detach()
        if not bool(torch_module.isfinite(weight).all().item()):
            totals["nonfinite_tensors"] += 1
        if "lora_B" in name:
            totals["lora_b_tensors"] += 1
            if bool(torch_module.count_nonzero(weight).item()):
                totals["lora_b_nonzero_tensors"] += 1
    validate_adapter_statistics(totals)
    return totals
