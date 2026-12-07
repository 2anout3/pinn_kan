"""Метрики точности для верификационных экспериментов."""

import math

import torch


def errors(prediction: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Возвращает MAE, максимальную абсолютную и относительную L2-ошибки."""
    if prediction.shape != reference.shape or reference.numel() == 0:
        raise ValueError("prediction and reference must have the same non-empty shape")
    target = reference.detach().to(torch.float64)
    residual = prediction.detach().to(torch.float64) - target
    norm = torch.linalg.vector_norm(target).item()
    error_norm = torch.linalg.vector_norm(residual).item()
    relative = error_norm / norm if norm else (0.0 if error_norm == 0.0 else math.inf)
    return {
        "mae": residual.abs().mean().item(),
        "max_abs": residual.abs().max().item(),
        "relative_l2": relative,
    }
