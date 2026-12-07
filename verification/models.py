"""Фабрики моделей для CPU-экспериментов верификации."""

from collections.abc import Sequence

import torch
from torch import nn

from experiments.pinn import nodes

ARCHITECTURES = ("mlp", "kan_spline", "kan_cheby")
DTYPES = {"float32": torch.float32, "float64": torch.float64}
SEED = 42
DEGREE = 3
INTERVALS = 6


def make_model(
    architecture: str,
    features: Sequence[int],
    dtype: torch.dtype,
    seed: int = SEED,
) -> nn.Module:
    """Создаёт сеть штатной фабрикой эксперимента с фиксированным сидом."""
    options = {
        "features": list(features),
        "dtype": dtype,
        "device": torch.device("cpu"),
        "seed": seed,
    }
    if architecture == "mlp":
        producer = nodes.mlpModel(**options)
    elif architecture == "kan_spline":
        producer = nodes.bsplineKANModel(**options, degree=DEGREE, intervalsCount=INTERVALS)
    elif architecture == "kan_cheby":
        producer = nodes.chebyKANModel(**options, degree=DEGREE)
    else:
        raise ValueError(f"unknown architecture {architecture!r}")
    return producer.run({})["model"].value
