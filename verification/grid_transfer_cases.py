"""Детерминированные входы и сплайны для проверки обновления сетки."""

import numpy as np
import torch

from pinn_networks.kan.bsplines.layer import BsplineKANLayer
from verification.bspline_reference import shifted_knots

DEGREE = 3
INTERVALS = 8
CONTROL_SEED = 742


def update_batches() -> dict[str, torch.Tensor]:
    """Возвращает выборки формы (batch, 1) с разным числом различных точек."""
    u = (torch.arange(257, dtype=torch.float64) + 0.5) / 257
    batches = {
        "uniform": -0.85 + 1.8 * u,
        "nonuniform": -0.80 + 1.7 * u**3,
        "repeated": u.new_tensor([-0.79, -0.53, -0.20, 0.04, 0.21, 0.68, 0.84]).repeat(37),
        "concentrated": 0.05 * u,
        "two_values": u.new_tensor([-0.64, 0.71]).repeat(129),
        "constant": torch.full_like(u, 0.25),
        "singleton": u.new_tensor([0.25]),
    }
    return {name: points[:, None] for name, points in batches.items()}


def make_spline_layer(
    *,
    piecewise: bool = False,
    inputs: int = 1,
    outputs: int = 1,
    **layer_options,
) -> BsplineKANLayer:
    """Задаёт аффинную функцию либо добавляет к ней одну базисную функцию."""
    layer = BsplineKANLayer(inputs, outputs, INTERVALS, DEGREE, **layer_options)
    state = layer.state_dict()
    grid = state["_grid"].numpy()
    knots = np.column_stack([shifted_knots(grid[:, feature], DEGREE) for feature in range(inputs)])
    greville = np.stack(
        [knots[i + 1 : i + 1 + DEGREE].mean(axis=0) for i in range(INTERVALS + DEGREE)], axis=-1
    )
    coefficients = 0.75 + 0.4 * greville
    if piecewise:
        coefficients[:, coefficients.shape[1] // 2] += 0.04
    edge_scale = np.arange(1, outputs * inputs + 1).reshape(outputs, inputs, 1)
    state["_coef"] = state["_coef"].new_tensor(edge_scale * coefficients / inputs)
    state["_bias"].zero_()
    state["_splineScale"].fill_(1)
    layer.load_state_dict(state)
    return layer


def control_points(left: float, right: float, count: int) -> torch.Tensor:
    """Стратифицированная выборка, независимая от входов и точек подгонки."""
    fractions = (np.arange(count) + np.random.default_rng(CONTROL_SEED).random(count)) / count
    return torch.from_numpy(left + (right - left) * fractions)[:, None]
