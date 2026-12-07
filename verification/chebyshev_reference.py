"""Эталон значений и производных полиномов Чебышёва первого рода."""

import numpy as np
from scipy.special import eval_chebyt, eval_chebyu


def basis_reference(points: np.ndarray, degree: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return eval_chebyt(np.arange(degree + 1), points[..., None])


def derivative_reference(points: np.ndarray, degree: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    orders = np.arange(1, degree + 1)
    # T'_n = n U_(n-1), включая предельные значения при z = ±1.
    derivatives = orders * eval_chebyu(orders - 1, points[..., None])
    return np.concatenate((np.zeros_like(points)[..., None], derivatives), axis=-1)


def normalize_reference(
    points: np.ndarray, boundary: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    if boundary is None:
        normalized = np.tanh(points)
        # Производная tanh через экспоненту сохраняет малые значения при насыщении.
        exponential = np.exp(-2 * np.abs(points))
        return normalized, 4 * exponential / (1 + exponential) ** 2
    low, high = np.asarray(boundary, dtype=np.float64)
    width = high - low
    return ((points - low) + (points - high)) / width, 2 / width


def layer_reference(
    points: np.ndarray, coefficients: np.ndarray, boundary: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Суммирует вклад каждого входа и каждого полинома слоя."""
    inputs, outputs, basis_size = coefficients.shape
    degree = basis_size - 1
    normalized, scale = normalize_reference(points, boundary)
    basis = basis_reference(normalized, degree)
    derivatives = derivative_reference(normalized, degree) * scale[..., None]
    values = np.zeros((*normalized.shape[:-1], outputs))
    jacobian = np.zeros((*normalized.shape[:-1], outputs, inputs))
    for feature in range(inputs):
        for output in range(outputs):
            for order in range(basis_size):
                coefficient = coefficients[feature, output, order]
                values[..., output] += coefficient * basis[..., feature, order]
                jacobian[..., output, feature] += coefficient * derivatives[..., feature, order]
    return values, jacobian


def basis_tolerance(dtype: np.dtype, degree: int) -> float:
    """Численный допуск для проверяемых степеней и входов в [-2, 2]."""
    return 8 * (degree + 1) * float(np.finfo(dtype).eps)


def derivative_absolute_tolerance(dtype: np.dtype, degree: int) -> float:
    """Учитывает усиление абсолютной погрешности при дифференцировании рекурсии."""
    return 16 * (degree + 1) ** 2 * float(np.finfo(dtype).eps)


def sample_points(kind: str, dtype: np.dtype, count: int) -> np.ndarray:
    if kind == "uniform":
        return np.linspace(-1, 1, count, dtype=dtype)
    if kind == "random":
        return np.random.default_rng(42).uniform(-1, 1, count).astype(dtype)
    if kind == "endpoints":
        ends = np.array([-1, 1], dtype=dtype)
        return np.concatenate((ends, np.nextafter(ends, 0), np.nextafter(ends, 2 * ends)))
    if kind == "outside":
        positive = np.linspace(1, 2, (count + 1) // 2, dtype=dtype)
        return np.concatenate((-positive[::-1], positive))
    raise ValueError(f"unknown Chebyshev input set {kind!r}")
