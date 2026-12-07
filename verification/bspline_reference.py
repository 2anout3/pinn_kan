"""Независимый эталон B-сплайнов на основе SciPy."""

import numpy as np
from scipy.interpolate import BSpline


def shifted_knots(nodes: np.ndarray, degree: int) -> np.ndarray:
    """Дополняет основную сетку на средний шаг с каждой стороны."""
    nodes = np.asarray(nodes, dtype=np.float64)
    step = (nodes[-1] - nodes[0]) / (len(nodes) - 1)
    return np.concatenate(
        (
            nodes[0] - step * np.arange(degree, 0, -1),
            nodes,
            nodes[-1] + step * np.arange(1, degree + 1),
        )
    )


def basis_reference(knots: np.ndarray, degree: int) -> BSpline:
    """Создаёт эталон для всех функций базиса одновременно."""
    basis_size = len(knots) - degree - 1
    return BSpline(knots, np.eye(basis_size), degree, extrapolate=False)


def evaluate_with_linear_extension(
    spline: BSpline, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает значение и первую производную с продолжением по касательной."""
    points = np.asarray(points, dtype=np.float64)
    left, right = spline.t[spline.k], spline.t[-spline.k - 1]
    boundary_points = np.clip(points, left, right)
    values = spline(boundary_points)
    derivative = spline(boundary_points, nu=1) if spline.k else np.zeros_like(values)
    distance = (points - boundary_points).reshape(-1, *((1,) * (values.ndim - 1)))
    return values + distance * derivative, derivative


def layer_reference(
    points: np.ndarray,
    grid: np.ndarray,
    degree: int,
    weights: np.ndarray,
    coefficients: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Суммирует вклад каждого входа и каждой базисной функции слоя с tanh."""
    points = np.asarray(points, dtype=np.float64)
    outputs, inputs, basis_size = coefficients.shape
    values = np.zeros((len(points), outputs))
    jacobian = np.zeros((len(points), outputs, inputs))
    for feature in range(inputs):
        x = points[:, feature]
        knots = shifted_knots(grid[:, feature], degree)
        basis, derivative = evaluate_with_linear_extension(basis_reference(knots, degree), x)
        activation = np.tanh(x)
        for output in range(outputs):
            spline = sum(
                coefficients[output, feature, order] * basis[:, order]
                for order in range(basis_size)
            )
            spline_derivative = sum(
                coefficients[output, feature, order] * derivative[:, order]
                for order in range(basis_size)
            )
            weight = weights[output, feature]
            scale = scales[output, feature]
            values[:, output] += weight * activation + scale * spline
            jacobian[:, output, feature] = weight * (1 - activation**2) + scale * spline_derivative
    return values, jacobian


def probe_points(nodes: np.ndarray) -> np.ndarray:
    """Возвращает узлы, ближайшие представимые точки в области и середины интервалов."""
    return np.unique(
        np.concatenate(
            (
                nodes,
                np.nextafter(nodes[:-1], nodes[1:]),
                np.nextafter(nodes[1:], nodes[:-1]),
                nodes[:-1] + np.diff(nodes) / 2,
            )
        )
    )


def basis_tolerance(dtype: np.dtype) -> float:
    """Абсолютный допуск для значений базиса степеней до 7 на проверяемых сетках."""
    # Рекурсия и вычисление полинома по схеме Горнера накапливают ошибки округления.
    # Абсолютный допуск нужен вблизи нулей на границах носителей.
    return 128 * float(np.finfo(dtype).eps)
