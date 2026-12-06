from functools import partial

import numpy as np
import pytest
import torch

from pinn_networks.kan.bsplines.bsplines import MultiBSplines
from verification.bspline_reference import (
    basis_reference,
    basis_tolerance,
    evaluate_with_linear_extension,
    probe_points,
    shifted_knots,
)


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5, 7])
@pytest.mark.parametrize("node_count", [2, 5, 12])
@pytest.mark.parametrize("spacing", ["uniform", "nonuniform"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_basis_matches_scipy_and_satisfies_properties(degree, node_count, spacing, dtype):
    fractions = np.linspace(0, 1, node_count)
    if spacing == "nonuniform":
        fractions = fractions**2
    nodes = (-2 + 5 * fractions).astype(dtype)
    points = probe_points(nodes)
    knots = shifted_knots(nodes, degree)
    basis = MultiBSplines(torch.from_numpy(nodes), degree)
    values = basis.get_bvalues(torch.from_numpy(points)).numpy().T
    tolerance = basis_tolerance(dtype)

    assert basis.basis_size == node_count + degree - 1
    assert values.shape == (len(points), node_count + degree - 1)
    np.testing.assert_allclose(
        basis.nodes.numpy(), knots, atol=tolerance * np.max(np.abs(knots)), rtol=0
    )
    assert np.all(values >= -tolerance)
    np.testing.assert_allclose(values.sum(axis=1), 1, atol=tolerance, rtol=0)

    # На основном интервале возможный носитель B_i ограничен t_i и t_{i+p+1}.
    outside_support = (points[:, None] < knots[: basis.basis_size]) | (
        points[:, None] > knots[degree + 1 :]
    )
    np.testing.assert_allclose(values[outside_support], 0, atol=tolerance, rtol=0)
    assert np.all(np.count_nonzero(np.abs(values) > tolerance, axis=1) <= degree + 1)
    np.testing.assert_allclose(
        values, basis_reference(knots, degree)(points), atol=tolerance, rtol=0
    )


@pytest.mark.parametrize("degree", [0, 1, 3, 7])
def test_boundary_convention_and_linear_extension(degree):
    nodes = np.array([-2.0, -1.5, 0.25, 3.0])
    points = np.array([-3, np.nextafter(-2.0, -np.inf), -2, 3, np.nextafter(3.0, np.inf), 4])
    basis = MultiBSplines(torch.from_numpy(nodes), degree)
    x = torch.from_numpy(points)
    reference = basis_reference(shifted_knots(nodes, degree), degree)
    expected, expected_derivative = evaluate_with_linear_extension(reference, points)
    coefficients = torch.eye(basis.basis_size, dtype=x.dtype)
    values, derivatives = basis.value_and_derivative(x, coefficients)
    tolerance = basis_tolerance(nodes.dtype)

    np.testing.assert_allclose(basis.get_bvalues(x).numpy().T, expected, atol=tolerance, rtol=0)
    np.testing.assert_allclose(values.numpy().T, expected, atol=tolerance, rtol=0)
    np.testing.assert_allclose(
        derivatives.numpy().T, expected_derivative, atol=tolerance, rtol=tolerance
    )
    if degree >= 2:
        second_derivative = differentiate(partial(differentiate, basis.get_bvalues), x)
        inside = (points >= nodes[0]) & (points <= nodes[-1])
        expected_second = np.zeros_like(expected)
        expected_second[inside] = reference(points[inside], nu=2)
        np.testing.assert_allclose(
            second_derivative.numpy().T, expected_second, atol=tolerance, rtol=tolerance
        )


def differentiate(function, points):
    # Каждое значение зависит только от соответствующей координаты.
    return torch.func.jvp(function, (points,), (torch.ones_like(points),))[1]


@pytest.mark.parametrize(
    ("degree", "multiplicity"), [(0, 1), (1, 1), (3, 1), (5, 1), (3, 2), (3, 3), (3, 4)]
)
def test_one_sided_derivatives_at_knots(degree, multiplicity):
    knot = np.float64(0.125)
    main_nodes = np.concatenate(([-1.0, -0.5], np.repeat(knot, multiplicity), [0.75, 2.0]))
    knots = shifted_knots(main_nodes, degree)
    if multiplicity == 1:
        basis = MultiBSplines(torch.from_numpy(main_nodes), degree)
    else:
        # Явно подаём полный узловой вектор через nodes_completer. Для конструктора
        # сохраняем число позиций и строго возрастающую входную сетку.
        input_nodes = torch.linspace(
            main_nodes[0], main_nodes[-1], len(main_nodes), dtype=torch.float64
        )
        basis = MultiBSplines(
            input_nodes, degree, nodes_completer=lambda _nodes, _degree: torch.from_numpy(knots)
        )
    interior_knots = np.unique(main_nodes[1:-1])
    left_limit = np.nextafter(interior_knots, -np.inf)
    right_limit = np.nextafter(interior_knots, np.inf)
    points = np.stack((left_limit, interior_knots, right_limit), axis=-1)
    x = torch.from_numpy(points.ravel())
    reference = basis_reference(knots, degree)

    evaluate = basis.get_bvalues
    for order in range(degree + 1):
        actual = evaluate(x).numpy().T.reshape(len(interior_knots), 3, -1)
        expected = reference(x.numpy(), nu=order).reshape(actual.shape)
        scale = max(1.0, float(np.max(np.abs(expected))))
        tolerance = 4 * basis_tolerance(np.float64) * scale
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)
        for index, current_knot in enumerate(interior_knots):
            current_multiplicity = multiplicity if current_knot == knot else 1
            jump_order = degree - current_multiplicity + 1
            left, at, right = actual[index]
            if order < jump_order:
                np.testing.assert_allclose(left, right, atol=tolerance, rtol=0)
            elif order == jump_order:
                assert np.max(np.abs(left - right)) > tolerance
            np.testing.assert_allclose(at, right, atol=tolerance, rtol=0)
        evaluate = partial(differentiate, evaluate)


def test_main_grid_rejects_duplicate_knots():
    nodes = torch.tensor([0.0, 0.25, 0.25, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="strictly increasing"):
        MultiBSplines(nodes, degree=3)


@pytest.mark.parametrize(
    ("batch_size", "inputs", "outputs", "node_count", "degree"),
    [(0, 2, 3, 4, 1), (1, 1, 1, 2, 0), (5, 2, 3, 6, 3), (11, 4, 2, 8, 7)],
)
def test_batched_coefficients_match_scipy(batch_size, inputs, outputs, node_count, degree):
    rng = np.random.default_rng(0)
    grid = np.sort(rng.uniform(-1, 1, (node_count, inputs)), axis=0)
    points = grid[0, :, None] + (grid[-1] - grid[0])[:, None] * rng.random((inputs, batch_size))
    basis_size = node_count + degree - 1
    coefficients = rng.uniform(-1, 1, (outputs, inputs, basis_size))

    basis = MultiBSplines(torch.from_numpy(grid), degree)
    x = torch.from_numpy(points)
    coef = torch.from_numpy(coefficients)
    basis_values = basis.get_bvalues(x)
    values = basis(x, coef)
    dense_values = basis(x, coef, bvalues=basis_values)
    expected = np.empty((outputs, inputs, batch_size))
    for feature in range(inputs):
        reference = basis_reference(shifted_knots(grid[:, feature], degree), degree)
        expected[:, feature] = coefficients[:, feature] @ reference(points[feature]).T

    assert basis_values.shape == (inputs, basis_size, batch_size)
    assert values.shape == dense_values.shape == expected.shape
    tolerance = basis_tolerance(grid.dtype)
    np.testing.assert_allclose(values.numpy(), expected, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(dense_values.numpy(), expected, atol=tolerance, rtol=tolerance)
