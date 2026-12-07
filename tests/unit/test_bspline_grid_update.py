import numpy as np
import pytest
import torch
from scipy.interpolate import BSpline

from verification.bspline_reference import shifted_knots
from verification.grid_transfer_cases import (
    DEGREE,
    INTERVALS,
    control_points,
    make_spline_layer,
    update_batches,
)


@pytest.mark.parametrize(
    "distribution", ["uniform", "nonuniform", "repeated", "concentrated", "two_values"]
)
@torch.no_grad()
def test_update_grid_follows_each_input_and_preserves_affine_spline(distribution):
    layer = make_spline_layer(inputs=2, outputs=3)
    original_grid = layer.get_buffer("_grid").clone()
    parameter = layer.coefficient_parameter
    observations = update_batches()[distribution]
    points = torch.cat((observations.flip(0), 0.25 - 0.5 * observations), dim=1)
    control = control_points(-1.25, 1.25, 257)
    control = torch.cat((control, -0.25 - control.flip(0) / 2), dim=1)
    weights = torch.arange(1, 7, dtype=control.dtype).reshape(3, 2) / 2
    expected = (0.75 + 0.4 * control) @ weights.T
    expected_jacobian = (0.4 * weights).expand(len(control), -1, -1)
    torch.testing.assert_close(layer(control), expected, rtol=0, atol=2e-13)

    assert layer.update_grid(points, debug=False)
    assert layer.last_grid_update_status == "accepted"
    grid = layer.get_buffer("_grid")
    assert grid.shape == original_grid.shape == (INTERVALS + 1, 2)
    assert grid.dtype == points.dtype
    assert not torch.equal(grid, original_grid)
    assert torch.isfinite(grid).all()
    assert (grid.diff(dim=0) > 0).all()

    # Независимый расчёт по порядковым статистикам и границам каждого признака.
    ordered = np.sort(points.numpy(), axis=0)
    margin = (ordered[-1] - ordered[0]) / INTERVALS
    lower, upper = ordered[0] - margin, ordered[-1] + margin
    interior_indices = np.arange(1, INTERVALS) * len(ordered) // INTERVALS
    adaptive = np.vstack((lower, ordered[interior_indices], upper))
    uniform = np.linspace(lower, upper, INTERVALS + 1)
    np.testing.assert_allclose(grid.numpy(), 0.9 * adaptive + 0.1 * uniform, atol=1e-14, rtol=0)
    assert (grid[0] < points.amin(dim=0)).all()
    assert (grid[-1] > points.amax(dim=0)).all()
    if distribution == "concentrated":
        assert (grid[-1] - grid[0] < 0.03 * (original_grid[-1] - original_grid[0])).all()

    assert layer.coefficient_parameter is parameter
    assert parameter.shape == (3, 2, INTERVALS + DEGREE)
    assert torch.isfinite(parameter).all()
    values, jacobian = layer.forward_with_jacobian(control)
    assert values.shape == (len(control), 3)
    assert jacobian.shape == (len(control), 3, 2)
    assert torch.isfinite(values).all() and torch.isfinite(jacobian).all()
    torch.testing.assert_close(values, expected, rtol=0, atol=2e-11)
    torch.testing.assert_close(jacobian, expected_jacobian, rtol=0, atol=2e-11)


@pytest.mark.parametrize("distribution", ["constant", "singleton", "below_precision"])
@torch.no_grad()
def test_degenerate_input_keeps_the_grid_and_coefficients(distribution):
    layer = make_spline_layer(piecewise=True)
    control = control_points(-1.25, 1.25, 129)
    before = layer(control)
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    if distribution == "below_precision":
        left = torch.tensor(0.25, dtype=torch.float64)
        right = torch.nextafter(left, left.new_tensor(1.0))
        points = torch.stack((left, right))[:, None]
    else:
        points = update_batches()[distribution]

    assert not layer.update_grid(points, debug=False)
    assert layer.last_grid_update_status == "unchanged"
    for name, value in layer.state_dict().items():
        assert torch.equal(value, snapshot[name])
    assert torch.equal(layer(control), before)


@torch.no_grad()
def test_degenerate_feature_does_not_block_other_features():
    layer = make_spline_layer(inputs=2)
    grid = layer.get_buffer("_grid")
    previous = grid.clone()
    batches = update_batches()
    points = torch.cat((batches["constant"], batches["nonuniform"]), dim=1)
    assert layer.update_grid(points, debug=False)
    assert torch.equal(grid[:, 0], previous[:, 0])
    assert not torch.equal(grid[:, 1], previous[:, 1])
    assert torch.isfinite(grid).all() and (grid.diff(dim=0) > 0).all()
    assert torch.isfinite(layer(points)).all()


@pytest.mark.parametrize(
    ("points", "message"),
    [
        pytest.param(torch.empty((0, 1)), "empty batch", id="empty"),
        pytest.param(torch.zeros((4, 2)), "input with shape", id="wrong-width"),
        pytest.param(torch.tensor([[0.0], [float("nan")]]), "non-finite", id="nan"),
        pytest.param(torch.tensor([[0.0], [float("inf")]]), "non-finite", id="inf"),
    ],
)
def test_invalid_input_fails_without_mutating_the_layer(points, message):
    layer = make_spline_layer()
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    with pytest.raises(ValueError, match=message):
        layer.update_grid(points.to(torch.float64), debug=False)
    assert layer.last_grid_update_status == "never"
    for name, value in layer.state_dict().items():
        assert torch.equal(value, snapshot[name])


@torch.no_grad()
def test_transfer_is_approximate_when_a_polynomial_breakpoint_moves():
    layer = make_spline_layer(piecewise=True)
    original_grid = layer.get_buffer("_grid")[:, 0].numpy().copy()
    original_spline = BSpline(
        shifted_knots(original_grid, DEGREE),
        layer.coefficient_parameter[0, 0].numpy().copy(),
        DEGREE,
    )
    observations = update_batches()["uniform"]
    control = control_points(-1.0, 1.0, 1024)
    before = layer(control)
    np.testing.assert_allclose(before[:, 0].numpy(), original_spline(control[:, 0]), atol=2e-14)

    assert layer.update_grid(observations, debug=False)
    assert layer.last_grid_update_status == "accepted"
    grid = layer.get_buffer("_grid")[:, 0].numpy()
    # Ноль был узлом со скачком третьей производной. Теперь он лежит внутри
    # одного полиномиального интервала, где такого скачка быть не может.
    assert 0.0 in original_grid and grid[0] < 0.0 < grid[-1]
    assert not np.isclose(grid, 0, rtol=0, atol=1e-12).any()
    left, right = original_spline([-1e-9, 1e-9], nu=3)
    assert abs(left - right) > 1

    error = layer(control) - before
    assert torch.isfinite(error).all()
    assert 1e-6 < error.abs().max() < 2e-3
    assert torch.linalg.vector_norm(error) / torch.linalg.vector_norm(before) < 1e-3


@torch.no_grad()
def test_rejected_update_keeps_the_active_spline_and_is_cached():
    layer = make_spline_layer(piecewise=True, grid_update_max_relative_error=1e-10)
    control = control_points(-1.25, 1.25, 129)
    before, jacobian_before = layer.forward_with_jacobian(control)
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    for status in ("rejected", "rejected_cached"):
        assert not layer.update_grid(update_batches()["uniform"], debug=False)
        assert layer.last_grid_update_status == status
        for name, value in layer.state_dict().items():
            assert torch.equal(value, snapshot[name])
        after, jacobian_after = layer.forward_with_jacobian(control)
        assert torch.equal(after, before)
        assert torch.equal(jacobian_after, jacobian_before)
