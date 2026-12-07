import pytest
import torch

from pinn_platform.operation.pde import jacobian
from verification.derivatives_experiment import (
    FEATURES,
    analytic_cases,
    central_difference,
    central_second_difference,
    derivative_points,
    second_derivatives,
)
from verification.models import ARCHITECTURES, DTYPES, make_model


@pytest.mark.parametrize("name", ["quadratic", "trigonometric", "exponential", "product"])
@pytest.mark.parametrize("dtype", DTYPES.values())
def test_analytic_first_and_mixed_second_derivatives(name, dtype):
    points = torch.tensor([[-0.7, 0.3], [0.1, -0.5], [0.8, 0.6]], dtype=dtype, requires_grad=True)
    y, expected_first, expected_second = analytic_cases(points)[name]
    first = jacobian(y[:, None], points).squeeze(1)
    second = second_derivatives(first, points)
    tolerance = 16 * torch.finfo(dtype).eps
    torch.testing.assert_close(first, expected_first, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(second, expected_second, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize(
    ("dtype", "step", "atol", "rtol"),
    [(torch.float32, 1e-3, 5e-4, 2e-3), (torch.float64, 1e-5, 2e-7, 2e-6)],
)
def test_network_coordinate_derivatives_match_central_difference(
    architecture, dtype, step, atol, rtol
):
    model = make_model(architecture, FEATURES, dtype)
    points = derivative_points(model, dtype).requires_grad_()
    actual = jacobian(model(points), points)
    assert actual.shape == (len(points), 2, 2)
    expected = central_difference(model, points.detach(), step)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize(
    ("dtype", "step", "atol", "rtol"),
    [(torch.float32, 1e-2, 5e-3, 5e-3), (torch.float64, 1e-4, 2e-6, 2e-5)],
)
def test_network_second_derivatives_include_mixed_terms(architecture, dtype, step, atol, rtol):
    model = make_model(architecture, FEATURES, dtype)
    points = derivative_points(model, dtype).requires_grad_()
    actual = second_derivatives(jacobian(model(points), points), points)
    expected = central_second_difference(model, points.detach(), step)
    assert actual.shape == (len(points), 2, 2, 2)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_batch_jacobian_uses_the_correct_row_and_output_component(architecture):
    model = make_model(architecture, FEATURES, torch.float64)
    points = derivative_points(model, torch.float64).requires_grad_()
    actual = jacobian(model(points), points)
    # Индексы полного якобиана: строка выхода, компонента, строка входа, координата.
    full = torch.autograd.functional.jacobian(model, points)
    rows = torch.arange(len(points))
    torch.testing.assert_close(actual, full[rows, :, rows], atol=1e-12, rtol=1e-12)
    cross_rows = full.permute(0, 2, 1, 3)[~torch.eye(len(points), dtype=torch.bool)]
    assert torch.count_nonzero(cross_rows) == 0
