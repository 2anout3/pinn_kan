import numpy as np
import pytest
import torch

from pinn_networks.kan.cheby.cheby import ChebyKANLayer, chebyshev_basis
from verification.chebyshev_reference import (
    basis_reference,
    basis_tolerance,
    derivative_absolute_tolerance,
    derivative_reference,
    layer_reference,
    sample_points,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_first_five_basis_functions_match_explicit_polynomials(dtype):
    points = np.array([[-2.0, -1.0, -0.5], [0.0, 0.25, 1.0], [0.67, 1.5, 2.0]], dtype=dtype).T
    x = torch.from_numpy(points)
    assert not x.is_contiguous()
    actual = chebyshev_basis(x, 4)
    z = points.astype(np.float64)
    expected = np.stack(
        (np.ones_like(z), z, 2 * z**2 - 1, 4 * z**3 - 3 * z, 8 * z**4 - 8 * z**2 + 1),
        axis=-1,
    )
    assert actual.shape == (*x.shape, 5)
    assert actual.dtype == x.dtype
    tolerance = 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual.numpy(), expected, atol=tolerance, rtol=tolerance)


def test_chebyshev_three_term_recurrence():
    points = torch.linspace(-1.25, 1.25, 97, dtype=torch.float64)
    basis = chebyshev_basis(points, 16)
    torch.testing.assert_close(basis[:, 0], torch.ones_like(points), rtol=0, atol=0)
    torch.testing.assert_close(basis[:, 1], points, rtol=0, atol=0)
    torch.testing.assert_close(
        basis[:, 2:], 2 * points[:, None] * basis[:, 1:-1] - basis[:, :-2], rtol=0, atol=0
    )


@pytest.mark.parametrize("degree", [0, 1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("kind", ["uniform", "random", "endpoints", "outside"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_basis_and_derivatives_match_scipy(degree, kind, dtype):
    points = sample_points(kind, dtype, count=129)
    x = torch.from_numpy(points)
    basis, derivatives = torch.func.jvp(
        lambda z: chebyshev_basis(z, degree), (x,), (torch.ones_like(x),)
    )
    tolerance = basis_tolerance(dtype, degree)
    assert basis.shape == derivatives.shape == (len(points), degree + 1)
    assert torch.isfinite(basis).all() and torch.isfinite(derivatives).all()
    np.testing.assert_allclose(
        basis.numpy(), basis_reference(points, degree), atol=tolerance, rtol=tolerance
    )
    np.testing.assert_allclose(
        derivatives.numpy(),
        derivative_reference(points, degree),
        atol=derivative_absolute_tolerance(dtype, degree),
        rtol=tolerance,
    )


def test_basis_rejects_negative_degree():
    with pytest.raises(ValueError, match="non-negative"):
        chebyshev_basis(torch.tensor(0.2), -1)


@pytest.mark.parametrize("degree", [0, 1, 4])
@pytest.mark.parametrize("mode", ["affine", "tanh"])
def test_normalization_values_and_jacobian(degree, mode):
    boundary = np.array([[-2.0, 5.0], [4.0, 7.0]]) if mode == "affine" else None
    if mode == "affine":
        low, high = boundary
        points = np.array(
            [
                [-5.0, 3.0],
                np.nextafter(low, -np.inf),
                low,
                np.nextafter(low, high),
                (low + high) / 2,
                np.nextafter(high, low),
                high,
                np.nextafter(high, np.inf),
                [7.0, 9.0],
            ]
        )
    else:
        points = np.array([[-30, 30], [-3, 2], [-1, 1], [0, 0.5], [1, -1], [3, -2], [30, -30]])
    indices = 2 * (degree + 1)
    layer = ChebyKANLayer(2, indices, degree, input_boundary=boundary)
    # Каждый выход выбирает один полином одного входного признака.
    with torch.no_grad():
        layer.coefficients.copy_(
            torch.eye(indices, dtype=torch.float64).reshape(2, degree + 1, indices).transpose(1, 2)
        )

    x = torch.as_tensor(points, dtype=torch.float64)
    actual = layer(x)
    actual_jacobian = torch.vmap(torch.func.jacrev(layer))(x)
    expected, expected_jacobian = layer_reference(
        x.numpy(), layer.coefficients.detach().numpy(), boundary
    )
    assert actual.shape == (len(points), indices)
    assert actual_jacobian.shape == (len(points), indices, 2)
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        actual_jacobian.detach().numpy(), expected_jacobian, atol=1e-12, rtol=1e-12
    )
    if mode == "affine" and degree >= 1:
        linear_terms = actual.detach()[[0, 2, 4, 6, 8]][:, [1, degree + 2]]
        # Границы и середина нормализуются точно, внешние точки экстраполируются.
        expected_linear = x.new_tensor([[-2, -3], [-1, -1], [0, 0], [1, 1], [2, 3]])
        torch.testing.assert_close(linear_terms, expected_linear, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("dtype", "low", "width"), [(torch.float32, 1e8, 8), (torch.float64, 2**53, 2)]
)
def test_affine_normalization_resolves_adjacent_large_boundaries(dtype, low, width):
    boundary = torch.tensor([[low], [low + width]], dtype=dtype)
    layer = ChebyKANLayer(1, 1, 1, input_boundary=boundary, dtype=dtype)
    with torch.no_grad():
        layer.coefficients.copy_(boundary.new_tensor([[[0, 1]]]))
    actual, derivative = torch.func.jvp(layer, (boundary,), (torch.ones_like(boundary),))

    torch.testing.assert_close(actual, boundary.new_tensor([[-1], [1]]), atol=0, rtol=0)
    torch.testing.assert_close(derivative, torch.full_like(boundary, 2 / width), atol=0, rtol=0)
