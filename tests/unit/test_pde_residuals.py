import pytest
import torch

from pinn_platform.operation.pde import (
    BurgersPDEProducer,
    PCPWPDEProducer,
    ShallowWaterPDEProducer,
    TransportPDEProducer,
    jacobian,
)
from pinn_platform.operation.producer import MSELossProducer


@pytest.fixture(params=[torch.float32, torch.float64], ids=["float32", "float64"])
def points(request):
    return torch.tensor(
        [[-0.45, 0.31], [0.11, -0.52], [0.79, 0.61]], dtype=request.param, requires_grad=True
    )


def test_constant_speed_transport_exact_solution(points, record_property):
    speed = 0.7
    t, x = points.T
    y = torch.sin(x - speed * t).unsqueeze(-1)
    residual = TransportPDEProducer(speed).pde(y, points)
    record_property("max_abs", residual.abs().max().item())
    torch.testing.assert_close(
        residual, torch.zeros_like(y), rtol=0, atol=16 * torch.finfo(y.dtype).eps
    )


@pytest.mark.parametrize("speed", [0.0, 0.7, -1.2, None])
def test_transport_nonzero_residual(points, speed):
    t, x = points.T
    u = (t.square() + x.square())[:, None]
    velocity = torch.cos(torch.pi * x) if speed is None else speed
    expected = (2 * t + velocity * 2 * x)[:, None]
    torch.testing.assert_close(TransportPDEProducer(speed).pde(u, points), expected)


def test_burgers_nonlinear_term_and_exact_solution(points, record_property):
    t, x = points.T
    y = (x / (1 + t))[:, None]
    derivatives = jacobian(y, points)
    nonlinear = y.squeeze(-1) * derivatives[:, 0, 1]
    torch.testing.assert_close(nonlinear, x / (1 + t).square())
    residual = BurgersPDEProducer().pde(y, points)
    record_property("max_abs", residual.abs().max().item())
    torch.testing.assert_close(
        residual,
        torch.zeros_like(y),
        atol=16 * torch.finfo(y.dtype).eps,
        rtol=0,
    )


def test_burgers_nonzero_residual(points):
    t, x = points.T
    y = t.square() + x
    torch.testing.assert_close(BurgersPDEProducer().pde(y[:, None], points), (2 * t + y)[:, None])


def test_shallow_water_constant_state(points):
    # Константный выход обучаемой модели, координаты в вычислении не участвуют.
    state = points.new_tensor([2.0, 0.7], requires_grad=True)
    y = state.expand(len(points), 2)
    torch.testing.assert_close(ShallowWaterPDEProducer().pde(y, points), torch.zeros_like(y))


@pytest.mark.xfail(strict=True, raises=RuntimeError, reason="jacobian requires an autograd output")
def test_detached_constant_state_has_zero_residual():
    points = torch.tensor([[0.2, 0.4]], dtype=torch.float64, requires_grad=True)
    state = points.new_tensor([[2.0, 0.7]])
    torch.testing.assert_close(
        ShallowWaterPDEProducer().pde(state, points), torch.zeros_like(state)
    )


def test_shallow_water_both_nonzero_residuals_and_mse(points, record_property):
    gravity = 9.81
    t, x = points.T
    h = 3 + 2 * t + x
    q = 1 + 3 * t + 0.5 * x
    u = q / h
    y = torch.stack((h, q), dim=-1)
    expected_jacobian = points.new_tensor([[2, 1], [3, 0.5]]).expand(len(points), 2, 2)
    torch.testing.assert_close(jacobian(y, points), expected_jacobian)
    mass = torch.full_like(h, 2.5)
    momentum = 3 + u + gravity * h - u.square()
    residual = ShallowWaterPDEProducer(gravity).pde(y, points)
    expected = torch.stack((mass, momentum), dim=-1)
    record_property("max_abs", (residual - expected).abs().max().item())
    torch.testing.assert_close(residual, expected)
    mse = MSELossProducer().run({})["loss"].value
    torch.testing.assert_close(mse(residual), (mass.square() + momentum.square()).sum() / y.numel())


def test_pcpw_nonzero_residual_of_each_component(points):
    t, x = points.T
    h = 2 + t.square() + 0.4 * x
    q = 1 + 0.3 * t + x
    values = torch.stack((h, q), dim=-1)
    residual = PCPWPDEProducer(2.0, 3.0, 4.0).pde(values, points)
    expected = torch.stack(
        (2 * t + 2 * q, 0.3 + 1.6 * h.square() + 3 * q.square() / h.square()), dim=-1
    )
    torch.testing.assert_close(residual, expected)
