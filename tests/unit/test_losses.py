import pytest
import torch
from torch import nn

from experiments.pinn.ops import PeriodicEdgesConditionProducer, TargetConditionProducer
from pinn_platform.core import Artifact
from pinn_platform.operation.pde import TransportPDEProducer
from pinn_platform.operation.producer import (
    MSELossProducer,
    PDEConditionProducer,
    WeightedAccConditionProducer,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pinn_loss_components_and_weights(dtype):
    model = nn.Linear(2, 1, dtype=dtype)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 3.0]], dtype=dtype))
        model.bias.fill_(0.5)
    mse = MSELossProducer().run({})["loss"]
    initial = torch.tensor([[0.0, -1.0], [0.0, 0.5]], dtype=dtype)
    edges = torch.tensor([[[0.25, -1.0], [0.25, 1.0]], [[0.75, -1.0], [0.75, 1.0]]], dtype=dtype)
    inner = torch.tensor([[0.25, -0.5], [0.5, 0.2], [0.75, 0.6]], dtype=dtype)

    initial_condition = TargetConditionProducer(lambda x: torch.ones_like(x[:, :1]), "ic").run(
        {"domain": Artifact(lambda: initial, {}), "loss": mse}
    )["condition"]
    boundary_inputs = {"domain": Artifact(lambda: edges, {}), "loss": mse}
    boundary_condition = TargetConditionProducer(lambda x: torch.zeros_like(x[:, :1]), "bc").run(
        boundary_inputs
    )["condition"]
    periodic = PeriodicEdgesConditionProducer().run(boundary_inputs)["condition"]
    pde_condition = PDEConditionProducer().run(
        {
            "domain": Artifact(lambda: inner, {}),
            "loss": mse,
            "pde": TransportPDEProducer(0.5).run({})["pde"],
        }
    )["condition"]
    assert initial_condition.value(model).item() == pytest.approx((3.5**2 + 1) / 2)
    assert boundary_condition.value(model).item() == pytest.approx((4 + 16 + 1 + 25) / 4)
    assert periodic.value(model).item() == pytest.approx(36.0)
    assert pde_condition.value(model).item() == pytest.approx(3.5**2)

    combined = (
        WeightedAccConditionProducer({"initial": 2.0, "boundary": 3.0, "pde": 0.5})
        .run({"initial": initial_condition, "boundary": boundary_condition, "pde": pde_condition})[
            "condition"
        ]
        .value
    )
    total, terms = combined.evaluate(model)
    expected = {"initial": 13.25, "boundary": 34.5, "pde": 6.125}
    assert {name: value.item() for name, value in terms.items()} == pytest.approx(expected)
    assert total.item() == pytest.approx(sum(expected.values()))
    total.backward()
    # Производная по (w_t, w_x, b) суммы взвешенных MSE.
    torch.testing.assert_close(model.weight.grad, torch.tensor([[8.75, 27.75]], dtype=dtype))
    torch.testing.assert_close(model.bias.grad, torch.tensor([4.0], dtype=dtype))
    assert all(data.grad is None and not data.requires_grad for data in (initial, edges, inner))
