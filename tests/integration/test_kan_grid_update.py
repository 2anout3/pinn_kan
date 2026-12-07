import math

import torch

from pinn_networks.kan.model import KANModel
from pinn_platform.operation.condition import FuncCondition
from pinn_platform.operation.train import AdamModelTrainer
from verification.grid_transfer_cases import control_points, make_spline_layer, update_batches


def test_adam_updates_at_scheduled_step_and_resets_transferred_state():
    layer = make_spline_layer()
    model = KANModel(layer, gridUpdateEvery=2, gridUpdateUntil=2, gridPointsCount=96)
    # Adam рассчитывает моменты при lr=0, а прогноз меняется только из-за переноса сетки.
    trainer = AdamModelTrainer(epochs=1, lr=0, logInterval=0)
    optimizer = trainer.createOptimizer(model)
    coefficient = layer.coefficient_parameter
    other_parameters = [
        parameter for parameter in model.parameters() if parameter is not coefficient
    ]
    points = update_batches()["nonuniform"]
    condition = FuncCondition(lambda network: network(points).square().mean())
    control = control_points(-1.25, 1.25, 257)
    grid = layer.get_buffer("_grid")
    original_grid = grid.clone()
    before, jacobian_before = model.valueAndJacobian(control)

    assert all(math.isfinite(loss) for loss in trainer.train(model, optimizer, condition))
    assert model.optimStep == 1
    assert torch.equal(grid, original_grid)
    assert coefficient in optimizer.state

    assert all(math.isfinite(loss) for loss in trainer.train(model, optimizer, condition))
    assert model.optimStep == 2
    assert model.lastGridUpdateMetrics["status"] == "accepted"
    assert not torch.equal(grid, original_grid)
    assert torch.isfinite(grid).all() and (grid.diff(dim=0) > 0).all()
    assert coefficient not in optimizer.state
    assert all(optimizer.state[parameter]["step"] == 2 for parameter in other_parameters)
    updated_grid = grid.clone()

    assert all(math.isfinite(loss) for loss in trainer.train(model, optimizer, condition))
    assert model.optimStep == 3
    assert torch.equal(grid, updated_grid)
    assert optimizer.state[coefficient]["step"] == 1
    after, jacobian_after = model.valueAndJacobian(control)
    torch.testing.assert_close(after, before, rtol=0, atol=2e-11)
    torch.testing.assert_close(jacobian_after, jacobian_before, rtol=0, atol=2e-11)


@torch.no_grad()
def test_model_rejection_restores_each_layer_and_its_jacobian():
    model = KANModel(
        make_spline_layer(piecewise=True),
        make_spline_layer(),
        gridMaxRelativeError=0.1,
        gridMaxPointwiseError=0.1,
        gridMaxJacobianRelativeError=1e-10,
        gridMaxJacobianPointwiseError=1e-10,
    )
    control = control_points(-1.25, 1.25, 257)
    before, jacobian_before = model.valueAndJacobian(control)
    snapshot = {name: value.clone() for name, value in model.state_dict().items()}

    updated, statuses = model.updateGridDetailed(update_batches()["uniform"])
    assert updated == ()
    assert statuses == ("model_rejected", "model_rejected")
    assert model.lastGridUpdateMetrics["status"] == "model_rejected"
    assert model.lastGridUpdateMetrics["relativeL2"] < 0.1
    assert model.lastGridUpdateMetrics["relativeMax"] < 0.1
    assert model.lastGridUpdateMetrics["jacobianRelativeL2"] > 1e-10
    for name, value in model.state_dict().items():
        assert torch.equal(value, snapshot[name])
    after, jacobian_after = model.valueAndJacobian(control)
    assert torch.equal(after, before)
    assert torch.equal(jacobian_after, jacobian_before)
