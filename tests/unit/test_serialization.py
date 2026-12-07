import math

import pytest
import torch

from experiments.pinn.nodes import chebyKANModel
from pinn_networks.kan.model import KANModel
from pinn_platform.core import Artifact
from pinn_platform.operation.checkpoint import LoadModelCheckpoint, SaveModelCheckpoint
from pinn_platform.operation.condition import FuncCondition
from pinn_platform.operation.train import AdamModelTrainer
from verification.grid_transfer_cases import control_points, make_spline_layer, update_batches
from verification.models import ARCHITECTURES, DTYPES, make_model


@torch.no_grad()
def assert_round_trip(path, original, restored, points):
    expected_output = original.eval()(points)
    state = {name: value.clone() for name, value in original.state_dict().items()}
    assert any(not torch.equal(value, state[name]) for name, value in restored.state_dict().items())
    source = Artifact(original, {"architecture": type(original).__name__})
    saved = SaveModelCheckpoint(path).run({"model": source})["model"]
    assert saved.value is original and path.is_file()
    loaded = LoadModelCheckpoint(path).run({"model": Artifact(restored, source.meta)})["model"]
    assert not loaded.value.training and loaded.meta["checkpoint"] == str(path)
    assert loaded.value.state_dict().keys() == state.keys()
    for name, value in loaded.value.state_dict().items():
        assert value.dtype == state[name].dtype
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)
    torch.testing.assert_close(loaded.value(points), expected_output, atol=0, rtol=0)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)
def test_checkpoint_recovers_weights_and_buffers(tmp_path, architecture, dtype):
    features = (2, 4, 2)
    if architecture == "kan_cheby":

        def create(seed, boundary):
            return (
                chebyKANModel(
                    features=list(features),
                    dtype=dtype,
                    device=torch.device("cpu"),
                    degree=3,
                    seed=seed,
                    inputBoundary=boundary,
                )
                .run({})["model"]
                .value
            )

        original = create(42, [[-1.0, -2.0], [1.0, 2.0]])
        restored = create(43, [[-2.0, -3.0], [2.0, 3.0]])
        assert {"_low", "_high"} <= set(dict(original[0].named_buffers()))
    else:
        original = make_model(architecture, features, dtype, seed=42)
        restored = make_model(architecture, features, dtype, seed=43)
        if architecture == "kan_spline":
            assert "_optimStep" in dict(original.named_buffers())
            assert all("_grid" in dict(layer.named_buffers()) for layer in original)
    points = torch.tensor([[-0.5, 0.4], [0.2, -0.2], [0.8, -0.6]], dtype=dtype)
    assert_round_trip(tmp_path / f"{architecture}.pt", original, restored, points)


def test_checkpoint_recovers_adapted_spline_grid_and_step(tmp_path):
    layer = make_spline_layer()
    model = KANModel(layer, gridUpdateEvery=1, gridUpdateUntil=1, gridPointsCount=96)
    fresh = KANModel(make_spline_layer(), gridUpdateEvery=1, gridUpdateUntil=1, gridPointsCount=96)
    initial_grid = layer.get_buffer("_grid").clone()
    points = update_batches()["nonuniform"]
    condition = FuncCondition(lambda network: network(points).square().mean())
    trainer = AdamModelTrainer(epochs=1, lr=0, logInterval=0)

    history = trainer.train(model, trainer.createOptimizer(model), condition)
    assert len(history) == 1 and math.isfinite(history[0])
    assert model.lastGridUpdateMetrics["status"] == "accepted"
    assert model.optimStep == 1 and fresh.optimStep == 0
    assert not torch.equal(initial_grid, layer.get_buffer("_grid"))
    assert_round_trip(tmp_path / "updated.pt", model, fresh, control_points(-1.25, 1.25, 257))
    assert fresh.optimStep == 1
    assert torch.equal(fresh[0].get_buffer("_grid"), layer.get_buffer("_grid"))
