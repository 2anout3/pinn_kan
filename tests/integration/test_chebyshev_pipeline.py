import json

import numpy as np
import pytest
from hydra import compose, initialize_config_module

import experiments.pinn.__main__  # noqa: F401  # Регистрирует резолвер и схемы Hydra.
from experiments.pinn.build import ROOT, buildPipeline
from pinn_platform.operation.pde import jacobian
from verification.chebyshev_reference import layer_reference


@pytest.mark.parametrize(
    ("task", "outputs", "boundary"),
    [("transport", 1, [[1.25, 1.5], [3.75, 4.5]]), ("dam_break", 2, None)],
)
def test_hydra_cheby_kan_evaluation_and_pde_jacobian(task, outputs, boundary):
    degree, hidden_size = 4, 3
    with initialize_config_module(config_module="experiments.pinn.conf", version_base=None):
        cfg = compose(
            config_name=task,
            overrides=[
                "device=cpu",
                "dtype=float64",
                "~models.kan_spline",
                "~models.mlp",
                f"models.kan_cheby.features=[2,{hidden_size},{outputs}]",
                f"models.kan_cheby.degree={degree}",
                f"models.kan_cheby.inputBoundary={json.dumps(boundary)}",
                "domain.steps=[5,7]",
                "evaluator.batchSize=8",
                "schedule=[]",
                "checkpoint.load=[]",
                "checkpoint.dir=checkpoints",
                "checkpoint.save=false",
                "plotDir=null",
                "plots.slices.show=false",
            ],
        )
    built = buildPipeline(cfg)
    built.pipe.run()

    domain = built.pipe.getNode(ROOT / "data" / "domain").results["domain"].value
    evaluation = built.pipe.getNode(ROOT / "models" / "kan_cheby" / "evaluation")
    predictions = evaluation.results["values"].value
    model = built.models["kan_cheby"].results["model"].value
    first, second = model
    assert first.coefficients.shape == (2, hidden_size, degree + 1)
    assert second.coefficients.shape == (hidden_size, outputs, degree + 1)
    assert predictions.shape == (5, 7, outputs)

    points = domain.reshape(-1, 2).detach().requires_grad_()
    values = model(points)
    derivatives = jacobian(values, points)
    lower_upper = np.array(boundary) if boundary is not None else None
    hidden, first_jacobian = layer_reference(
        points.detach().numpy(), first.coefficients.detach().numpy(), lower_upper
    )
    expected, second_jacobian = layer_reference(hidden, second.coefficients.detach().numpy(), None)
    np.testing.assert_allclose(
        predictions.numpy(), expected.reshape(predictions.shape), atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(values.detach().numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        derivatives.detach().numpy(), second_jacobian @ first_jacobian, atol=1e-12, rtol=1e-12
    )
