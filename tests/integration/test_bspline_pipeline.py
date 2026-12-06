import numpy as np
import pytest
from hydra import compose, initialize_config_module
from scipy.interpolate import BSpline

import experiments.pinn.__main__  # noqa: F401  # Регистрирует резолвер и схемы Hydra.
from experiments.pinn.build import ROOT, buildPipeline
from verification.bspline_reference import evaluate_with_linear_extension, shifted_knots


def reference_layer(points, layer, degree):
    state = {name: tensor.numpy() for name, tensor in layer.state_dict().items()}
    grid = state["_grid"]
    weights = state["_bias"]
    coefficient = state["_coef"]
    scale = state["_splineScale"]
    activation = np.tanh(points)
    value = activation @ weights.T
    jacobian = (1 - activation[:, None, :] ** 2) * weights
    for feature in range(points.shape[1]):
        spline = BSpline(shifted_knots(grid[:, feature], degree), coefficient[:, feature].T, degree)
        edge_value, edge_derivative = evaluate_with_linear_extension(spline, points[:, feature])
        value += edge_value * scale[:, feature]
        jacobian[:, :, feature] += edge_derivative * scale[:, feature]
    return value, jacobian


@pytest.mark.parametrize(
    ("config_name", "steps", "width", "outputs", "intervals", "degree"),
    [("burgers", (3, 5), 3, 1, 2, 1), ("shallow", (4, 7), 4, 2, 6, 7)],
)
def test_hydra_pipeline_evaluates_bspline_kan(
    config_name, steps, width, outputs, intervals, degree
):
    with initialize_config_module(config_module="experiments.pinn.conf", version_base=None):
        cfg = compose(
            config_name=config_name,
            overrides=[
                "device=cpu",
                "dtype=float64",
                "~models.mlp",
                f"models.kan_spline.features=[2,{width},{outputs}]",
                f"models.kan_spline.intervalsCount={intervals}",
                f"models.kan_spline.degree={degree}",
                "models.kan_spline.gridUpdateEvery=0",
                f"domain.steps=[{steps[0]},{steps[1]}]",
                "evaluator.batchSize=7",
                "schedule=[]",
                "checkpoint.dir=checkpoints",
                "checkpoint.save=false",
                "plotDir=null",
                "plots.slices.show=false",
            ],
        )
    built = buildPipeline(cfg)
    built.pipe.run()

    domain = built.pipe.getNode(ROOT / "data" / "domain").results["domain"].value
    evaluation = built.pipe.getNode(ROOT / "models" / "kan_spline" / "evaluation")
    predictions = evaluation.results["values"].value
    model = built.models["kan_spline"].results["model"].value
    first, second = model
    assert first.coefficient_parameter.shape == (width, 2, intervals + degree)
    assert second.coefficient_parameter.shape == (outputs, width, intervals + degree)
    assert predictions.shape == (*steps, outputs)

    points = domain.reshape(-1, 2)
    hidden, first_jacobian = reference_layer(points.numpy(), first, degree)
    expected, second_jacobian = reference_layer(hidden, second, degree)
    values, jacobian = model.valueAndJacobian(points)
    assert jacobian.shape == (len(points), outputs, 2)
    np.testing.assert_allclose(
        predictions.numpy(), expected.reshape(predictions.shape), atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(values.detach().numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        jacobian.detach().numpy(), second_jacobian @ first_jacobian, atol=1e-12, rtol=1e-12
    )
