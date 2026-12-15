import logging
import math

import numpy as np
import pytest
import torch
from torch import nn

from experiments.pinn.reference.accuracy import AccuracyOptions, SolutionEvaluation
from experiments.pinn.reference.data import ReferenceData, quadrature
from pinn_platform.core import Artifact


class FunctionModel(nn.Module):
    def __init__(self, function, dtype=torch.float64):
        super().__init__()
        self.function = function
        self.linear = nn.Linear(2, 1, dtype=dtype)
        self.seen = []

    def forward(self, points):
        self.seen.append((len(points), self.training, torch.is_grad_enabled(), points.dtype))
        return self.function(points)


def problem(components=("u",), equation="transport", profile="sineInitial"):
    return {
        "equation": equation,
        "components": list(components),
        "profile": profile,
        "start": [0, 0],
        "end": [2, 3],
    }


def measure(model, reference, expected_problem, *, axes=None, meta=None, options=None):
    inputs = {
        "model": Artifact(model, {}),
        "reference": Artifact(
            reference, {"problem": expected_problem, "representation": "point"} | (meta or {})
        ),
    }
    if axes is not None:
        inputs["control"] = Artifact(axes, {})
    return SolutionEvaluation(expected_problem, "model", options).run(inputs)["accuracy"].value


def test_six_metrics_against_hand_calculation():
    result = measure(
        FunctionModel(lambda p: torch.full_like(p[:, 1:], 2)),
        lambda p: p[:, 1:],
        problem(),
        axes=([0], [1, 2, 3]),
    )
    assert result["metrics"]["u"] == pytest.approx(
        {
            "mae": 2 / 3,
            "mse": 2 / 3,
            "rmse": math.sqrt(2 / 3),
            "relative_l1": 1 / 3,
            "relative_l2": math.sqrt(1 / 7),
            "max_abs_error": 1,
        }
    )
    assert "arrays" not in result


@pytest.mark.parametrize("scale", [1.0, 1.1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_match_scaling_batches_and_model_mode(scale, dtype):
    outputs = []
    for batch in (None, 2, 3):
        model = FunctionModel(lambda p: scale * p[:, 1:], dtype)
        model.train()
        model.linear.eval()
        state = {key: value.clone() for key, value in model.state_dict().items()}
        record = measure(
            model,
            lambda p: p[:, 1:],
            problem(),
            axes=([0], [0.25, 0.5, 1, 2]),
            options=AccuracyOptions(batch_size=batch, save_predictions=True),
        )
        assert [call[0] for call in model.seen] == {None: [4], 2: [2, 2], 3: [3, 1]}[batch]
        assert all(call[1:] == (False, False, dtype) for call in model.seen)
        assert model.training and not model.linear.training
        assert all(torch.equal(state[key], value) for key, value in model.state_dict().items())
        outputs.append(record["metrics"]["u"])
        for relative in ("relative_l1", "relative_l2"):
            assert outputs[-1][relative] == pytest.approx(scale - 1, abs=2e-7)
        if scale == 1.0:
            assert outputs[-1] == dict.fromkeys(outputs[-1], 0)
    assert outputs[1] == pytest.approx(outputs[0], abs=1e-15)
    assert outputs[2] == pytest.approx(outputs[0], abs=1e-15)


def test_temporal_and_interval_results_are_aggregated_from_residuals():
    result = measure(
        FunctionModel(lambda p: 1 + 2 * p[:, :1]),
        lambda p: 1 + p[:, :1],
        problem(),
        axes=([0, 1, 2], [1, 3]),
        meta={"breaking_time": 1},
        options=AccuracyOptions(
            metrics=("relative_l2", "max_abs_error"),
            intervals={"first_two": [0, 1], "outside": [3, 4]},
        ),
    )
    assert result["metrics"]["u"]["relative_l2"] == pytest.approx(math.sqrt(5 / 14))
    temporal = result["temporal_metrics"]
    assert [row["u"]["relative_l2"] for row in temporal["metrics"]] == pytest.approx(
        [0, 0.5, 2 / 3]
    )
    assert temporal["final"]["u"]["relative_l2"] == pytest.approx(2 / 3)
    assert temporal["maximum"]["u"]["relative_l2"] == pytest.approx({"value": 2 / 3, "time": 2})
    intervals = result["interval_metrics"]
    assert intervals["before_breaking"]["metrics"]["u"]["relative_l2"] == 0
    assert intervals["after_breaking"]["metrics"]["u"]["relative_l2"] == pytest.approx(2 / 3)
    assert intervals["first_two"]["metrics"]["u"]["relative_l2"] == pytest.approx(1 / math.sqrt(5))
    assert intervals["outside"] == {"samples": 0, "metrics": None}


def test_initial_discontinuity_has_no_before_breaking_interval():
    result = measure(
        FunctionModel(lambda p: p[:, 1:]),
        lambda p: p[:, 1:],
        problem(profile="stepInitial"),
        axes=([0, 1], [1]),
        meta={"breaking_time": 0},
        options=AccuracyOptions(temporal=False),
    )
    assert result["temporal_metrics"] is None
    assert set(result["interval_metrics"]) == {"after_breaking"}


def test_components_are_independent_and_reordered():
    expected = problem(("h", "q"), "shallow_water")
    result = measure(
        FunctionModel(lambda p: torch.column_stack((2 * p[:, 1], 2 + p[:, 1]))),
        lambda p: np.column_stack((2 + p[:, 1], p[:, 1])),
        expected,
        axes=([0], [1, 2]),
        options=AccuracyOptions(model_components=("q", "h")),
    )
    assert all(value == 0 for value in result["metrics"]["h"].values())
    assert result["metrics"]["q"]["relative_l2"] == 1
    assert result["metrics"]["q"]["max_abs_error"] == 2


def test_discharge_to_velocity_requires_positive_depth():
    expected = problem(("h", "v"), "shallow_water")
    options = AccuracyOptions(model_components=("h", "q"))

    def reference(points):
        return np.column_stack((1 + points[:, 1], points[:, 1]))

    model = FunctionModel(lambda p: torch.column_stack((1 + p[:, 1], (1 + p[:, 1]) * p[:, 1])))
    result = measure(model, reference, expected, axes=([0], [0, 1, 2]), options=options)
    assert result["metrics"]["v"]["max_abs_error"] == 0
    bad_model = FunctionModel(lambda p: p.new_tensor([0, 1]).expand(len(p), -1))
    with pytest.raises(ValueError, match="positive predicted depth"):
        measure(bad_model, reference, expected, axes=([0], [1]), options=options)


@pytest.mark.parametrize(("power", "means"), [(0, [1, 1]), (1, [0.5, 2]), (2, [1 / 3, 13 / 3])])
def test_cell_quadrature_on_nonuniform_grid(power, means):
    expected = problem()
    data = ReferenceData(
        np.array([0, 1]),
        np.array([0.5, 2.0]),
        np.tile(means, (2, 1))[..., None],
        {"problem": expected, "representation": "cell_average"},
        {},
        x_edges=np.array([0, 1, 3]),
    )
    model = FunctionModel(lambda p: p[:, 1:] ** power)
    result = measure(
        model,
        data,
        expected,
        options=AccuracyOptions(batch_size=1, quadrature_order=2, save_errors=True),
    )
    assert max(call[0] for call in model.seen) == 1
    assert result["metrics"]["u"]["max_abs_error"] < 2e-15
    assert "predictions" not in result["arrays"]
    np.testing.assert_allclose(result["arrays"]["x_edges"], [0, 1, 3])


def test_cell_conversion_precedes_averaging():
    expected = problem(("h", "q"), "shallow_water")
    data = ReferenceData(
        np.array([0.0]),
        np.array([0.5]),
        np.array([[[1.5, 5 / 6]]]),
        {"problem": expected, "representation": "cell_average"},
        {},
        x_edges=np.array([0, 1]),
    )
    model = FunctionModel(lambda p: torch.column_stack((1 + p[:, 1], p[:, 1])))
    result = measure(
        model,
        data,
        expected,
        options=AccuracyOptions(model_components=("h", "v"), quadrature_order=2),
    )
    assert result["metrics"]["q"]["max_abs_error"] < 3e-16


@pytest.mark.parametrize("norm", [0, 1e-18])
def test_undefined_relative_metrics_keep_absolute_errors(norm):
    result = measure(
        FunctionModel(lambda p: torch.ones_like(p[:, :1])),
        lambda p: np.full((len(p), 1), norm),
        problem(),
        axes=([0], [1, 2]),
    )
    value = result["metrics"]["u"]
    assert value["max_abs_error"] == 1
    assert value["relative_l1"] is None and value["relative_l2"] is None
    assert set(value["undefined"]) == {"relative_l1", "relative_l2"}
    assert result["temporal_metrics"]["maximum"]["u"]["relative_l2"] is None


@pytest.mark.parametrize(
    ("estimate", "status"),
    [
        (None, "unavailable"),
        ({"observed_relative_l2": [0.04]}, "incomparable"),
        (
            {
                "overall": {
                    "metric": "relative_l2",
                    "normalization": "equal_samples",
                    "scope": "all_samples",
                    "representation": "point",
                    "components": {"u": 0.04},
                }
            },
            "available",
        ),
    ],
)
def test_reference_accuracy_only_compares_consistent_norms(estimate, status, caplog):
    model = FunctionModel(lambda p: 1.2 * p[:, 1:])
    with caplog.at_level(logging.WARNING):
        result = measure(
            model,
            lambda p: p[:, 1:],
            problem(),
            axes=([0], [1, 2]),
            meta={"error_estimate": estimate},
        )
    actual = result["reference_accuracy"]
    assert actual["status"] == status
    if status == "available":
        assert actual["components"]["u"]["ratio"] == pytest.approx(0.2)
        assert not actual["components"]["u"]["adequate"]
        assert "reference error exceeds" in caplog.text


@pytest.mark.parametrize("x", [[], [0, 4], [1, 0], [0, math.nan], [0, math.inf]])
def test_invalid_control_coordinates(x):
    with pytest.raises(ValueError, match="control coordinates"):
        measure(FunctionModel(lambda p: p[:, 1:]), lambda p: p[:, 1:], problem(), axes=([0], x))


def test_stored_reference_rejects_different_coordinates_and_problem():
    expected = problem()
    data = ReferenceData(
        np.array([0]),
        np.array([1, 2]),
        np.array([[[1], [2]]]),
        {"problem": expected, "representation": "point"},
        {},
    )
    model = FunctionModel(lambda p: p[:, 1:])
    assert measure(model, data, expected)["metrics"]["u"]["rmse"] == 0
    with pytest.raises(ValueError, match="do not match"):
        measure(model, data, expected, axes=([0], [1, 3]))
    with pytest.raises(ValueError, match="different physical"):
        measure(model, data, problem(equation="burgers"))


@pytest.mark.parametrize(
    ("bad_output", "message"),
    [
        (lambda p: np.zeros((len(p), 2)), "matching"),
        (lambda p: np.full((len(p), 1), np.nan), "finite"),
        (lambda p: np.full((len(p), 1), np.inf), "finite"),
    ],
)
def test_invalid_reference_output_restores_training_mode(bad_output, message):
    model = FunctionModel(lambda p: p[:, 1:]).train()
    with pytest.raises(ValueError, match=message):
        measure(model, bad_output, problem(), axes=([0], [1]))
    assert model.training


def test_invalid_quadrature_order_and_weights(monkeypatch):
    with pytest.raises(ValueError, match="positive integer"):
        quadrature([0, 1], 0)
    monkeypatch.setattr(
        np.polynomial.legendre, "leggauss", lambda order: (np.array([0.0]), np.array([-2.0]))
    )
    with pytest.raises(ValueError, match="nodes or weights"):
        quadrature([0, 1], 1)
