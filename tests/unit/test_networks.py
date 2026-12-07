import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.func import functional_call

from pinn_networks.kan.bsplines.layer import BsplineKANLayer
from pinn_networks.kan.cheby import ChebyKANLayer, ChebyKANModel
from pinn_networks.kan.model import KANModel
from pinn_networks.mlp import MLP
from verification.bspline_reference import layer_reference as bspline_reference
from verification.chebyshev_reference import layer_reference as cheby_reference

INTERVALS = 4
DEGREE = 3
KAN_TYPES = ("bspline", "cheby")


def kan_layer(kind, inputs, outputs, dtype=torch.float64):
    if kind == "bspline":
        return BsplineKANLayer(inputs, outputs, INTERVALS, DEGREE, dtype=dtype)
    return ChebyKANLayer(inputs, outputs, DEGREE, dtype=dtype)


def network(kind, features):
    if kind == "mlp":
        return MLP(features[0], features[-1], hidden_sizes=features[1:-1])
    if kind == "cheby":
        return ChebyKANModel(features, degree=DEGREE)
    return KANModel(
        *(
            kan_layer(kind, inputs, outputs)
            for inputs, outputs in zip(features[:-1], features[1:], strict=True)
        )
    )


def set_coefficients(model):
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.6, 0.6, generator=generator)


def reference(points, layer):
    state = {name: tensor.numpy() for name, tensor in layer.state_dict().items()}
    if isinstance(layer, BsplineKANLayer):
        return bspline_reference(
            points, state["_grid"], DEGREE, state["_bias"], state["_coef"], state["_splineScale"]
        )[0]
    return cheby_reference(points, state["coefficients"], None)[0]


@pytest.mark.parametrize("kind", KAN_TYPES)
@pytest.mark.parametrize(("inputs", "outputs"), [(1, 1), (3, 1), (1, 3), (3, 2)])
@pytest.mark.parametrize("batch", [1, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kan_layer_matches_explicit_sums(kind, inputs, outputs, batch, dtype, record_property):
    layer = kan_layer(kind, inputs, outputs, dtype)
    set_coefficients(layer)
    x = torch.linspace(-1.8, 1.9, batch * inputs, dtype=dtype).reshape(batch, inputs)
    actual = layer(x).detach().numpy()
    expected = reference(x.numpy(), layer)
    assert actual.shape == (batch, outputs)
    tolerance = 64 * torch.finfo(dtype).eps
    record_property("max_abs", np.max(np.abs(actual - expected)))
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("kind", KAN_TYPES)
def test_multilayer_kan_matches_reference_and_split_batches(kind, record_property):
    features = (2, 3, 4, 2)
    model = network(kind, features)
    set_coefficients(model)
    x = torch.linspace(-0.91, 0.96, 14, dtype=torch.float64).reshape(7, 2)
    expected = x.numpy()
    assert len(model) == len(features) - 1
    for layer in model:
        expected = reference(expected, layer)

    with torch.no_grad():
        actual = model(x)
        split = torch.cat([model(part) for part in x.split(3)])
    assert actual.shape == (len(x), features[-1])
    record_property("max_abs", np.max(np.abs(actual.numpy() - expected)))
    record_property("split_max_abs", (actual - split).abs().max().item())
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, split, atol=1e-12, rtol=1e-12)


def test_mlp_forward_with_known_weights(record_property):
    model = MLP(2, 2, hidden_sizes=(2,))
    linear = [layer for layer in model if isinstance(layer, nn.Linear)]
    first, last = linear
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[1, -1], [-0.5, 2]], dtype=torch.float64))
        first.bias.copy_(torch.tensor([0.25, -0.75], dtype=torch.float64))
        last.weight.copy_(torch.tensor([[0.3, -0.4], [0.8, 0.7]], dtype=torch.float64))
        last.bias.copy_(torch.tensor([0.2, -0.1], dtype=torch.float64))
    points = [(0.0, 0.0), (0.2, -0.4), (-0.3, 1.0)]
    expected = []
    for x, y in points:
        h1 = math.tanh(x - y + 0.25)
        h2 = math.tanh(-0.5 * x + 2 * y - 0.75)
        expected.append([0.3 * h1 - 0.4 * h2 + 0.2, 0.8 * h1 + 0.7 * h2 - 0.1])
    dtype = torch.float64
    actual = model(torch.tensor(points, dtype=dtype))
    reference_output = torch.tensor(expected, dtype=dtype)
    record_property("max_abs", (actual - reference_output).abs().max().item())
    torch.testing.assert_close(actual, reference_output, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("kind", ["mlp", *KAN_TYPES])
@pytest.mark.parametrize("features", [(1, 3, 1), (2, 3, 4, 2)])
def test_trainable_parameter_count(kind, features):
    model = network(kind, features)
    edges = sum(i * o for i, o in zip(features[:-1], features[1:], strict=True))
    if kind == "mlp":
        expected = edges + sum(features[1:])
    elif kind == "bspline":
        expected = edges * (INTERVALS + DEGREE + 2)
    else:
        expected = edges * (DEGREE + 1)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected


@pytest.mark.parametrize(
    ("kind", "features"),
    [
        ("mlp", (2, 2, 2)),
        ("bspline", (2, 2)),
        ("cheby", (2, 2)),
        ("bspline", (2, 2, 2)),
        ("cheby", (2, 2, 2)),
    ],
)
def test_network_backward_and_gradcheck(kind, features):
    model = kan_layer(kind, *features) if len(features) == 2 else network(kind, features)
    set_coefficients(model)
    x = torch.tensor([[-0.62, 0.31], [0.18, -0.53]], dtype=torch.float64, requires_grad=True)
    parameters = dict(model.named_parameters())
    model(x).square().mean().backward()
    for name, parameter in {"input": x, **parameters}.items():
        assert parameter.grad is not None, name
        assert parameter.grad.shape == parameter.shape, name
        assert torch.isfinite(parameter.grad).all(), name

    def forward(inputs, *values):
        return functional_call(model, dict(zip(parameters, values, strict=True)), (inputs,))

    copies = [tensor.detach().clone().requires_grad_() for tensor in (x, *parameters.values())]
    assert torch.autograd.gradcheck(forward, tuple(copies), eps=1e-6, atol=1e-6, rtol=1e-4)
