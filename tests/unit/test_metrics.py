import math

import pytest
import torch

from verification.metrics import errors


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_errors_on_hand_calculated_arrays(dtype):
    reference = torch.tensor([[3, -4], [0, 0]], dtype=dtype)
    prediction = torch.tensor([[0, 0], [0, 0]], dtype=dtype)
    assert errors(prediction, reference) == {"mae": 1.75, "max_abs": 4.0, "relative_l2": 1.0}
    assert errors(reference, reference) == {"mae": 0.0, "max_abs": 0.0, "relative_l2": 0.0}


@pytest.mark.parametrize(("prediction", "relative"), [([0.0, 0.0], 0.0), ([1.0, 0.0], math.inf)])
def test_relative_l2_when_reference_norm_is_zero(prediction, relative):
    assert errors(torch.tensor(prediction), torch.zeros(2))["relative_l2"] == relative


@pytest.mark.parametrize(("prediction", "reference"), [((2, 1), (2,)), ((0,), (0,))])
def test_errors_requires_equal_nonempty_shapes(prediction, reference):
    with pytest.raises(ValueError, match="same non-empty shape"):
        errors(torch.zeros(prediction), torch.zeros(reference))
