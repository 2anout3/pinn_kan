import math

import pytest

from verification.function_approximation import approximation_case
from verification.models import ARCHITECTURES, DTYPES


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)
def test_one_dimensional_training_reduces_error(architecture, dtype):
    row = approximation_case(architecture, "x", dtype, epochs=35, iterations=12)
    assert len(row["history"]["adam"]) == 35
    assert len(row["history"]["lbfgs"]) > 1
    assert all(math.isfinite(loss) for stage in row["history"].values() for loss in stage)
    assert row["final"]["relative_l2"] < 0.5 * row["initial"]["relative_l2"]
