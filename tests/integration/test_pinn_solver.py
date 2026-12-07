import math

import pytest

from verification.models import ARCHITECTURES, DTYPES
from verification.pinn_transport import transport_case


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_hydra_transport_executes_both_optimizers_and_reloads(tmp_path, architecture, dtype):
    row = transport_case(architecture, dtype, tmp_path, epochs=30, iterations=12)
    assert row["train_shapes"] == {"initial": [19, 2], "boundary": [12, 2, 2], "pde": [160, 2]}
    assert row["state_equal"] and row["reload_max_abs"] == 0
    assert len(row["history"]["adam"]) == 30
    assert len(row["history"]["lbfgs"]) > 1
    assert all(math.isfinite(loss) for stage in row["history"].values() for loss in stage)
    assert row["final"]["relative_l2"] < row["initial"]["relative_l2"]
