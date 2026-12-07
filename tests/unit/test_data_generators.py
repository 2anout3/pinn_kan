import pytest
import torch

from experiments.pinn.ops import DomainParts
from pinn_platform.core import Artifact
from pinn_platform.operation.converter import RandomCountDataConverter, RandomFractionDataConverter
from pinn_platform.operation.producer import DomainRectProducer
from verification.models import DTYPES


@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)
def test_uniform_grid_and_disjoint_pinn_parts(dtype):
    artifact = DomainRectProducer([0, -2], [1, 2], [3, 5], dtype, torch.device("cpu")).run({})[
        "domain"
    ]
    points = artifact.value
    assert points.dtype == dtype and points.shape == (3, 5, 2)
    times, positions = [0, 0.5, 1], [-2, -1, 0, 1, 2]
    expected = torch.tensor([[(t, x) for x in positions] for t in times], dtype=dtype)
    before = points.clone()
    parts = DomainParts().run({"domain": artifact})
    torch.testing.assert_close(points, expected, atol=0, rtol=0)
    torch.testing.assert_close(parts["initial"].value, expected[0], atol=0, rtol=0)
    torch.testing.assert_close(parts["edges"].value, expected[1:, [0, 4]], atol=0, rtol=0)
    torch.testing.assert_close(
        parts["inner"].value, expected[1:, 1:4].reshape(6, 2), atol=0, rtol=0
    )
    for name, part in parts.items():
        assert part.meta["part"] == name
    assert torch.equal(points, before)


@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)
@pytest.mark.parametrize(
    ("converter", "size", "length"),
    [
        (RandomCountDataConverter, 4, 4),
        (RandomCountDataConverter, 20, 10),
        (RandomFractionDataConverter, 0.35, 4),
        (RandomFractionDataConverter, 0.0, 0),
        (RandomFractionDataConverter, 1.0, 10),
    ],
)
def test_random_data_is_aligned_reproducible_and_within_grid(dtype, converter, size, length):
    domain = DomainRectProducer([0, -2], [1, 2], [2, 5], dtype, torch.device("cpu")).run({})[
        "domain"
    ]
    points = domain.value.reshape(-1, 2)
    values = torch.arange(10, dtype=dtype)[:, None]
    original = points.clone(), values.clone()
    data = Artifact((points, values), {"origin": "grid"})

    def sample(seed):
        result = converter(torch.Generator().manual_seed(seed), size).run({"data": data})["data"]
        assert result.meta["origin"] == "grid"
        return result.value

    sampled, selected_values = sample(42)
    repeated, repeated_values = sample(42)
    assert len(sampled) == length and sampled.unique(dim=0).shape == (length, 2)
    assert torch.equal(sampled, repeated) and torch.equal(selected_values, repeated_values)
    assert torch.equal(sampled, original[0][selected_values.flatten().long()])
    if 0 < length < len(points):
        assert not torch.equal(sampled, sample(43)[0])
    assert torch.equal(points, original[0]) and torch.equal(values, original[1])
    assert data.meta == {"origin": "grid"}


@pytest.mark.xfail(
    strict=True,
    raises=RuntimeError,
    reason="DomainRectProducer вместо ValueError выполняет bare raise при несовпадении длин",
)
def test_invalid_domain_lengths_fail_at_construction():
    with pytest.raises(ValueError):
        DomainRectProducer([0, 0], [1], [5], torch.float64, torch.device("cpu"))
