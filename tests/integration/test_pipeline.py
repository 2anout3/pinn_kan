import pytest
import torch

from experiments.pinn.build import ROOT, Built, place, replace
from pinn_platform.core import Artifact, Operation, Pipeline
from pinn_platform.operation.evaluator import ModelEvaluator


class RecordedOperation(Operation):
    def __init__(self, calls, label, run):
        self.calls = calls
        self.label = label
        self.calculate = run

    def run(self, inputs):
        self.calls.append(self.label)
        return self.calculate(inputs)


def test_named_outputs_cache_and_invalidation():
    pipe = Pipeline()
    built = Built({}, pipe)
    calls = []
    data = Artifact(torch.tensor([1.0, 2.0]), {"source": "raw"})
    snapshot = data.value.clone()

    def source(inputs):
        return {"value": data, "offset": Artifact(3, {})}

    def transform(inputs, factor):
        raw = inputs["raw"]
        return {"shifted": Artifact(raw.value * factor + inputs["shift"].value, raw.meta)}

    with pipe.group(ROOT / "verify"):
        root = place(pipe, "source", RecordedOperation(calls, "source", source))
        changed = place(
            pipe,
            "transform",
            RecordedOperation(calls, "transform", lambda arg: transform(arg, 2)),
            raw=(root, "value"),
            shift=(root, "offset"),
        )
        result = place(
            pipe,
            "result",
            RecordedOperation(calls, "result", lambda arg: {"out": arg["values"]}),
            values=(changed, "shifted"),
        )
        sibling = place(
            pipe,
            "sibling",
            RecordedOperation(calls, "sibling", lambda arg: {"out": arg["values"]}),
            values=(root, "value"),
        )
    built.models["registered"] = changed

    pipe.run()
    initial_calls = calls.copy()
    assert sorted(initial_calls) == ["result", "sibling", "source", "transform"]
    positions = [initial_calls.index(name) for name in ("source", "transform", "result")]
    assert positions == sorted(positions)
    assert torch.equal(result.results["out"].value, torch.tensor([5.0, 7.0]))
    original_sibling = sibling.results["out"]
    pipe.run()
    assert calls == initial_calls

    replacement = replace(
        built, changed, RecordedOperation(calls, "replacement", lambda arg: transform(arg, 4))
    )
    assert built.models["registered"] is replacement
    assert pipe.getNode(ROOT / "verify" / "transform") is replacement
    with pytest.raises(RuntimeError, match="commit"):
        pipe.run()
    pipe.commit()
    pipe.run()
    assert calls == [*initial_calls, "replacement", "result"]
    assert torch.equal(result.results["out"].value, torch.tensor([7.0, 11.0]))
    assert result.results["out"].meta == data.meta == {"source": "raw"}
    assert sibling.results["out"] is original_sibling and torch.equal(data.value, snapshot)


@pytest.mark.parametrize("batch_size", [None, 4])
def test_evaluator_restores_grid_order_and_all_outputs(batch_size):
    points = torch.arange(30.0).reshape(3, 5, 2).requires_grad_()
    expected = torch.stack(
        (points[..., 0] + points[..., 1], points[..., 0] - points[..., 1]), dim=-1
    )
    seen = []

    def predict(batch):
        seen.append(len(batch))
        return torch.stack((batch[:, 0] + batch[:, 1], batch[:, 0] - batch[:, 1]), dim=-1)

    actual = ModelEvaluator(batch_size).run(
        {"domain": Artifact(points, {"order": "t,x"}), "model": Artifact(predict, {})}
    )["values"]
    assert seen == ([15] if batch_size is None else [4, 4, 4, 3])
    assert actual.meta["order"] == "t,x" and not actual.value.requires_grad
    torch.testing.assert_close(actual.value, expected, atol=0, rtol=0)
