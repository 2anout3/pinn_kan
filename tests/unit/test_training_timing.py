import math
from contextlib import contextmanager

import pytest
import torch

from experiments.pinn.training_report import summarize_training
from pinn_networks.kan.bsplines.layer import BsplineKANLayer
from pinn_networks.kan.model import KANModel
from pinn_platform.core import Artifact
from pinn_platform.operation import training
from pinn_platform.operation.condition import Condition, FuncCondition
from pinn_platform.operation.train import AdamModelTrainer, LBFGSModelTrainer


class Clock:
    def __init__(self):
        self.seconds = 100.0

    def __call__(self):
        return self.seconds

    def advance(self, seconds):
        self.seconds += seconds


def test_adam_stages_accumulate_nested_grid_time(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(training, "perf_counter", clock)
    model = KANModel(
        BsplineKANLayer(1, 1, 4, 2, dtype=torch.float64),
        gridUpdateEvery=1,
        gridUpdateUntil=4,
    )
    calls = {"grid": 0, "loss": 0, "backward": 0, "step": 0}
    observe_grid = model.observeGridUpdates

    @contextmanager
    def observe_with_overhead(on_update):
        with observe_grid(on_update):
            clock.advance(1)
            yield
        clock.advance(1)

    def advance(name, seconds):
        calls[name] += 1
        clock.advance(seconds)

    def grid_update(points):
        advance("grid", 3)
        return (model[0].coefficient_parameter,) if calls["grid"] == 1 else ()

    def condition(net):
        advance("loss", 2)
        loss = net(torch.zeros(3, 1, dtype=torch.float64)).square().mean()
        loss.register_hook(lambda gradient: advance("backward", 1))
        return loss

    create_optimizer = AdamModelTrainer.createOptimizer

    def create_with_probe(trainer, net):
        clock.advance(50)
        optimizer = create_optimizer(trainer, net)
        optimizer.register_step_pre_hook(lambda *_: advance("step", 1))
        return optimizer

    monkeypatch.setattr(model, "updateGrid", grid_update)
    monkeypatch.setattr(model, "observeGridUpdates", observe_with_overhead)
    monkeypatch.setattr(AdamModelTrainer, "createOptimizer", create_with_probe)
    condition_artifact = Artifact(FuncCondition(condition), {})
    first = AdamModelTrainer(epochs=2, logInterval=0).run(
        {"model": Artifact(model, {}), "condition": condition_artifact}
    )
    clock.advance(1000)
    final = AdamModelTrainer(epochs=1, logInterval=0).run(
        {"model": first["model"], "condition": condition_artifact}
    )
    previous = first["model"].meta["training"]
    artifact = final["model"].meta["training"]
    totals = artifact["training_statistics"]
    assert previous["training_statistics"]["training_time"] == 16
    assert artifact["run_id"] == previous["run_id"]
    assert totals["training_time"] == 25
    assert totals["adam_time"] == 21
    assert totals["grid_update_time"] == 9
    assert totals["grid_update_mean_time"] == 3
    assert totals["grid_update_applied_count"] == 1
    assert totals["grid_update_count"] == calls["grid"] == 3
    assert totals["loss_evaluations"] == calls["loss"] == 3
    assert totals["backward_calls"] == calls["backward"] == 3
    assert totals["adam_steps"] == calls["step"] == 3
    assert totals["lbfgs_time"] == 0
    rows = [row for stage in artifact["stages"] for row in stage["history"]]
    assert [row["elapsed_time"] for row in rows] == [8, 15, 24]
    assert [row["loss_evaluations"] for row in rows] == [1, 2, 3]


@pytest.mark.parametrize("threshold", [None, 100.0])
def test_lbfgs_counts_real_closures_and_internal_iterations(monkeypatch, threshold):
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(4)
    calls = {"loss": 0, "backward": 0, "closure": 0, "step": 0}

    def on_backward(_):
        calls["backward"] += 1

    class TrackedLoss(Condition):
        def __call__(self, net):
            calls["loss"] += 1
            loss = (net.weight[0, 0] - 1).square()
            loss.register_hook(on_backward)
            return loss

        def evaluate(self, net):
            loss = self(net)
            return loss, {"initial": loss * 0.5, "pde": loss * 0.5}

    trainer = LBFGSModelTrainer(
        lr=10, maxIter=8, lineSearchFn="strong_wolfe", lossThreshold=threshold
    )
    optimizer = trainer.createOptimizer(model)
    original_step = optimizer.step

    def step(closure):
        calls["step"] += 1

        def tracked_closure():
            calls["closure"] += 1
            return closure()

        return original_step(tracked_closure)

    monkeypatch.setattr(trainer, "createOptimizer", lambda _: optimizer)
    monkeypatch.setattr(optimizer, "step", step)
    outputs = trainer.run({"model": Artifact(model, {}), "condition": Artifact(TrackedLoss(), {})})
    totals = outputs["model"].meta["training"]["training_statistics"]
    assert math.isfinite(totals["training_time"])
    assert totals["training_time"] >= totals["lbfgs_time"] >= 0
    assert totals["lbfgs_steps"] == calls["step"] == 1
    assert totals["closure_calls"] == calls["closure"]
    assert totals["loss_evaluations"] == calls["loss"]
    assert totals["backward_calls"] == calls["backward"]
    assert totals["lbfgs_iterations"] == optimizer.state[model.weight]["n_iter"]
    assert totals["grid_update_mean_time"] is None
    stage = outputs["history"].meta["training_stage"]
    rows = stage["history"]
    if threshold is None:
        assert calls["closure"] > totals["lbfgs_iterations"] > 0
    else:
        assert totals["lbfgs_iterations"] == 0 and calls["closure"] == 1
        assert stage["stop_reason"] == "loss_threshold"
    assert [row["loss"] for row in rows] == outputs["history"].value
    assert all(sum(row["components"].values()) == row["loss"] for row in rows)
    times = [row["elapsed_time"] for row in rows]
    assert times == sorted(times)
    assert 0 <= times[0] <= times[-1] <= totals["training_time"]


def test_zero_adam_steps_has_empty_history():
    def unexpected_loss(_):
        pytest.fail("the zero-step trainer must not evaluate the loss")

    artifacts = AdamModelTrainer(epochs=0).run(
        {
            "model": Artifact(torch.nn.Linear(1, 1), {}),
            "condition": Artifact(FuncCondition(unexpected_loss), {}),
        }
    )
    totals = artifacts["model"].meta["training"]["training_statistics"]
    assert totals["training_time"] == totals["adam_time"] == 0
    assert totals["loss_evaluations"] == totals["adam_steps"] == 0
    assert artifacts["history"].meta["training_stage"]["history"] == []


def test_device_synchronization_dispatch(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(device))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: events.append(torch.device("mps")))
    for device in map(torch.device, ("cpu", "cuda:2", "mps")):
        training._synchronize(device)
    assert events == [torch.device("cuda:2"), torch.device("mps")]


def test_summary_uses_unique_runs_and_sample_deviation():
    def report(key, time):
        return {"run_id": key, "training_statistics": {"training_time": time}}

    assert summarize_training([report("a", 1), report("a", 1), report("b", 3)]) == {
        "run_count": 2,
        "mean": 2,
        "stdev": pytest.approx(2**0.5),
        "median": 2,
        "min": 1,
        "max": 3,
    }
    assert summarize_training([report("a", 1)])["stdev"] is None
