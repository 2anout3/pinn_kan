import json
import math

import pytest
import torch

from experiments.pinn.build import buildPipeline, setup
from experiments.pinn.reference.accuracy import ReferenceSource, SolutionEvaluation
from experiments.pinn.reference.case import compose_case
from experiments.pinn.training_report import save_training_reports
from pinn_platform.core import Artifact
from pinn_platform.operation import training
from pinn_platform.operation.checkpoint import LoadModelCheckpoint, SaveModelCheckpoint
from pinn_platform.operation.condition import WeightedAccCondition
from pinn_platform.operation.converter import RandomDataConverter


def _overrides(checkpoints, device="cpu"):
    return [
        f"device={device}",
        "dtype=float64",
        "domain.steps=[3,5]",
        "samples.initial.count=4",
        "samples.boundary.count=2",
        "samples.pde.count=12",
        "models.mlp.features=[2,4,1]",
        "models.kan_spline.features=[2,3,1]",
        "models.kan_spline.intervalsCount=4",
        "models.kan_spline.degree=3",
        "models.kan_spline.gridUpdateEvery=1",
        "models.kan_spline.gridUpdateUntil=3",
        "models.kan_cheby.features=[2,3,1]",
        "models.kan_cheby.degree=3",
        "stages.warmup.trainer.epochs=1",
        "stages.adam.trainer.epochs=1",
        "stages.adam.trainer.lossThreshold=null",
        "stages.lbfgs.trainer.maxIter=2",
        "plots.slices.times=[0,5]",
        "plotDir=null",
        f"checkpoint.dir={checkpoints}",
        "checkpoint.save=true",
    ]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_training_report_survives_cache_and_checkpoint(tmp_path, device):
    checkpoints = tmp_path / "checkpoints"
    overrides = _overrides(checkpoints, device)
    cfg = compose_case("transport", [*overrides, "checkpoint.load=[]", "plots.slices.show=false"])
    devices = [0] if device == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        setup(cfg)
        built = buildPipeline(cfg)
        built.pipe.run()

    originals = {label: node.results["model"] for label, node in built.trained.items()}
    built.pipe.run()
    for label, original in originals.items():
        assert built.trained[label].results["model"] is original

    reports = tmp_path / "reports"
    save_training_reports(built, reports)
    saved = {path.name: path.read_bytes() for path in reports.glob("*.json")}
    assert len(saved) == 3

    loaded = buildPipeline(compose_case("transport", [*overrides, "plots.slices.show=false"]))
    with torch.random.fork_rng(devices=devices):
        loaded.pipe.run()
    save_training_reports(loaded, reports)
    assert {path.name: path.read_bytes() for path in reports.glob("*.json")} == saved

    for label, original in originals.items():
        trace = original.meta["training"]
        assert loaded.trained[label].results["model"].meta["training"] == trace
        assert torch.load(checkpoints / f"{label}.pt", weights_only=True).keys() == (
            original.value.state_dict().keys()
        )
        report = json.loads(saved[f"{label}-{trace['run_id']}.json"])
        assert report["model"]["configuration"]["features"] == cfg.models[label].features
        assert report["model"]["parameters"] > 0
        assert report["seed"] == cfg.seed
        assert trace["environment"]["device"].startswith(device)
        assert trace["environment"]["dtype"] == "torch.float64"
        assert trace["environment"]["cpu"] and trace["environment"]["num_threads"] > 0
        statistics = trace["training_statistics"]
        assert math.isfinite(statistics["training_time"]) and statistics["training_time"] >= 0
        assert report["training_statistics"] == statistics
        assert statistics["adam_steps"] == 2 and statistics["lbfgs_steps"] == 1
        assert statistics["loss_evaluations"] == statistics["backward_calls"]
        assert statistics["loss_evaluations"] == 2 + statistics["closure_calls"]
        assert statistics["grid_update_count"] == (3 if label == "kan_spline" else 0)
        assert statistics["grid_update_time"] <= statistics["adam_time"] + statistics["lbfgs_time"]
        stages = trace["stages"]
        assert [stage["name"] for stage in stages] == ["warmup", "adam", "lbfgs"]
        for stage in stages:
            assert stage["grid_update_count"] == (1 if label == "kan_spline" else 0)
            assert stage["grid_update_time"] <= stage["elapsed_time"]
        assert stages[1]["condition"]["samples"]["boundary"]["points"] == 4
        assert stages[1]["condition"]["samples"]["pde"] == {
            "batch_size": 6,
            "points": 6,
            "seed": cfg.samples.pde.seed,
        }
        assert set(stages[1]["history"][0]["components"]) == {"initial", "boundary", "pde"}
        times = [row["elapsed_time"] for stage in stages for row in stage["history"]]
        assert times == sorted(times)
        assert 0 <= times[0] <= times[-1] <= statistics["training_time"]


def test_pipeline_excludes_sampling_reference_evaluation_and_save(tmp_path, monkeypatch):
    seconds = 0
    outside = []

    def add_outside(cls):
        run = cls.run

        def measured(self, inputs):
            nonlocal seconds
            outside.append(cls)
            seconds += 100
            return run(self, inputs)

        monkeypatch.setattr(cls, "run", measured)

    operations = (RandomDataConverter, ReferenceSource, SolutionEvaluation, SaveModelCheckpoint)
    for cls in operations:
        add_outside(cls)

    evaluate = WeightedAccCondition.evaluate

    def loss_during_training(self, model):
        nonlocal seconds
        seconds += 2
        return evaluate(self, model)

    monkeypatch.setattr(WeightedAccCondition, "evaluate", loss_during_training)
    monkeypatch.setattr(training, "perf_counter", lambda: seconds)
    cfg = compose_case(
        "transport_sine_accuracy",
        [
            *_overrides(tmp_path / "checkpoints"),
            "~models.kan_cheby",
            "~models.kan_spline",
            "schedule=[warmup]",
            "accuracy.time_samples=2",
            "accuracy.space_samples=3",
            f"accuracy.output_dir={tmp_path / 'accuracy'}",
        ],
    )
    built = buildPipeline(cfg, withPlots=False)
    assert {"evaluation", "loss_plot", "solution", "slices"}.isdisjoint(
        node.name for node in built.pipe.graph
    )
    with torch.random.fork_rng(devices=[]):
        built.pipe.run()
    assert built.accuracy["mlp"].inputs["model"] == (built.trained["mlp"], "model")
    trace = built.trained["mlp"].results["model"].meta["training"]
    assert set(outside) == set(operations)
    assert seconds == 100 * len(outside) + 2
    assert trace["training_statistics"]["training_time"] == 2
    assert trace["stages"][0]["history"][0]["elapsed_time"] == 2


def test_legacy_checkpoint_loads_without_timing(tmp_path):
    path = tmp_path / "legacy.pt"
    model = torch.nn.Linear(1, 1)
    torch.save(dict(model.state_dict()), path)
    target = torch.nn.Linear(1, 1)
    output = LoadModelCheckpoint(path).run({"model": Artifact(target, {})})["model"]
    torch.testing.assert_close(output.value.state_dict(), model.state_dict())
    assert "training" not in output.meta
