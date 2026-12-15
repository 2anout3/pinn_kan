import json

import h5py
import numpy as np
import torch

from experiments.pinn.build import ROOT, buildPipeline
from experiments.pinn.reference.case import build_case, compose_case
from experiments.pinn.reference.numerical import numerical_reference


def test_transport_sine_accuracy_follows_training_and_checkpoint_loading(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    first_output = tmp_path / "training"
    overrides = [
        "device=cpu",
        "dtype=float64",
        "domain.steps=[3,5]",
        "samples.initial.count=4",
        "samples.boundary.count=2",
        "samples.pde.count=5",
        "models.mlp.features=[2,4,1]",
        "models.kan_spline.features=[2,3,1]",
        "models.kan_spline.intervalsCount=4",
        "models.kan_spline.degree=3",
        "models.kan_spline.gridUpdateEvery=0",
        "models.kan_cheby.features=[2,3,1]",
        "models.kan_cheby.degree=3",
        "schedule=[warmup]",
        "stages.warmup.trainer.epochs=1",
        "plots.slices.times=[0,5]",
        "plotDir=null",
        f"checkpoint.dir={checkpoint_dir}",
        "accuracy.time_samples=3",
        "accuracy.space_samples=7",
        "accuracy.options.batch_size=3",
    ]
    cfg = compose_case(
        "transport_sine_accuracy",
        overrides
        + [
            "checkpoint.save=true",
            f"accuracy.output_dir={first_output}",
        ],
    )
    built = buildPipeline(cfg)
    with torch.random.fork_rng(devices=[]):
        built.pipe.run()
    assert set(built.accuracy) == {"mlp", "kan_cheby", "kan_spline"}
    assert built.pipe.getNode(ROOT / "accuracy" / "reference").was_executed
    assert built.pipe.getNode(ROOT / "accuracy" / "control").was_executed
    outputs = {name: node.results["accuracy"] for name, node in built.accuracy.items()}
    built.pipe.run()
    assert all(outputs[name] is node.results["accuracy"] for name, node in built.accuracy.items())

    second_output = tmp_path / "reloading"
    reloaded = buildPipeline(
        compose_case(
            "transport_sine_accuracy",
            overrides
            + [
                "checkpoint.load=[mlp,kan_spline,kan_cheby]",
                f"accuracy.output_dir={second_output}",
            ],
        )
    )
    with torch.random.fork_rng(devices=[]):
        reloaded.pipe.run()

    for label, artifact in outputs.items():
        assert len(built.trainers[label]["warmup"].results["history"].value) == 1
        assert not reloaded.trainers[label]
        assert (checkpoint_dir / f"{label}.pt").is_file()
        result = artifact.value
        assert artifact.meta["problem"]["profile"] == "sineInitial"
        assert artifact.meta["samples"] == 21
        assert result["metrics"] == reloaded.accuracy[label].results["accuracy"].value["metrics"]
        assert result["reference_accuracy"]["status"] == "unavailable"
        assert len(result["temporal_metrics"]["t"]) == 3
        with (first_output / f"{label}.json").open() as stream:
            summary = json.load(stream)
        assert summary["metrics"] == result["metrics"] and "arrays" not in summary
        with h5py.File(first_output / summary["arrays_file"]) as file:
            assert file["predictions"].shape == (3, 7, 1)
            np.testing.assert_array_equal(
                file["absolute_errors"][()], abs(file["predictions"][()] - file["reference"][()])
            )


def test_pipeline_loads_cell_averages_and_writes_summary_without_arrays(tmp_path):
    case = build_case("shallow", compose_case("shallow"))
    reference = numerical_reference(case, 8, [0.0, 0.02], backend="numpy")
    reference_path = tmp_path / "reference.h5"
    reference.save(reference_path)
    results = tmp_path / "results"
    cfg = compose_case(
        "shallow",
        [
            "device=cpu",
            "domain.steps=[3,5]",
            "~models.kan_spline",
            "~models.kan_cheby",
            "models.mlp.features=[2,3,2]",
            "schedule=[warmup]",
            "stages.warmup.trainer.epochs=1",
            f"checkpoint.dir={tmp_path / 'checkpoints'}",
            "checkpoint.save=false",
            "plotDir=null",
            "plots.slices.times=[0,3]",
            "plots.slices.show=false",
            "accuracy.enabled=true",
            "accuracy.task=shallow",
            f"accuracy.output_dir={results}",
            f"accuracy.reference_path={reference_path}",
            "accuracy.options.quadrature_order=2",
            "accuracy.options.metrics=[mae,relative_l2]",
            "accuracy.options.batch_size=7",
        ],
    )
    built = buildPipeline(cfg)
    with torch.random.fork_rng(devices=[]):
        built.pipe.run()

    with (results / "mlp.json").open() as stream:
        summary = json.load(stream)
    assert summary["metadata"]["representation"] == "cell_average"
    assert summary["metadata"]["samples"] == 16
    assert summary["temporal_metrics"]["t"] == [0.0, 0.02]
    assert set(summary["metrics"]) == {"h", "q"}
    assert all(set(metrics) == {"mae", "relative_l2"} for metrics in summary["metrics"].values())
    assert list(results.iterdir()) == [results / "mlp.json"]
