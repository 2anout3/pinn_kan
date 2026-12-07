"""Верифицирует полный Hydra-пайплайн на переносе u(t, x) = sin(x - 0.7t)."""

import argparse
import json
import math
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict

from experiments.pinn.build import ROOT, buildPipeline, seedTraining, setup
from experiments.pinn.ops import TargetConditionProducer
from pinn_platform.core import Artifact
from pinn_platform.operation.evaluator import ModelEvaluator
from verification.metrics import errors
from verification.models import ARCHITECTURES, DEGREE, DTYPES, INTERVALS, SEED
from verification.plotting import plot_comparison

SPEED = 0.7
START = (0.0, -1.0)
END = (0.75, 1.0)
TRAIN_STEPS = (13, 19)
TEST_STEPS = (23, 29)
COUNTS = {"initial": 19, "boundary": 12, "pde": 160}
WEIGHTS = {"initial": 10.0, "boundary": 5.0, "pde": 1.0}
FEATURES = (2, 12, 1)
ADAM_EPOCHS = 450
LEARNING_RATE = 0.01
LBFGS_ITERATIONS = 75
MAX_RELATIVE_L2 = 0.20


def exact_solution(points: torch.Tensor, speed: float) -> torch.Tensor:
    return torch.sin(points[..., 1:2] - speed * points[..., :1])


def exact_condition(speed: float) -> TargetConditionProducer:
    """Фабрика Hydra для начального и граничного условий с аналитической целью."""
    return TargetConditionProducer(partial(exact_solution, speed=speed), "transport_sine")


def transport_case(
    architecture: str,
    dtype: str,
    checkpoint_dir: Path,
    *,
    seed: int = SEED,
    epochs: int = ADAM_EPOCHS,
    iterations: int = LBFGS_ITERATIONS,
    output: Path | None = None,
) -> dict:
    with initialize_config_module(config_module="experiments.pinn.conf", version_base=None):
        cfg = compose("transport", overrides=["device=cpu", f"dtype={dtype}", "checkpoint.load=[]"])
    with open_dict(cfg.models):
        for label in list(cfg.models):
            if label != architecture:
                del cfg.models[label]
    cfg.initial = cfg.boundary = {
        "_target_": "verification.pinn_transport.exact_condition",
        "speed": SPEED,
    }
    cfg.pde.speed = SPEED
    cfg.domain.start, cfg.domain.end, cfg.domain.steps = START, END, TRAIN_STEPS
    for name, count in COUNTS.items():
        cfg.samples[name].count = count
    cfg.schedule = ["adam", "lbfgs"]
    cfg.stages.adam.condition.weights = WEIGHTS
    cfg.stages.adam.trainer.epochs = epochs
    cfg.stages.adam.trainer.lr = LEARNING_RATE
    cfg.stages.adam.trainer.lossThreshold = None
    cfg.stages.lbfgs.trainer.maxIter = iterations
    cfg.models[architecture].features = FEATURES
    if architecture != "mlp":
        cfg.models[architecture].degree = DEGREE
    if architecture == "kan_spline":
        cfg.models[architecture].intervalsCount = INTERVALS
        cfg.models[architecture].gridUpdateEvery = cfg.models[architecture].gridUpdateUntil = 0
    cfg.checkpoint.dir = str(checkpoint_dir)
    cfg.checkpoint.save = True
    cfg.plotDir = None
    for plot in cfg.plots.values():
        plot.show = False
    cfg.plots.slices.times = [START[0], END[0]]
    seedTraining(cfg, architecture, seed)

    grid = [
        low + (torch.arange(count, dtype=DTYPES[dtype]) + 0.5) * (high - low) / count
        for low, high, count in zip(START, END, TEST_STEPS, strict=True)
    ]
    points = torch.stack(torch.meshgrid(*grid, indexing="ij"), dim=-1)
    reference = exact_solution(points, SPEED)
    evaluator = ModelEvaluator(batchSize=128)

    def predict(model: Artifact) -> torch.Tensor:
        return evaluator.run({"domain": Artifact(points, {}), "model": model})["values"].value

    with torch.random.fork_rng(devices=[]):
        setup(cfg)
        built = buildPipeline(cfg)
        initial_node = built.models[architecture]
        initial_node.execute()
        initial = errors(predict(initial_node.results["model"]), reference)
        built.pipe.run()
        final_node = built.trainers[architecture]["lbfgs"]
        model = final_node.results["model"]
        prediction = predict(model)
        history = {
            stage: node.results["history"].value
            for stage, node in built.trainers[architecture].items()
        }
        train_shapes = {}
        for name in COUNTS:
            sampled = built.pipe.getNode(ROOT / "data" / name).results["data"].value
            train_shapes[name] = list(sampled.shape)
            assert len(sampled) == COUNTS[name]
            train = sampled.reshape(-1, 2)
            assert not (points.reshape(-1, 2)[:, None] == train[None]).all(dim=-1).any()
        training_grid_prediction = (
            built.pipe.getNode(ROOT / "models" / architecture / "evaluation")
            .results["values"]
            .value
        )

        cfg.checkpoint.load = [architecture]
        reloaded = buildPipeline(cfg)
        reloaded.pipe.run()
        assert not reloaded.trainers[architecture]
        restored = reloaded.pipe.getNode(ROOT / "models" / architecture / "load").results["model"]
    original_state, restored_state = model.value.state_dict(), restored.value.state_dict()
    state_equal = original_state.keys() == restored_state.keys() and all(
        torch.equal(value, restored_state[name]) for name, value in original_state.items()
    )
    reload_error = (predict(restored) - prediction).abs().max().item()
    final = errors(prediction, reference)
    passed = (
        state_equal
        and reload_error == 0
        and all(values and all(map(math.isfinite, values)) for values in history.values())
        and final["relative_l2"] < initial["relative_l2"]
        and final["relative_l2"] <= MAX_RELATIVE_L2
    )
    plot = f"{architecture}.png"
    if output is not None:
        plot_comparison(
            output / plot, points, reference, prediction, history, ("t", "x"), architecture
        )
    return {
        "architecture": architecture,
        "features": FEATURES,
        "dtype": dtype,
        "seed": seed,
        "model_config": OmegaConf.to_container(cfg.models[architecture], resolve=True),
        "sample_config": OmegaConf.to_container(cfg.samples, resolve=True),
        "train_grid": list(training_grid_prediction.shape[:-1]),
        "train_shapes": train_shapes,
        "test_grid": TEST_STEPS,
        "domain_start": START,
        "domain_end": END,
        "speed": SPEED,
        "stages": {
            stage: OmegaConf.to_container(cfg.stages[stage], resolve=True) for stage in cfg.schedule
        },
        "parameters": sum(p.numel() for p in model.value.parameters() if p.requires_grad),
        "initial": initial,
        "final": final,
        "history": history,
        "reload_max_abs": reload_error,
        "state_equal": state_equal,
        "passed": passed,
        "max_relative_l2": MAX_RELATIVE_L2,
        "plot": plot if output is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/verification/pinn_transport"))
    parser.add_argument("--dtype", choices=DTYPES, default="float64")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="pinn-transport-") as directory:
        results = [
            transport_case(
                architecture, args.dtype, Path(directory), seed=args.seed, output=args.output
            )
            for architecture in ARCHITECTURES
        ]
    result_file = args.output / "results.json"
    result_file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    passed_count = sum(row["passed"] for row in results)
    print(f"{passed_count}/{len(results)} cases passed. Results: {result_file}")


if __name__ == "__main__":
    main()
