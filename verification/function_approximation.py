"""Обучает MLP, B-spline KAN и Chebyshev KAN на известных функциях."""

import argparse
import json
import math
from pathlib import Path

import torch

from pinn_platform.core import Artifact
from pinn_platform.operation.condition import ExpectedCondition
from pinn_platform.operation.evaluator import ModelEvaluator
from pinn_platform.operation.producer import IdentityTransformProducer, MSELossProducer
from pinn_platform.operation.train import AdamModelTrainer, LBFGSModelTrainer
from verification.metrics import errors
from verification.models import ARCHITECTURES, DEGREE, DTYPES, INTERVALS, SEED, make_model
from verification.plotting import plot_comparison

FUNCTIONS = {
    "x": (1, lambda p: p[..., :1]),
    "x_squared": (1, lambda p: p[..., :1].square()),
    "sin_pi_x": (1, lambda p: torch.sin(math.pi * p[..., :1])),
    "x_plus_y": (2, lambda p: p.sum(dim=-1, keepdim=True)),
    "xy": (2, lambda p: p.prod(dim=-1, keepdim=True)),
    "sin_pi_x_cos_pi_y": (
        2,
        lambda p: torch.sin(math.pi * p[..., :1]) * torch.cos(math.pi * p[..., 1:]),
    ),
}
ADAM_EPOCHS = 400
LBFGS_ITERATIONS = 60
LEARNING_RATE = 0.01
MAX_RELATIVE_L2 = 0.15
TRAIN_COUNT = 128
HIDDEN_WIDTH = 12


def approximation_case(
    architecture: str,
    name: str,
    dtype: torch.dtype,
    *,
    seed: int = SEED,
    epochs: int = ADAM_EPOCHS,
    iterations: int = LBFGS_ITERATIONS,
    hidden_width: int = HIDDEN_WIDTH,
    train_count: int = TRAIN_COUNT,
    output: Path | None = None,
) -> dict:
    dimension, function = FUNCTIONS[name]
    features = (dimension, hidden_width, 1)
    rng = torch.Generator().manual_seed(seed + 1)
    train = 2 * torch.rand((train_count, dimension), generator=rng, dtype=dtype) - 1
    axis = torch.linspace(-1, 1, 129 if dimension == 1 else 41, dtype=dtype)
    test = (
        torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
        if dimension == 2
        else axis[:, None]
    )
    assert not (test.reshape(-1, dimension)[:, None] == train[None]).all(dim=-1).any()
    expected, reference = function(train), function(test)
    model = make_model(architecture, features, dtype, seed)
    model_artifact = Artifact(model, {})
    evaluation_inputs = {"model": model_artifact, "domain": Artifact(test, {})}
    evaluator = ModelEvaluator(batchSize=128)
    initial = errors(evaluator.run(evaluation_inputs)["values"].value, reference)
    condition = ExpectedCondition(
        lambda: train,
        lambda: expected,
        IdentityTransformProducer().run({})["transform"].value,
        MSELossProducer().run({})["loss"].value,
    )
    inputs = {"model": model_artifact, "condition": Artifact(condition, {})}
    trainers = {
        "adam": AdamModelTrainer(epochs=epochs, lr=LEARNING_RATE, logInterval=0),
        "lbfgs": LBFGSModelTrainer(maxIter=iterations, lineSearchFn="strong_wolfe", logInterval=0),
    }
    history = {stage: trainer.run(inputs)["history"].value for stage, trainer in trainers.items()}
    prediction = evaluator.run(evaluation_inputs)["values"].value
    final = errors(prediction, reference)
    with torch.no_grad():
        train_final = errors(model(train), expected)
    border = test.abs().amax(dim=-1) >= 0.9
    passed = (
        all(values and all(map(math.isfinite, values)) for values in history.values())
        and final["relative_l2"] < initial["relative_l2"]
        and final["relative_l2"] <= MAX_RELATIVE_L2
    )
    plot = f"{architecture}_{name}.png"
    if output is not None:
        plot_comparison(
            output / plot,
            test,
            reference,
            prediction,
            history,
            ("x",) if dimension == 1 else ("x", "y"),
            f"{architecture}  /  {name}",
        )
    return {
        "architecture": architecture,
        "function": name,
        "features": features,
        "dtype": str(dtype).removeprefix("torch."),
        "seed": seed,
        "data_seed": seed + 1,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "degree": DEGREE if architecture != "mlp" else None,
        "intervals": INTERVALS if architecture == "kan_spline" else None,
        "device": "cpu",
        "train_points": len(train),
        "test_shape": list(test.shape[:-1]),
        "domain": [-1, 1],
        "evaluation_batch_size": 128,
        "optimizers": {stage: trainer.getMeta() for stage, trainer in trainers.items()},
        "initial": initial,
        "final": final,
        "history": history,
        "train_final": train_final,
        "final_border": errors(prediction[border], reference[border]),
        "final_interior": errors(prediction[~border], reference[~border]),
        "max_relative_l2": MAX_RELATIVE_L2,
        "passed": passed,
        "plot": plot if output is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/verification/function_approximation")
    )
    parser.add_argument("--dtype", choices=DTYPES, default="float64")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--diagnostics", action="store_true", help="Дополнительные пробы для MLP на 2D-синусоиде."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = [
        approximation_case(
            architecture, name, DTYPES[args.dtype], seed=args.seed, output=args.output
        )
        for architecture in ARCHITECTURES
        for name in FUNCTIONS
    ]
    result_file = args.output / "results.json"
    result_file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    passed_count = sum(row["passed"] for row in results)
    print(f"{passed_count}/{len(results)} cases passed. Results: {result_file}")
    if args.diagnostics:
        diagnostic_results = {}
        for name, change in (
            ("more_lbfgs", {"iterations": 240}),
            ("more_train_points", {"train_count": 512}),
            ("wider_hidden_layer", {"hidden_width": 24}),
        ):
            diagnostic_results[name] = approximation_case(
                "mlp",
                "sin_pi_x_cos_pi_y",
                DTYPES[args.dtype],
                seed=args.seed,
                **change,
                output=args.output / "diagnostics" / name,
            )
        diagnostic_file = args.output / "diagnostics" / "results.json"
        diagnostic_file.write_text(json.dumps(diagnostic_results, indent=2, allow_nan=False) + "\n")
        print(f"Diagnostic results: {diagnostic_file}")


if __name__ == "__main__":
    main()
