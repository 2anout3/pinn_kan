"""Генерация, исследование сходимости и сравнение эталонов PINN."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.pinn.reference.case import build_case, compose_case
from experiments.pinn.reference.data import ReferenceData
from experiments.pinn.reference.evaluate import evaluate_models
from experiments.pinn.reference.numerical import numerical_reference
from experiments.pinn.reference.plot import plot_reference, plot_study
from experiments.pinn.reference.study import convergence_study, verification

TASKS = ("transport", "burgers", "dam_break", "shallow", "hydr_jump")


def _times(case, cfg, explicit=None):
    if explicit is not None:
        return np.asarray(explicit)
    return np.unique(np.r_[case.start[0], cfg.plots.slices.times, case.end[0]])


def point_reference(case, cfg, samples, explicit=None):
    nt, nx = samples
    if nt < 2 or nx < 2:
        raise ValueError("point reference needs at least two samples per dimension")
    t = np.unique(np.r_[np.linspace(case.start[0], case.end[0], nt), _times(case, cfg, explicit)])
    x = np.linspace(case.start[1], case.end[1], nx)
    solution = case(np.stack(np.meshgrid(t, x, indexing="ij"), axis=-1))
    return ReferenceData(
        t,
        x,
        solution,
        {
            "problem": case.problem,
            "representation": "point",
            "dtype": "float64",
            "resolution": nx,
            "method": case.method,
        },
        case.details,
    )


def _write_json(path, result):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _study(args):
    cfg = compose_case("shallow", args.override)
    case = build_case("shallow", cfg)
    if case.solve is not None:
        raise ValueError("study expects the periodic shallow-wave case")
    args.output.mkdir(parents=True, exist_ok=False)
    checks = verification(args.backend, args.cfl, (128, 256))
    _write_json(args.output / "numerical_verification.json", checks)
    levels, finest = convergence_study(
        case,
        args.resolutions,
        _times(case, cfg, args.times),
        backend=args.backend,
        cfl=args.cfl,
    )
    for level in levels[:-1]:
        level.save(args.output / f"shallow_{len(level.x)}.h5")
    finest.save(args.output / f"shallow_{len(finest.x)}.h5")
    _write_json(
        args.output / "convergence.json",
        finest.convergence | {"error_estimate": finest.error_estimate},
    )
    with (args.output / "spatial.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["coarse", "fine", "comparison", "component", "mae", "max_abs", "relative_l2"]
        )
        for row in finest.convergence["spatial"]:
            for kind in ("restricted", "piecewise_constant"):
                for name, errors in zip(
                    case.problem["components"], row[kind]["global"], strict=True
                ):
                    writer.writerow(
                        [
                            row["coarse"],
                            row["fine"],
                            kind,
                            name,
                            errors["mae"],
                            errors["max_abs"],
                            errors["relative_l2"],
                        ]
                    )
    plot_reference(finest, args.output / "shallow.png")
    plot_study(levels[-2], finest, args.output / "convergence.png")


def _checkpoints(values):
    paths = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label or not path or label in paths:
            raise ValueError("use distinct --model label=checkpoint.pt")
        paths[label] = Path(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="вычислить и сохранить эталон")
    study = commands.add_parser("study", help="проверить PyClaw и исследовать сходимость")
    compare = commands.add_parser("compare", help="сравнить эталон с чекпойнтами")
    for command in (generate, study, compare):
        command.add_argument(
            "--override", action="append", default=[], help="переопределение Hydra"
        )
        command.add_argument("--output", required=True, type=Path)
    for command in (generate, compare):
        command.add_argument("task", choices=TASKS)
        command.add_argument(
            "--samples", nargs=2, type=int, default=[101, 401], metavar=("NT", "NX")
        )
    for command in (generate, study):
        command.add_argument("--backend", choices=("pyclaw", "numpy"), default="pyclaw")
        command.add_argument("--cfl", type=float, default=0.4)
        command.add_argument("--times", nargs="+", type=float)
    generate.add_argument("--cells", type=int, default=512)
    generate.add_argument("--plot", type=Path)
    study.add_argument("--resolutions", type=int, nargs="+", default=[512, 1024, 2048])
    compare.add_argument("--model", action="append", required=True, help="метка=файл чекпойнта")
    compare.add_argument("--reference", type=Path)
    compare.add_argument("--quadrature-order", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "study":
        _study(args)
        return
    overrides = ["device=cpu", *args.override]
    cfg = compose_case(args.task, overrides)
    case = build_case(args.task, cfg)
    if args.command == "generate":
        if case.solve is None:
            data = numerical_reference(
                case, args.cells, _times(case, cfg, args.times), backend=args.backend, cfl=args.cfl
            )
        else:
            data = point_reference(case, cfg, args.samples, args.times)
        data.save(args.output)
        if args.plot:
            args.plot.parent.mkdir(parents=True, exist_ok=True)
            plot_reference(data, args.plot)
        return
    if args.reference:
        data = ReferenceData.load(args.reference, expected_problem=case.problem)
    elif case.solve is not None:
        data = point_reference(case, cfg, args.samples)
    else:
        parser.error("numerical comparison requires --reference")
    results = evaluate_models(cfg, data, _checkpoints(args.model), args.quadrature_order)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, {"metadata": data.metadata, "models": results})


if __name__ == "__main__":
    main()
