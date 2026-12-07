"""Сравнивает автодифференцирование с аналитикой и центральными разностями."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from pinn_networks.kan.model import KANModel
from pinn_platform.operation.pde import jacobian
from verification.metrics import errors
from verification.models import ARCHITECTURES, DTYPES, SEED, make_model

STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
FEATURES = (2, 5, 2)


def analytic_cases(points: torch.Tensor) -> dict[str, tuple[torch.Tensor, ...]]:
    """Готовит значения, градиенты и матрицы вторых производных."""
    t, x = points.unbind(-1)
    zero = torch.zeros_like(t)
    one = torch.ones_like(t)
    exponential = torch.exp(t + x)
    trigonometric = torch.sin(x) * torch.cos(t)
    mixed = -torch.cos(x) * torch.sin(t)

    def stack_hessian(tt, tx, xx):
        return torch.stack((tt, tx, tx, xx), dim=-1).reshape(-1, 2, 2)

    return {
        "quadratic": (
            t.square() + x.square(),
            2 * points,
            stack_hessian(2 * one, zero, 2 * one),
        ),
        "trigonometric": (
            trigonometric,
            torch.stack((-torch.sin(x) * torch.sin(t), torch.cos(x) * torch.cos(t)), dim=-1),
            stack_hessian(-trigonometric, mixed, -trigonometric),
        ),
        "exponential": (
            exponential,
            stack_hessian(exponential, exponential, exponential)[:, 0],
            stack_hessian(exponential, exponential, exponential),
        ),
        "product": (t * x, points.flip(-1), stack_hessian(zero, one, zero)),
    }


def second_derivatives(first: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    components = first.reshape(*points.shape[:-1], -1)
    return jacobian(components, points).reshape(*first.shape, points.shape[-1])


@torch.no_grad()
def derivative_points(model: nn.Module, dtype: torch.dtype) -> torch.Tensor:
    """Выбирает точки, где все разностные пробы остаются в интервалах B-сплайнов."""
    generator = torch.Generator().manual_seed(SEED + 1)
    candidates = torch.rand((128, 2), dtype=dtype, generator=generator) * 1.8 - 0.9
    if isinstance(model, KANModel):
        axis = torch.tensor([-1, 0, 1], dtype=dtype)
        stencil = torch.cartesian_prod(axis, axis)
        neighbors = stencil[stencil.ne(0).any(dim=-1)]
        offsets = torch.cat([torch.zeros((1, 2), dtype=dtype), *(h * neighbors for h in STEPS)])
        probes = candidates[None] + offsets[:, None]
        interior = torch.ones(len(candidates), dtype=torch.bool)
        for layer in model:
            grid = layer.get_buffer("_grid")
            distances = probes[..., None, :] - grid
            cells = (distances > 0).sum(dim=-2)
            away_from_knots = distances.abs().amin(dim=(0, 2, 3)) > 1e-3
            interior &= (cells == cells[:1]).all(dim=(0, 2)) & away_from_knots
            probes = layer(probes.flatten(0, 1)).reshape(len(offsets), len(candidates), -1)
        candidates = candidates[interior]
    if len(candidates) < 5:
        raise RuntimeError("fewer than five valid derivative probe points")
    return candidates[:5].clone()


@torch.no_grad()
def central_difference(model: nn.Module, points: torch.Tensor, step: float) -> torch.Tensor:
    offsets = torch.eye(points.shape[-1], dtype=points.dtype, device=points.device) * step
    return torch.stack(
        [(model(points + offset) - model(points - offset)) / (2 * step) for offset in offsets],
        dim=-1,
    )


@torch.no_grad()
def central_second_difference(model: nn.Module, points: torch.Tensor, step: float) -> torch.Tensor:
    time, space = torch.eye(2, dtype=points.dtype, device=points.device) * step
    center = model(points)
    tt = (model(points + time) - 2 * center + model(points - time)) / step**2
    xx = (model(points + space) - 2 * center + model(points - space)) / step**2
    tx = (
        model(points + time + space)
        - model(points + time - space)
        - model(points - time + space)
        + model(points - time - space)
    ) / (4 * step**2)
    return torch.stack((tt, tx, tx, xx), dim=-1).reshape(*center.shape, 2, 2)


def run(csv_path: Path) -> list[dict]:
    rows = []
    for dtype_name, dtype in DTYPES.items():
        points = torch.tensor(
            [[-0.7, 0.3], [0.1, -0.5], [0.8, 0.6]], dtype=dtype, requires_grad=True
        )
        for name, (value, expected, hessian) in analytic_cases(points).items():
            first = jacobian(value.unsqueeze(-1), points).squeeze(-2)
            second = second_derivatives(first, points)
            for order, actual, reference in ((1, first, expected), (2, second, hessian)):
                rows.append(
                    {
                        "case": name,
                        "dtype": dtype_name,
                        "order": order,
                        "step": "",
                        "seed": "",
                        "features": "",
                        "parameters": "",
                        **errors(actual, reference),
                    }
                )
        for architecture in ARCHITECTURES:
            model = make_model(architecture, FEATURES, dtype)
            x = derivative_points(model, dtype).requires_grad_()
            first = jacobian(model(x), x)
            second = second_derivatives(first, x)
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            for step in STEPS:
                for order, actual, difference in (
                    (1, first, central_difference),
                    (2, second, central_second_difference),
                ):
                    rows.append(
                        {
                            "case": architecture,
                            "dtype": dtype_name,
                            "order": order,
                            "step": step,
                            "seed": SEED,
                            "features": ",".join(map(str, FEATURES)),
                            "parameters": parameters,
                            **errors(difference(model, x.detach(), step), actual),
                        }
                    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("outputs/verification/derivatives.csv"))
    parser.add_argument("--plot", type=Path, help="График влияния шага центральных разностей.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = run(args.csv)
    if args.plot is not None:
        figure, panels = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained", sharey="row")
        for (row, column), panel in zip(((0, 0), (0, 1), (1, 0), (1, 1)), panels.flat, strict=True):
            dtype, order = tuple(DTYPES)[column], row + 1
            for architecture in ARCHITECTURES:
                selected = [
                    r
                    for r in rows
                    if (r["case"], r["dtype"], r["order"]) == (architecture, dtype, order)
                ]
                panel.loglog(
                    [r["step"] for r in selected],
                    [r["max_abs"] for r in selected],
                    marker="o",
                    label=architecture,
                )
            panel.set(xlabel="Central difference step", title=f"{dtype} / order {order}")
            panel.grid(True, which="both", alpha=0.2)
        for panel in panels[:, 0]:
            panel.set_ylabel("Maximum absolute error")
        panels[0, 1].legend()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.plot, dpi=140)
        plt.close(figure)
    print(f"{len(rows)} comparisons saved to {args.csv}")


if __name__ == "__main__":
    main()
