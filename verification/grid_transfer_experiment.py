"""Измеряет погрешность переноса B-сплайнов при адаптивном обновлении сетки."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline

from verification.bspline_reference import shifted_knots
from verification.grid_transfer_cases import (
    CONTROL_SEED,
    DEGREE,
    INTERVALS,
    control_points,
    make_spline_layer,
    update_batches,
)


def transfer_metrics(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    error = after - before
    return {
        "max_abs_error": float(np.max(np.abs(error))),
        "mean_abs_error": float(np.mean(np.abs(error))),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(before)),
    }


def lost_breakpoints(original_grid: np.ndarray, new_grid: np.ndarray, spline: BSpline) -> int:
    """Считает старые узлы со скачком третьей производной внутри общей области."""
    inside = original_grid[1:-1]
    inside = inside[(inside > new_grid[0]) & (inside < new_grid[-1])]
    jump = spline(np.nextafter(inside, np.inf), nu=DEGREE) - spline(
        np.nextafter(inside, -np.inf), nu=DEGREE
    )
    kept = np.any(np.isclose(inside[:, None], new_grid, atol=1e-12, rtol=0), axis=1)
    return int(np.count_nonzero((np.abs(jump) > 1e-9) & ~kept))


@torch.no_grad()
def run_case(distribution: str, points: torch.Tensor, *, piecewise: bool) -> list[dict]:
    layer = make_spline_layer(piecewise=piecewise)
    parameter_count = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    grid = layer.get_buffer("_grid")[:, 0]
    original_grid = grid.numpy().copy()
    original_spline = BSpline(
        shifted_knots(original_grid, DEGREE),
        layer.coefficient_parameter[0, 0].numpy().copy(),
        DEGREE,
    )
    control = control_points(original_grid[0], original_grid[-1], 4096)
    before = layer(control).numpy()[:, 0]
    updated = layer.update_grid(points, debug=False)
    after = layer(control).numpy()[:, 0]
    coords = control.numpy()[:, 0]
    left, right = grid[0].item(), grid[-1].item()
    common = (coords >= left) & (coords <= right)
    unique_count = points.unique().numel()
    expected_status = "accepted" if unique_count > 1 else "unchanged"
    actual_status = layer.last_grid_update_status
    spacing = grid.diff()
    breakpoints = lost_breakpoints(original_grid, grid.numpy(), original_spline)
    valid_update = (
        bool(torch.isfinite(grid).all() and (spacing > 0).all())
        and bool(torch.isfinite(layer.coefficient_parameter).all())
        and bool(np.isfinite(after).all())
        and actual_status == expected_status
        and updated == (expected_status == "accepted")
    )

    result = []
    for domain, mask in (("original", np.ones(len(coords), dtype=bool)), ("common", common)):
        selected_before, selected_after = before[mask], after[mask]
        metrics = transfer_metrics(selected_before, selected_after)
        passed = valid_update
        if not updated:
            passed = passed and metrics["max_abs_error"] == 0
        elif not piecewise:
            passed = passed and metrics["max_abs_error"] <= 2e-11
        elif domain == "common":
            passed = (
                passed
                and metrics["relative_l2"] <= 0.02
                and metrics["max_abs_error"] <= 0.05 * np.max(np.abs(selected_before))
            )
        result.append(
            {
                "function": "piecewise_cubic" if piecewise else "affine",
                "architecture": "kan_spline",
                "degree": DEGREE,
                "intervals": INTERVALS,
                "parameters": parameter_count,
                "dtype": str(points.dtype).removeprefix("torch."),
                "control_seed": CONTROL_SEED,
                "distribution": distribution,
                "input_points": len(points),
                "unique_inputs": unique_count,
                "status": actual_status,
                "new_left": left,
                "new_right": right,
                "min_knot_spacing": spacing.min().item(),
                "lost_breakpoints": breakpoints,
                "control_domain": domain,
                "control_points": int(mask.sum()),
                **metrics,
                "passed": bool(passed),
            }
        )
    return result


def plot_transfer_errors(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = {
        "uniform": "Равномерная",
        "nonuniform": "Неравномерная",
        "repeated": "Повторы",
        "concentrated": "Узкий участок",
        "two_values": "Два значения",
        "constant": "Константа",
        "singleton": "Одна точка",
    }
    positions = np.arange(len(labels))
    figure, panels = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for panel, function, title in zip(
        panels,
        ("affine", "piecewise_cubic"),
        ("Аффинная функция", "Кусочно-кубический сплайн"),
        strict=True,
    ):
        for domain, label, marker, offset in (
            ("original", "Исходная область", "o", -0.10),
            ("common", "Пересечение областей", "x", 0.10),
        ):
            series = {
                row["distribution"]: row["relative_l2"]
                for row in rows
                if row["function"] == function and row["control_domain"] == domain
            }
            panel.plot(
                positions + offset,
                [series[name] for name in labels],
                linestyle="none",
                marker=marker,
                label=label,
            )
        panel.set_title(title)
        panel.set_xticks(positions, labels.values(), rotation=35, ha="right")
        panel.grid(axis="y", alpha=0.25)
    maximum_error = max(row["relative_l2"] for row in rows)
    panels[0].set_yscale("symlog", linthresh=1e-16)
    panels[0].set_ylim(-3e-17, max(1e-15, 2 * maximum_error))
    panels[0].set_ylabel("Относительная L2-ошибка")
    panels[1].legend()
    figure.suptitle("Ошибка переноса при обновлении B-сплайновой сетки")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="путь к отчёту, по умолчанию CSV пишется в stdout")
    parser.add_argument("--plot", type=Path, help="график ошибок переноса")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [
        row
        for distribution, points in update_batches().items()
        for piecewise in (False, True)
        for row in run_case(distribution, points, piecewise=piecewise)
    ]

    def write_rows(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if args.csv is None:
        write_rows(sys.stdout)
    else:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            write_rows(stream)
    if args.plot is not None:
        plot_transfer_errors(rows, args.plot)

    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
