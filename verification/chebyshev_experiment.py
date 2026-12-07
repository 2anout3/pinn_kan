"""Сравнивает базис Чебышёва, нормализацию и производные с SciPy."""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

from pinn_networks.kan.cheby.cheby import ChebyKANLayer, chebyshev_basis
from verification.chebyshev_reference import (
    basis_reference,
    basis_tolerance,
    derivative_absolute_tolerance,
    derivative_reference,
    normalize_reference,
    sample_points,
)


def errors(actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float):
    difference = np.abs(actual - reference)
    budget = atol + rtol * np.abs(reference)
    return (
        float(difference.max()),
        float(np.sqrt(np.mean(difference**2))),
        float(np.max(difference / budget)),
    )


@torch.no_grad()
def run_case(kind: str, degree: int, dtype: np.dtype, count: int) -> dict[str, object]:
    if kind in ("affine", "tanh"):
        boundary = np.array([[-2], [4]], dtype=dtype) if kind == "affine" else None
        start, end = (-5, 7) if kind == "affine" else (-24, 24)
        points = np.linspace(start, end, count, dtype=dtype)[:, None]
        x = torch.from_numpy(points)
        layer = ChebyKANLayer(1, degree + 1, degree, input_boundary=boundary, dtype=x.dtype)
        layer.coefficients.copy_(torch.eye(degree + 1, dtype=x.dtype)[None])
        values, derivatives = torch.func.jvp(layer, (x,), (torch.ones_like(x),))
        normalized, chain_factor = normalize_reference(points[:, 0], boundary)
    else:
        points = sample_points(kind, dtype, count)
        x = torch.from_numpy(points)
        values, derivatives = torch.func.jvp(
            lambda z: chebyshev_basis(z, degree), (x,), (torch.ones_like(x),)
        )
        normalized, chain_factor = points, np.ones_like(points)

    tolerance = basis_tolerance(dtype, degree)
    value_atol = tolerance
    if kind == "tanh":
        # Округление аргумента tanh усиливается производной |T'_n| <= n².
        value_atol += degree**2 * float(np.finfo(dtype).eps)
    derivative_atol = derivative_absolute_tolerance(dtype, degree)
    max_abs, rms, scaled = errors(
        values.numpy(), basis_reference(normalized, degree), value_atol, tolerance
    )
    max_derivative_abs, derivative_rms, derivative_scaled = errors(
        derivatives.numpy(),
        derivative_reference(normalized, degree) * chain_factor[..., None],
        derivative_atol,
        tolerance,
    )
    return {
        "dtype": np.dtype(dtype).name,
        "degree": degree,
        "case": kind,
        "points": len(points),
        "max_abs_error": max_abs,
        "rms_error": rms,
        "max_error_over_tolerance": scaled,
        "derivative_max_abs_error": max_derivative_abs,
        "derivative_rms_error": derivative_rms,
        "derivative_max_error_over_tolerance": derivative_scaled,
        "value_atol": value_atol,
        "derivative_atol": derivative_atol,
        "rtol": tolerance,
        "passed": bool(scaled <= 1 and derivative_scaled <= 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="путь к отчёту, по умолчанию CSV пишется в stdout")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = itertools.product(
        ("uniform", "random", "endpoints", "outside", "affine", "tanh"),
        (0, 1, 2, 4, 8, 16, 32),
        (np.float32, np.float64),
    )
    rows = [run_case(*case, count=2049) for case in cases]

    def write_rows(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if args.csv is None:
        write_rows(sys.stdout)
    else:
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            write_rows(stream)

    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
