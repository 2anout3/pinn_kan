"""Сравнивает значения B-сплайнов с SciPy на плотных сетках без обучения."""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

from pinn_networks.kan.bsplines.bsplines import MultiBSplines
from verification.bspline_reference import (
    basis_reference,
    basis_tolerance,
    probe_points,
    shifted_knots,
)


def run_case(degree, node_count, spacing, dtype, points_per_interval):
    positions = np.linspace(0, 1, node_count)
    if spacing == "nonuniform":
        positions = positions**2
    nodes = (-2 + 5 * positions).astype(dtype)
    fractions = (np.arange(points_per_interval) + 0.5) / points_per_interval
    interior = nodes[:-1, None] + np.diff(nodes)[:, None] * fractions
    points = np.unique(np.concatenate((probe_points(nodes), interior.ravel().astype(dtype))))

    basis = MultiBSplines(torch.from_numpy(nodes), degree)
    actual = basis.get_bvalues(torch.from_numpy(points)).numpy().T.astype(np.float64)
    expected = basis_reference(shifted_knots(nodes, degree), degree)(points)
    error = actual - expected
    max_error = np.max(np.abs(error))
    partition_error = np.max(np.abs(actual.sum(axis=1) - 1))
    min_basis_value = np.min(actual)
    tolerance = basis_tolerance(dtype)

    return {
        "dtype": np.dtype(dtype).name,
        "degree": degree,
        "nodes": node_count,
        "spacing": spacing,
        "points": len(points),
        "max_abs_error": max_error,
        "rms_error": np.sqrt(np.mean(error**2)),
        "max_partition_error": partition_error,
        "min_basis_value": min_basis_value,
        "tolerance": tolerance,
        "passed": bool(
            np.isfinite(actual).all()
            and max_error <= tolerance
            and partition_error <= tolerance
            and min_basis_value >= -tolerance
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="путь к отчёту, по умолчанию CSV пишется в stdout")
    parser.add_argument("--points-per-interval", type=int, default=32)
    args = parser.parse_args()
    if args.points_per_interval < 1:
        parser.error("--points-per-interval must be positive")

    torch.set_num_threads(1)
    cases = itertools.product(
        (0, 1, 2, 3, 5, 7), (2, 5, 12, 33), ("uniform", "nonuniform"), (np.float32, np.float64)
    )
    rows = [run_case(*case, args.points_per_interval) for case in cases]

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
