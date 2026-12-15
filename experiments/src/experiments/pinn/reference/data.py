"""Операции над контрольными сетками, ошибки и хранение HDF5."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np


def quadrature(edges, order):
    edges = np.asarray(edges, dtype=np.float64)
    if not isinstance(order, (int, np.integer)) or isinstance(order, bool) or order < 1:
        raise ValueError("quadrature order must be a positive integer")
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("quadrature requires finite, strictly increasing cell edges")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    if (
        nodes.shape != (order,)
        or weights.shape != (order,)
        or not np.isfinite(nodes).all()
        or np.any(abs(nodes) > 1)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or not np.isclose(weights.sum(), 2, atol=32 * np.finfo(float).eps, rtol=0)
    ):
        raise ValueError("invalid Gauss–Legendre nodes or weights")
    half = np.diff(edges) / 2
    return edges[:-1, None] + half[:, None] * (nodes + 1), weights / 2


def metric_values(mae, mse, reference_mae, reference_mse, maximum, zero_tolerance):
    """Общие формулы по нормированным первым и вторым моментам."""
    norms = (reference_mae, np.sqrt(reference_mse))
    relative = [
        float(error / norm) if norm > zero_tolerance else None
        for error, norm in zip((mae, np.sqrt(mse)), norms, strict=True)
    ]
    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "relative_l1": relative[0],
        "relative_l2": relative[1],
        "max_abs_error": float(maximum),
    }


def cell_average(evaluate, times, edges, order=8, fronts=None):
    """Средние точечной функции. Интервалы интегрирования разделяются в fronts(t)."""
    if fronts is None:
        x, weights = quadrature(edges, order)
        t, x = np.broadcast_arrays(np.asarray(times)[:, None, None], x)
        return np.einsum("tnkc,k->tnc", evaluate(np.stack((t, x), axis=-1)), weights)
    results = []
    for t in times:
        splits = np.unique(np.r_[edges, np.clip(fronts(t), edges[0], edges[-1])])
        x, weights = quadrature(splits, order)
        points = np.stack((np.full_like(x, t), x), axis=-1)
        integral = np.einsum("nkc,k,n->nc", evaluate(points), weights, np.diff(splits))
        indices = np.searchsorted(splits, edges[:-1])
        results.append(np.add.reduceat(integral, indices, axis=0) / np.diff(edges)[:, None])
    return np.stack(results)


def restrict(fine, ratio=2):
    if ratio < 1 or fine.shape[-2] % ratio:
        raise ValueError("fine grid must contain an integer number of children per coarse cell")
    return fine.reshape(*fine.shape[:-2], -1, ratio, fine.shape[-1]).mean(axis=-2)


def node_weights(nodes):
    if len(nodes) == 1:
        return np.ones(1)
    half = np.diff(nodes) / 2
    return np.r_[half, 0] + np.r_[0, half]


def errors(prediction, reference, weights):
    """Взвешенные MAE, L2 и Linf отдельно для каждой компоненты."""
    prediction, reference, weights = map(np.asarray, (prediction, reference, weights))
    if prediction.shape != reference.shape or prediction.shape[:-1] != weights.shape:
        raise ValueError("incompatible values and weights")
    if not (
        np.isfinite(prediction).all()
        and np.isfinite(reference).all()
        and np.isfinite(weights).all()
        and np.all(weights > 0)
    ):
        raise ValueError("comparison requires finite values and positive weights")
    axes = tuple(range(weights.ndim))
    diff = abs(prediction - reference)
    w = weights[..., None] / weights.sum()
    moments = (
        np.sum(w * diff, axis=axes),
        np.sum(w * diff**2, axis=axes),
        np.sum(w * abs(reference), axis=axes),
        np.sum(w * reference**2, axis=axes),
        np.max(diff, axis=axes),
    )
    rows = [metric_values(*row, np.finfo(float).eps) for row in zip(*moments, strict=True)]
    return [
        {
            "mae": row["mae"],
            "max_abs": row["max_abs_error"],
            "absolute_l2": row["rmse"],
            "relative_l2": row["relative_l2"],
        }
        for row in rows
    ]


@dataclass(frozen=True)
class ReferenceData:
    t: np.ndarray
    x: np.ndarray
    q: np.ndarray
    metadata: dict
    solver_config: dict
    x_edges: np.ndarray | None = None
    convergence: dict = field(default_factory=dict)
    error_estimate: dict | None = None

    def __post_init__(self):
        components = self.metadata["problem"]["components"]
        if self.q.shape != (len(self.t), len(self.x), len(components)):
            raise ValueError("q must have shape (time, space, components)")
        for axis in (self.t, self.x):
            if (
                axis.ndim != 1
                or not len(axis)
                or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)
            ):
                raise ValueError("reference axes must be finite, nonempty and strictly increasing")
        if not np.isfinite(self.q).all() or ("h" in components and np.any(self.q[..., 0] <= 0)):
            raise ValueError("reference must be finite and wet")
        if self.metadata["representation"] == "cell_average":
            if self.x_edges is None or self.x_edges.shape != (len(self.x) + 1,):
                raise ValueError("cell averages require n+1 edges")
            if not np.isfinite(self.x_edges).all() or np.any(np.diff(self.x_edges) <= 0):
                raise ValueError("cell edges must be finite and increasing")
            if not np.allclose(self.x, (self.x_edges[:-1] + self.x_edges[1:]) / 2):
                raise ValueError("x must contain cell centers")
        elif self.metadata["representation"] != "point" or self.x_edges is not None:
            raise ValueError("inconsistent spatial representation")

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "x") as file:
            file.attrs["schema_version"] = 1
            for key in ("t", "x", "q", "x_edges"):
                value = getattr(self, key)
                if value is not None:
                    file.create_dataset(key, data=value)
            for key in ("metadata", "solver_config", "convergence", "error_estimate"):
                file.create_dataset(key, data=json.dumps(getattr(self, key), allow_nan=False))

    @classmethod
    def load(cls, path, *, expected_problem):
        with h5py.File(path, "r") as file:
            if file.attrs.get("schema_version") != 1:
                raise ValueError("unsupported reference schema")
            metadata = json.loads(file["metadata"][()])
            if metadata["problem"] != expected_problem:
                raise ValueError(
                    "stored reference is incompatible with the current physical configuration"
                )
            return cls(
                t=file["t"][()],
                x=file["x"][()],
                q=file["q"][()],
                x_edges=file["x_edges"][()] if "x_edges" in file else None,
                metadata=metadata,
                solver_config=json.loads(file["solver_config"][()]),
                convergence=json.loads(file["convergence"][()]),
                error_estimate=json.loads(file["error_estimate"][()]),
            )
