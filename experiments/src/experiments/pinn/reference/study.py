"""Верификация численного метода и исследование сходимости."""

from dataclasses import replace

import numpy as np

from experiments.pinn.reference.case import build_case, compose_case
from experiments.pinn.reference.data import cell_average, errors, node_weights, restrict
from experiments.pinn.reference.numerical import numerical_reference
from experiments.pinn.reference.shallow_water import flux, invariants


def compare_arrays(prediction, reference, times, edges):
    dx = np.diff(edges)
    return {
        "global": errors(prediction, reference, node_weights(times)[:, None] * dx[None, :]),
        "slices": [errors(p, r, dx) for p, r in zip(prediction, reference, strict=True)],
    }


def verification(backend, cfl, resolutions):
    rows = []
    for name in ("constant", "dam_break", "hydr_jump"):
        task = "shallow" if name == "constant" else name
        case = build_case(task, compose_case(task))
        t = np.linspace(case.start[0], case.end[0], 3)
        constant = (2.0, 0.5) if name == "constant" else None
        for n in resolutions:
            run = numerical_reference(case, n, t, backend=backend, cfl=cfl, constant=constant)
            edges = run.x_edges
            exact = (
                np.broadcast_to(constant, run.q.shape)
                if constant is not None
                else cell_average(case, t, edges, fronts=case.fronts)
            )
            conserved = invariants(run.q, edges, case.problem["gravity"])
            boundary_balance = np.zeros(2)
            if constant is None:
                fl, fr = flux(case.initial(edges[[0, -1]]), case.problem["gravity"])
                boundary_balance = fl - fr
            balance_residual = (
                conserved[:, :2] - conserved[0, :2] - (t - t[0])[:, None] * boundary_balance
            )
            row = {
                "case": name,
                "cells": n,
                "times": t.tolist(),
                "solver": run.solver_config,
                "metrics": compare_arrays(run.q, exact, t, edges),
                "boundary_balance_max_abs": abs(balance_residual).max(axis=0).tolist(),
            }
            if name == "dam_break":
                exact_front = case.fronts(t[-1])[-1]
                observed_front = _front(run.q[-1, :, 0], edges, periodic=False)
                row["shock_location_absolute_error"] = abs(exact_front - observed_front)
            rows.append(row)
    return rows


def _front(depth, edges, *, periodic):
    slopes = np.diff(depth, append=depth[0]) if periodic else np.diff(depth)
    # Измеряем координату наиболее крутого фронта по глубине.
    return float(edges[1:][np.argmax(abs(slopes))])


def _spatial_pair(coarse, fine, after_breaking):
    ratio = len(fine.x) // len(coarse.x)
    if (
        ratio != 2
        or not np.array_equal(coarse.t, fine.t)
        or not np.allclose(coarse.x_edges, fine.x_edges[::ratio])
    ):
        raise ValueError(
            "spatial study requires nested factor-two grids and identical output times"
        )
    projected = compare_arrays(coarse.q, restrict(fine.q, ratio), coarse.t, coarse.x_edges)
    unprojected = compare_arrays(np.repeat(coarse.q, ratio, axis=1), fine.q, fine.t, fine.x_edges)
    domain = fine.x_edges[-1] - fine.x_edges[0]
    positions = []
    for t, first, second in zip(fine.t, coarse.q, fine.q, strict=True):
        if t > after_breaking:
            a = _front(first[:, 0], coarse.x_edges, periodic=True)
            b = _front(second[:, 0], fine.x_edges, periodic=True)
            positions.append(
                {
                    "time": float(t),
                    "coarse": a,
                    "fine": b,
                    "periodic_difference": abs((a - b + domain / 2) % domain - domain / 2),
                }
            )
    return {
        "coarse": len(coarse.x),
        "fine": len(fine.x),
        "restricted": projected,
        "piecewise_constant": unprojected,
        "dominant_front": positions,
    }


def _estimate(pairs, pre_shock_index):
    """Ричардсон только на гладком сечении и при согласованных порядках."""
    result = {
        "full_interval": None,
        "reason": "shock and varying orders prevent reliable Richardson bounds",
        "smooth_slice_index": pre_shock_index,
        "smooth_slice": [],
    }
    if pre_shock_index is None or len(pairs) < 3:
        return result
    for component in range(2):
        d = [
            row["restricted"]["slices"][pre_shock_index][component]["relative_l2"] for row in pairs
        ]
        if any(e is None or e <= 50 * np.finfo(float).eps for e in d[-3:]):
            result["smooth_slice"].append(None)
            continue
        orders = np.log2(np.asarray(d[-3:-1]) / d[-2:])
        reliable = np.all(orders > 0.5) and abs(orders[1] - orders[0]) <= 0.5
        result["smooth_slice"].append(
            {
                "orders": orders.tolist(),
                "richardson": float(d[-1] / (2 ** orders[-1] - 1)) if reliable else None,
            }
        )
    return result


def convergence_study(case, cells, times, *, backend, cfl):
    if len(cells) < 3 or any(b != 2 * a for a, b in zip(cells[:-1], cells[1:], strict=True)):
        raise ValueError("provide at least three nested factor-two resolutions")
    configurations = [numerical_reference(case, n, times, backend=backend, cfl=cfl) for n in cells]
    finest = configurations[-1]
    slower = numerical_reference(case, cells[-1], times, backend=backend, cfl=cfl / 2)
    # Для штатной простой волны v=2 sin(kx+phi), lambda_+=5+3 sin(kx+phi).
    breaking_time = case.start[0] + (case.end[1] - case.start[1]) / (6 * np.pi)
    spatial = [
        _spatial_pair(a, b, breaking_time)
        for a, b in zip(configurations[:-1], configurations[1:], strict=True)
    ]
    pre_shock = np.flatnonzero((finest.t > finest.t[0]) & (finest.t < breaking_time))
    estimate = _estimate(spatial, int(pre_shock[-1]) if len(pre_shock) else None)
    estimate["observed_relative_l2"] = [
        row["relative_l2"] for row in spatial[-1]["restricted"]["global"]
    ]
    diagnostics = []
    for run in configurations:
        integral = invariants(run.q, run.x_edges, case.problem["gravity"])
        diagnostics.append(
            {
                "cells": len(run.x),
                "times": run.t.tolist(),
                "mass_momentum_energy": integral.tolist(),
                "mass_momentum_max_abs_drift": abs(integral[:, :2] - integral[0, :2])
                .max(axis=0)
                .tolist(),
                "energy_max_increase": float(np.max(integral[:, 2] - integral[0, 2])),
                "energy_max_step_increase": float(np.max(np.r_[0, np.diff(integral[:, 2])])),
                "min_depth": float(run.q[..., 0].min()),
                "solver": run.solver_config,
            }
        )
    result = {
        "resolutions": list(cells),
        "times": finest.t.tolist(),
        "breaking_time": breaking_time,
        "spatial": spatial,
        "temporal": {
            "metrics": compare_arrays(finest.q, slower.q, finest.t, finest.x_edges),
            "smaller_cfl_solver": slower.solver_config,
        },
        "conservation": diagnostics,
    }
    return configurations, replace(finest, convergence=result, error_estimate=estimate)
