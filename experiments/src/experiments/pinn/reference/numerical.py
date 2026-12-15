"""Численные эталоны: PyClaw и независимый конечный объём WENO5–HLLE."""

from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np

from experiments.pinn.reference.data import ReferenceData, cell_average
from experiments.pinn.reference.shallow_water import flux, velocity


def _weno(stencil):
    a, b, c, d, e = np.moveaxis(stencil, -1, 0)
    polynomials = np.stack((2 * a - 7 * b + 11 * c, -b + 5 * c + 2 * d, 2 * c + 5 * d - e)) / 6
    smoothness = 13 / 12 * np.stack((a - 2 * b + c, b - 2 * c + d, c - 2 * d + e)) ** 2
    smoothness += np.stack((a - 4 * b + 3 * c, b - d, 3 * c - 4 * d + e)) ** 2 / 4
    weights = np.array([0.1, 0.6, 0.3])[:, None, None] / (1e-6 + smoothness) ** 2
    return np.sum(weights * polynomials, axis=0) / weights.sum(axis=0)


def _wet(q):
    return np.isfinite(q).all() and np.all(q[..., 0] > 0)


def _rhs(q, dx, gravity, fixed):
    if fixed is None:
        ghosts = q[-3:], q[:3]
    else:
        ghosts = tuple(np.broadcast_to(state, (3, 2)) for state in fixed)
    extended = np.vstack((ghosts[0], q, ghosts[1]))
    windows = np.lib.stride_tricks.sliding_window_view(extended, 6, axis=0)
    left, right = _weno(windows[..., :5]), _weno(windows[..., :0:-1])
    valid = (left[:, 0] > 0) & (right[:, 0] > 0)
    left = np.where(valid[:, None], left, extended[2:-3])
    right = np.where(valid[:, None], right, extended[3:-2])
    ul, ur = velocity(left), velocity(right)
    cl, cr = np.sqrt(gravity * left[:, 0]), np.sqrt(gravity * right[:, 0])
    sl = np.minimum(0, np.minimum(ul - cl, ur - cr))
    sr = np.maximum(0, np.maximum(ul + cl, ur + cr))
    numerical_flux = (
        sr[:, None] * flux(left, gravity)
        - sl[:, None] * flux(right, gravity)
        + (sl * sr)[:, None] * (right - left)
    ) / (sr - sl)[:, None]
    return -np.diff(numerical_flux, axis=0) / dx, max(-float(sl.min()), float(sr.max()))


def _numpy_solve(edges, initial, times, gravity, fixed, cfl, cfl_max):
    q = initial.copy()
    time, steps, rejected = times[0], 0, 0
    dx = edges[1] - edges[0]
    frames = [q.copy()]
    for target in times[1:]:
        while time < target:
            rhs, speed = _rhs(q, dx, gravity, fixed)
            dt = min(cfl * dx / speed, target - time)
            for _ in range(20):
                stage1 = q + dt * rhs
                if _wet(stage1):
                    rhs1, speed1 = _rhs(stage1, dx, gravity, fixed)
                    stage2 = 0.75 * q + 0.25 * (stage1 + dt * rhs1)
                    if _wet(stage2):
                        rhs2, speed2 = _rhs(stage2, dx, gravity, fixed)
                        candidate = q / 3 + (2 / 3) * (stage2 + dt * rhs2)
                        if _wet(candidate) and dt * max(speed, speed1, speed2) / dx <= cfl_max:
                            break
                dt /= 2
                rejected += 1
            else:
                raise RuntimeError("WENO5–HLLE failed to complete a positive SSP33 step")
            if time + dt <= time:
                raise RuntimeError("numerical time step is below machine precision")
            q = candidate
            time = min(target, time + dt)
            steps += 1
        frames.append(q.copy())
    return np.array(frames), {"steps": steps, "rejected_steps": rejected}


def _pyclaw_solve(edges, initial, times, gravity, fixed, cfl, cfl_max):
    try:
        from clawpack import pyclaw, riemann
    except ImportError as error:
        raise RuntimeError(
            "install Clawpack with PyClaw and Riemann solvers in a separate environment"
        ) from error
    solver = pyclaw.SharpClawSolver1D(riemann.shallow_hlle_1D)
    solver.weno_order, solver.lim_type = 5, 2
    solver.time_integrator = "SSP33"
    solver.cfl_desired, solver.cfl_max = cfl, cfl_max

    def boundary(state):
        def fill(q_state, dim, t, qbc, auxbc, num_ghost):
            ghost_slice = slice(None, num_ghost) if state == 0 else slice(-num_ghost, None)
            qbc[:, ghost_slice] = fixed[state][:, None]

        return fill

    if fixed is None:
        solver.bc_lower[0] = solver.bc_upper[0] = pyclaw.BC.periodic
    else:
        solver.bc_lower[0] = solver.bc_upper[0] = pyclaw.BC.custom
        solver.user_bc_lower, solver.user_bc_upper = boundary(0), boundary(1)
    domain = pyclaw.Domain(pyclaw.Dimension(float(edges[0]), float(edges[-1]), len(edges) - 1))
    state = pyclaw.State(domain, 2)
    state.problem_data["grav"] = gravity
    state.q[:, :] = initial.T
    state.t = float(times[0])
    solution = pyclaw.Solution(state, domain)
    solver.setup(solution)
    frames = [solution.state.q.T.copy()]
    status = {}
    try:
        for target in times[1:]:
            status = solver.evolve_to_time(solution, float(target))
            if not np.isclose(solution.t, target, rtol=0, atol=1e-12) or not _wet(
                solution.state.q.T
            ):
                raise RuntimeError(f"PyClaw failed at t={target}: {status}")
            frames.append(solution.state.q.T.copy())
    finally:
        solver.teardown()
    return np.array(frames), {
        "steps": int(status.get("numsteps", 0)),
        "cfl_observed": float(status.get("cflmax", 0)),
    }


def numerical_reference(
    case, cells, times, *, backend="pyclaw", cfl=0.4, cfl_max=None, constant=None
):
    """Сохраняет заданные сечения средних по ячейкам. constant нужен для верификации."""
    if cfl_max is None:
        cfl_max = 1.25 * cfl
    times = np.asarray(times, dtype=np.float64)
    if (
        cells < 6
        or not 0 < cfl <= cfl_max <= 0.5
        or times.ndim != 1
        or not len(times)
        or times[0] != case.start[0]
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or times[-1] > case.end[0]
    ):
        raise ValueError("invalid resolution, CFL or output times")
    gravity = case.problem["gravity"]
    edges = np.linspace(case.start[1], case.end[1], cells + 1)
    periodic = case.problem["setup"]["boundary"]["_target_"].endswith(
        ".periodicBoundary.from_config"
    )
    fixed = None if periodic else case.initial(edges[[0, -1]])
    if constant is not None:
        initial = np.broadcast_to(constant, (cells, 2)).copy()
        if fixed is not None:
            fixed = np.broadcast_to(constant, (2, 2))
    elif case.fronts is not None:
        initial = cell_average(case, times[:1], edges, order=8, fronts=case.fronts)[0]
    else:

        def evaluate(points):
            return case.initial(points[..., 1])

        initial = cell_average(evaluate, times[:1], edges, order=8)[0]
    if not _wet(initial):
        raise ValueError("initial cell averages must be finite with positive depths")
    if backend == "numpy":
        solve, package = _numpy_solve, "numpy"
    elif backend == "pyclaw":
        solve, package = _pyclaw_solve, "clawpack"
    else:
        raise ValueError(f"unknown numerical backend: {backend}")
    start = perf_counter()
    q, stats = solve(edges, initial, times, gravity, fixed, cfl, cfl_max)
    elapsed = perf_counter() - start
    try:
        package_version = version(package)
    except PackageNotFoundError:
        package_version = "unknown"
    config = {
        "backend": backend,
        "package": package,
        "version": package_version,
        "reconstruction": "WENO5",
        "riemann": "HLLE",
        "integrator": "SSP33",
        "cfl_desired": cfl,
        "cfl_max": cfl_max,
        "initial_quadrature": 8,
        "elapsed_seconds": elapsed,
        **stats,
    }
    metadata = {
        "problem": case.problem,
        "representation": "cell_average",
        "dtype": "float64",
        "resolution": cells,
        "method": "finite volume",
        "error_estimation": "nested conservative restriction and CFL comparison",
    }
    if constant is not None:
        metadata["constant_verification_state"] = list(constant)
    return ReferenceData(times, (edges[:-1] + edges[1:]) / 2, q, metadata, config, edges)
