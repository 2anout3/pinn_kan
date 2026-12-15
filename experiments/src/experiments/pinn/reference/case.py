"""Сборка эталона из фактических параметров Hydra."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from experiments.pinn import nodes
from experiments.pinn.build import make
from experiments.pinn.ops import TargetConditionProducer
from experiments.pinn.reference.burgers import PiecewiseAffine, burgers_sine
from experiments.pinn.reference.shallow_water import DamBreak, stationary_jump
from experiments.pinn.reference.transport import transport

type Solution = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ReferenceCase:
    problem: dict
    initial: Callable[[np.ndarray], np.ndarray]
    solve: Solution | None
    method: str
    details: dict
    fronts: Callable[[float], np.ndarray] | None = None

    @property
    def start(self):
        return self.problem["start"]

    @property
    def end(self):
        return self.problem["end"]

    def __call__(self, points):
        """Принимает (..., 2) с осями (t,x), возвращает (..., components) в float64."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != 2 or not np.isfinite(points).all():
            raise ValueError("expected finite (..., 2) points ordered as (t, x)")
        if np.any(points < self.start) or np.any(points > self.end):
            raise ValueError("points outside configured space-time domain")
        if self.solve is None:
            raise ValueError("numerical reference is available as time slices of cell averages")
        t, x = points.reshape(-1, 2).T
        result = np.empty((len(t), len(self.problem["components"])))
        zero = t == self.start[0]
        if np.any(zero):
            result[zero] = self.initial(x[zero])
        if np.any(~zero):
            result[~zero] = self.solve(t[~zero] - self.start[0], x[~zero])
        return result.reshape(*points.shape[:-1], result.shape[-1])


def compose_case(name: str, overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_module(config_module="experiments.pinn.conf", version_base=None):
        return compose(name, overrides=overrides or [])


def _factory(section: DictConfig) -> str:
    return section["_target_"].split(".")[-2]


def _target(section, time):
    operation = make(section)
    if not isinstance(operation, TargetConditionProducer):
        raise ValueError("expected an explicit initial or boundary target")

    def target(x):
        x = np.asarray(x, dtype=np.float64)
        points = np.stack((np.full_like(x, time), x), axis=-1)
        return operation.target(torch.from_numpy(points)).numpy()

    return target


def _pieces(profile, left, right, periodic, exterior):
    if profile == "hatInitial":
        a, b = nodes.HAT_LEFT, nodes.HAT_RIGHT
        cuts = (a, (a + b) / 2, b)
        slopes, constants = (0, 1, -1, 0), (0, -a, b, 0)
    elif profile == "stepInitial":
        cuts = (nodes.STEP_LEFT, nodes.STEP_RIGHT)
        slopes, constants = (0, 0, 0), (nodes.STEP_LOW, nodes.STEP_HIGH, nodes.STEP_LOW)
    else:
        raise ValueError(f"unsupported piecewise Burgers profile {profile}")
    edges = [left, *(cut for cut in cuts if left < cut < right), right]
    indices = np.searchsorted(cuts, (np.array(edges[:-1]) + edges[1:]) / 2)
    slopes, constants = np.asarray(slopes)[indices], np.asarray(constants)[indices]
    if not periodic:
        edges = [-np.inf, *edges, np.inf]
        slopes, constants = np.r_[0, slopes, 0], np.r_[exterior, constants, exterior]
    return PiecewiseAffine(edges, slopes, constants, periodic=periodic)


def _scalar(solution, t, x):
    return solution(t, x)[..., None]


def build_case(name: str, cfg: DictConfig) -> ReferenceCase:
    pde, profile, boundary = (_factory(cfg[key]) for key in ("pde", "initial", "boundary"))
    start, end = list(cfg.domain.start), list(cfg.domain.end)
    if not len(start) == len(end) == 2 or not np.all(np.asarray(start) < end):
        raise ValueError("expected a finite rectangular (t,x) domain")
    if not np.isfinite([start, end]).all():
        raise ValueError("non-finite domain")
    left, right = start[1], end[1]
    initial = _target(cfg.initial, start[0])
    periodic = boundary == "periodicBoundary"
    problem = {
        "task": name,
        "equation": {
            "burgersPDE": "burgers",
            "transportPDE": "transport",
            "shallowWaterPDE": "shallow_water",
        }[pde],
        "profile": profile,
        "start": start,
        "end": end,
        "components": ["h", "q"] if pde == "shallowWaterPDE" else ["u"],
        "coordinates": ["t", "x"],
        "setup": {
            key: OmegaConf.to_container(cfg[key], resolve=True)
            for key in ("pde", "initial", "boundary")
        },
    }
    if pde in ("transportPDE", "burgersPDE"):
        if not periodic and boundary != "constantBoundary":
            raise ValueError("scalar references require constant or periodic boundary data")
        exterior = 0.0 if periodic else float(cfg.boundary.value)
        if pde == "transportPDE":
            if profile not in ("sineInitial", "hatInitial", "stepInitial"):
                raise ValueError(f"unsupported transport profile {profile}")
            speed = cfg.pde.get("speed", None)
            problem["velocity"] = "cos(pi*x)" if speed is None else float(speed)
            solver = partial(
                transport,
                initial=lambda x: initial(x)[..., 0],
                speed=speed,
                left=left,
                right=right,
                periodic=periodic,
                inflow=exterior,
            )
            details = {
                "boundary": "periodic" if periodic else "inflow only; outflow uses interior trace",
                "step_at_t0": "closed interval as in model configuration",
            }
            return ReferenceCase(
                problem, initial, partial(_scalar, solver), "characteristics", details
            )
        if profile == "sineInitial":
            if periodic:
                periods = (right - left) * nodes.SINE_WAVENUMBER / (2 * np.pi)
                if not np.isclose(periods, round(periods), rtol=0, atol=1e-12):
                    raise ValueError("periodic sine must fit an integer number of periods")
            elif not (
                exterior == 0
                and all(np.isclose((edge - 1) % 2, 0, rtol=0, atol=1e-12) for edge in (left, right))
            ):
                raise ValueError("fixed sine requires zero values at odd integer boundaries")
            solver = partial(
                burgers_sine, amplitude=nodes.SINE_AMPLITUDE, wavenumber=nodes.SINE_WAVENUMBER
            )
            details = {"breaking_time": 1 / abs(nodes.SINE_AMPLITUDE * nodes.SINE_WAVENUMBER)}
        else:
            solver = _pieces(profile, left, right, periodic, exterior)
            details = {
                "boundary": "periodic" if periodic else "constant exterior states, entropy traces"
            }
        return ReferenceCase(
            problem,
            initial,
            partial(_scalar, solver),
            "Hopf–Lax",
            details | {"shock_value": "largest minimizer"},
        )

    gravity = float(cfg.pde.gravity)
    problem["gravity"] = gravity
    if profile == "shallowWaveInitial" and periodic:
        if not np.isclose(cfg.initial.spaceEnd - cfg.initial.spaceStart, right - left):
            raise ValueError("shallow wave initial period must match the domain length")
        return ReferenceCase(problem, initial, None, "finite volume", {"boundary": "periodic"})
    valid_boundary = {
        "damBreakInitial": "damBreakBoundary",
        "hydraulicJumpInitial": "hydraulicJumpBoundary",
    }
    if boundary != valid_boundary.get(profile):
        raise ValueError("unsupported shallow-water initial/boundary combination")
    position = float(cfg.initial.position)
    if not left < position < right:
        raise ValueError("Riemann jump must be strictly inside the domain")
    expected = initial(np.array([left, right]))
    if not np.array_equal(expected, _target(cfg.boundary, start[0])(np.array([left, right]))):
        raise ValueError("boundary states do not match initial states")
    if profile == "damBreakInitial":
        solver = DamBreak(gravity, position, *expected[:, 0])
        arrival = solver.boundary_arrival(left, right)
        if end[0] - start[0] >= arrival:
            raise ValueError(
                "Dam break waves reach fixed boundaries; whole-line solution is invalid"
            )
        details = {
            "middle_depth": solver.middle_depth,
            "middle_velocity": solver.middle_velocity,
            "speeds": list(solver.speeds),
            "boundary_arrival": arrival,
        }
        return ReferenceCase(
            problem,
            initial,
            solver,
            "exact Riemann",
            details,
            lambda t: solver.fronts(t - start[0]),
        )
    froude, energy_jump = stationary_jump(*expected, gravity)
    return ReferenceCase(
        problem,
        initial,
        lambda t, x: initial(x),
        "stationary shock",
        {"froude": froude.tolist(), "energy_flux_jump": energy_jump},
        lambda t: np.array([position]),
    )
