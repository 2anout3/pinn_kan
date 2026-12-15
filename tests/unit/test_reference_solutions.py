import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from experiments.pinn.reference.burgers import PiecewiseAffine, burgers_sine, sine_candidates
from experiments.pinn.reference.case import build_case, compose_case
from experiments.pinn.reference.data import ReferenceData, cell_average, errors, restrict
from experiments.pinn.reference.numerical import numerical_reference
from experiments.pinn.reference.shallow_water import flux, invariants, stationary_jump, velocity
from experiments.pinn.reference.transport import cosine_foot, transport


@pytest.mark.parametrize("task", ["transport", "burgers"])
@pytest.mark.parametrize("profile", ["sine", "hat", "step"])
def test_configured_scalar_initial_data_and_batch_shapes(task, profile):
    case = build_case(task, compose_case(task, [f"initial={profile}"]))
    x = np.linspace(case.start[1], case.end[1], 23)
    times = np.array([case.start[0], case.end[0]])
    t_grid, x_grid = np.meshgrid(times, x, indexing="ij")
    values = case(np.stack((t_grid, x_grid), axis=-1))
    assert values.shape == (2, 23, 1) and values.dtype == np.float64
    np.testing.assert_array_equal(values[0], case.initial(x))
    assert np.isfinite(values).all()
    with pytest.raises(ValueError, match="outside"):
        case([case.end[0] + 0.01, x[0]])
    assert case(np.empty((0, 2))).shape == (0, 1)


@pytest.mark.parametrize(("speed", "expected"), [(1, [7, 2]), (-1, [1, 7]), (0, [0, 3])])
def test_constant_transport_inflow_and_zero_speed(speed, expected):
    result = transport(
        np.ones(2), np.array([0.0, 3.0]), lambda x: x, speed=speed,
        left=0, right=3, inflow=7,
    )
    np.testing.assert_array_equal(result, expected)


def test_transport_periodic_shift_and_mass_of_discontinuous_profile():
    def step(x):
        return np.where((x >= 0.25) & (x <= 0.5), 2.0, 0.5)

    x = np.arange(256) / 256
    t = np.full_like(x, 0.125)
    result = transport(t, x, step, speed=1, left=0, right=1, periodic=True)
    np.testing.assert_array_equal(result, np.roll(step(x), 32))
    np.testing.assert_array_equal(result.sum(), step(x).sum())


def test_cosine_transport_foot_against_characteristic_ode():
    x = np.array([-1.2, -0.5, 0.2, 0.5, 0.9, 2.4, 5.6])
    time = 1.7
    oracle = solve_ivp(
        lambda t, y: -np.cos(np.pi*y), (0, time), x, atol=1e-13, rtol=1e-13
    ).y[:, -1]
    np.testing.assert_allclose(cosine_foot(np.full_like(x, time), x), oracle, atol=2e-12, rtol=0)


def test_configured_transport_outflow_conflict():
    hat = build_case("transport", compose_case("transport"))
    sine = build_case("transport", compose_case("transport", ["initial=sine"]))
    assert hat([2, 6])[0] == 0
    assert abs(sine([2, 6])[0]) > 0.9


def test_sine_finds_global_minimum_after_characteristics_cross():
    time = 0.7
    candidates = sine_candidates(time, 0, -1, np.pi)
    roots = candidates[np.isclose(candidates - time*np.sin(np.pi*candidates), 0, atol=1e-13)]
    assert len(np.unique(roots)) == 3
    y = brentq(lambda y: y-time*math.sin(math.pi*y), 0.1, 0.9)
    np.testing.assert_allclose(burgers_sine(np.array([time]), np.zeros(1), -1, np.pi), [-y/time], atol=2e-14)
    x = np.linspace(-1, 1, 251)
    for time in (0.1, 1/np.pi, time, 1.0):
        result = burgers_sine(np.full_like(x, time), x, -1, np.pi)
        assert np.all(abs(result) <= 1)
        assert np.all(np.diff(result) <= np.diff(x)/time + 1e-12)
        if time < 1/np.pi:
            np.testing.assert_allclose(result, -np.sin(np.pi*(x-time*result)), atol=2e-14)
    np.testing.assert_array_equal(
        burgers_sine(np.ones(2), np.array([0.0, 0.2]), 0, np.pi, offset=2), [2, 2],
    )


@pytest.mark.parametrize(("branches", "expected"), [([2, 0], [2, 2, 0, 0]), ([0, 2], [0, 0.5, 1, 2])])
def test_hopf_lax_matches_single_riemann_problem(branches, expected):
    profile = PiecewiseAffine([-np.inf, 0, np.inf], [0, 0], branches)
    x = np.array([-0.5, 0.25, 0.5, 1.5])
    np.testing.assert_allclose(profile(np.full_like(x, 0.5), x), expected, atol=1e-14)
    np.testing.assert_allclose(profile.primitive([-1e-12, 1e-12]), [0, 0], atol=2e-12)


def test_hopf_lax_periodic_nonzero_mean_and_flat_polynomial():
    profile = PiecewiseAffine([0, 1, 2], [1, -1], [0, 2], periodic=True)
    x = (np.arange(4096)+0.5) / 2048
    np.testing.assert_allclose(profile.primitive(x+4), profile.primitive(x)+2, atol=2e-15)
    for time in (0.4, 1, 1.7, 4):
        u = profile(np.full_like(x, time), x)
        np.testing.assert_allclose(profile(np.full_like(x, time), x+2), u, atol=2e-13)
        assert np.all((u >= 0) & (u <= 1))
        assert np.all(np.diff(u) <= np.diff(x)/time + 2e-13)
        # Ступень пересекает не более одной ячейки, масса оценивается средними точками.
        assert abs(2*u.mean() - profile.mass) <= 2/len(x)


def test_configured_burgers_hat_and_step_on_actual_domain():
    hat = build_case("burgers", compose_case("burgers", ["initial=hat"]))
    step = build_case("burgers", compose_case("burgers", ["initial=step"]))
    points = [[0.5, -1], [0.5, -0.9], [0.5, 0.2], [0.5, 1]]
    np.testing.assert_allclose(hat(points)[:, 0], 0, atol=1e-15)
    np.testing.assert_allclose(step(points)[:, 0], [0, 0.2, 0.5, 0.5], atol=2e-15)
    assert step([0, 1])[0] == 2


def test_dam_break_shock_rarefaction_and_boundary_compatibility():
    case = build_case("dam_break", compose_case("dam_break"))
    g = case.problem["gravity"]
    depth, v = (case.details[key] for key in ("middle_depth", "middle_velocity"))
    head, tail, shock = case.details["speeds"]
    h_l, h_r = case.initial(np.asarray([0.0, 2.0]))[:, 0]
    upstream, downstream = np.array([depth, depth*v]), np.array([h_r, 0])
    np.testing.assert_allclose(flux(upstream, g)-flux(downstream, g), shock*(upstream-downstream), atol=2e-13)
    assert head < tail < shock and math.sqrt(g*h_r) < shock < v+math.sqrt(g*depth)
    assert case.end[0] < case.details["boundary_arrival"]
    at_boundaries = case([[0.2, 0], [0.2, 2]])
    np.testing.assert_array_equal(at_boundaries, case.initial(np.array([0, 2])))
    with pytest.raises(ValueError, match="reach fixed boundaries"):
        build_case("dam_break", compose_case("dam_break", ["domain.end=[0.4,2]"]))
    edges = np.linspace(0, 2, 17)
    t = np.array([0, 0.07, 0.2])
    averages = cell_average(case, t, edges, fronts=case.fronts)
    np.testing.assert_allclose(invariants(averages, edges, g)[:, 0], h_l+h_r, atol=3e-14)


def test_hydraulic_jump_stationarity_and_entropy():
    case = build_case("hydr_jump", compose_case("hydr_jump"))
    points = np.array([[-1.0], [0.0], [1.0]])
    values = case(np.c_[np.full(3, 40.0), points])
    np.testing.assert_allclose(values[:, 0], [1, 2, 2], atol=0, rtol=0)
    np.testing.assert_allclose(values[:, 1], np.sqrt(30), atol=0, rtol=0)
    assert case.details["froude"][0] > 1 > case.details["froude"][1]
    assert case.details["energy_flux_jump"] < 0
    np.testing.assert_allclose(velocity(values) * values[:, 0], values[:, 1])
    with pytest.raises(ValueError, match="Rankine"):
        stationary_jump([1, 1], [2, 1], 10)


def test_numerical_initial_averaging_and_conservation():
    case = build_case("shallow", compose_case("shallow"))
    run = numerical_reference(case, 32, [0, 0.02, 0.04], backend="numpy")

    def evaluate(points):
        return case.initial(points[..., 1])

    np.testing.assert_allclose(
        run.q[0], cell_average(evaluate, [0], run.x_edges, order=16)[0], atol=1e-13, rtol=1e-14,
    )
    integrals = invariants(run.q, run.x_edges, case.problem["gravity"])
    np.testing.assert_allclose(integrals[:, :2], np.tile(integrals[0, :2], (3, 1)), atol=2e-12)
    assert run.solver_config["steps"] > 0 and run.q[..., 0].min() > 0


def test_quadrature_restriction_metrics_and_hdf5_round_trip(tmp_path):
    edges = np.arange(3, dtype=float)
    average = cell_average(lambda p: p[..., 1:]**2, [0], edges, order=2)
    np.testing.assert_allclose(average[0,:,0], [1/3, 7/3], atol=5e-16, rtol=0)
    np.testing.assert_allclose(restrict(average), [[[4/3]]], atol=5e-16, rtol=0)
    assert errors(np.ones((2, 1)), np.zeros((2, 1)), np.ones(2))[0] == {
        "mae": 1, "max_abs": 1, "relative_l2": None, "absolute_l2": 1,
    }
    case = build_case("shallow", compose_case("shallow"))
    data = numerical_reference(case, 12, [0, 0.01], backend="numpy", constant=(2, 0.5))
    path = tmp_path / "reference.h5"
    data.save(path)
    restored = ReferenceData.load(path, expected_problem=case.problem)
    np.testing.assert_array_equal(restored.q, data.q)
    np.testing.assert_array_equal(restored.x_edges, data.x_edges)
    with pytest.raises(ValueError, match="incompatible"):
        ReferenceData.load(path, expected_problem=case.problem | {"gravity": 9.81})
