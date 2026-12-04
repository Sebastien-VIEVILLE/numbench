"""Step 0.2: common interface Problem / Solver / Solution.

Acceptance criterion: a DummySolver returning the exact solution has zero error.
"""

import dataclasses

import numpy as np
import pytest

from numbench.core import (
    Box,
    ConstantField,
    Dirichlet,
    Domain,
    DummySolver,
    Neumann,
    Periodic,
    Problem,
    Solution,
    Solver,
)


def u_stationary_1d(x, t):
    return np.sin(np.pi * x[0])


def u_unsteady_2d(x, t):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]) * np.exp(-t)


@pytest.fixture
def problem_1d():
    return Problem(domain=Box(0, 1), nu=0.1, a=1.0, bc=Dirichlet(0.0), u_exact=u_stationary_1d)


@pytest.fixture
def problem_2d():
    return Problem(
        domain=Box((0, 0), (1, 2)),
        nu=0.1,
        a=(1.0, -0.5),
        bc=Dirichlet(0.0),
        u0=lambda x: u_unsteady_2d(x, 0.0),
        T=0.5,
        u_exact=u_unsteady_2d,
    )


# --- acceptance criterion: zero error ------------------------------------------------


@pytest.mark.parametrize("norm", ["L1", "L2", "Linf"])
def test_dummy_error_is_exactly_zero_1d_stationary(problem_1d, norm):
    sol = DummySolver().solve(problem_1d, 16)
    assert sol.t is None
    assert sol.error(problem_1d.u_exact, norm) == 0.0


@pytest.mark.parametrize("norm", ["L1", "L2", "Linf"])
def test_dummy_error_is_exactly_zero_2d_unsteady(problem_2d, norm):
    sol = DummySolver().solve(problem_2d, 8)
    assert sol.t == 0.5
    assert sol.error(problem_2d.u_exact, norm) == 0.0


def test_dummy_detects_a_wrong_solution(problem_1d):
    sol = DummySolver().solve(problem_1d, 16)
    wrong = lambda x, t: u_stationary_1d(x, t) + 1.0  # noqa: E731
    assert sol.error(wrong, "Linf") == pytest.approx(1.0)
    assert sol.error(wrong, "L1") == pytest.approx(17 / 16)  # 17 nodes, weight h = 1/16


# --- Solution metadata ---------------------------------------------------------------


def test_solution_metadata_1d(problem_1d):
    sol = DummySolver().solve(problem_1d, 16)
    assert sol.ndof == 17
    assert sol.values.shape == (17,)
    assert sol.h == 1 / 16
    assert sol.cpu_time >= 0.0
    assert sol.wall_time >= 0.0


def test_solution_metadata_2d(problem_2d):
    sol = DummySolver().solve(problem_2d, 8)
    assert sol.ndof == 81
    assert sol.values.shape == (9, 9)
    assert sol.h == 2 / 8  # largest step over the axes
    assert sol.cpu_time >= 0.0
    assert sol.wall_time >= 0.0


def test_evaluate_matches_exact_solution_at_random_points(problem_2d):
    sol = DummySolver().solve(problem_2d, 8)
    rng = np.random.default_rng(0)
    x = rng.uniform((0, 0), (1, 2), size=(50, 2)).T
    np.testing.assert_array_equal(sol.evaluate(x), u_unsteady_2d(x, 0.5))


def test_evaluate_keeps_grid_shape(problem_2d):
    sol = DummySolver().solve(problem_2d, 8)
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 2, 5), indexing="ij"))
    assert sol.evaluate(grid).shape == (4, 5)


def test_dummy_norm_errors(problem_1d):
    sol = DummySolver().solve(problem_1d, 4)
    with pytest.raises(NotImplementedError):
        sol.error(problem_1d.u_exact, "H1semi")
    with pytest.raises(ValueError):
        sol.error(problem_1d.u_exact, "L3")


# --- fields -------------------------------------------------------------------------


def test_constant_scalar_field():
    cf = ConstantField(2)
    assert cf.value == 2.0 and not cf.is_vector
    out = cf(np.zeros((2, 3, 4)))
    assert out.shape == (3, 4)
    assert np.all(out == 2.0)


def test_constant_vector_field():
    cv = ConstantField((1.0, -1.0))
    assert cv.value == (1.0, -1.0) and cv.is_vector
    out = cv(np.zeros((2, 3, 4)), 0.0)
    assert out.shape == (2, 3, 4)
    assert np.all(out[0] == 1.0) and np.all(out[1] == -1.0)


def test_constant_velocity_1d_becomes_vector(problem_1d):
    assert isinstance(problem_1d.a, ConstantField)
    assert problem_1d.a.value == (1.0,)
    assert problem_1d.a(np.zeros((1, 5))).shape == (1, 5)


def test_default_velocity_and_source_are_zero():
    p = Problem(domain=Box((0, 0), (1, 1)), nu=1.0, bc=Dirichlet())
    x = np.zeros((2, 3))
    np.testing.assert_array_equal(p.a(x, None), np.zeros((2, 3)))
    np.testing.assert_array_equal(p.f(x, None), np.zeros(3))


@pytest.mark.parametrize("a", [1.0, (1.0, 2.0, 3.0)])
def test_constant_velocity_must_have_length_d(a):
    with pytest.raises(ValueError):
        Problem(domain=Box((0, 0), (1, 1)), nu=1.0, a=a, bc=Dirichlet())


def test_callable_fields_are_kept():
    def a(x, t):
        return np.ones_like(x)

    p = Problem(domain=Box(0, 1), nu=1.0, a=a, bc=Dirichlet())
    assert p.a is a


# --- domain and boundary conditions -------------------------------------------------


def test_box_labels_and_geometry():
    assert Box(0, 1).boundary_labels == ("xmin", "xmax")
    box = Box((0, 0, 0), (1, 2, 3))
    assert box.dim == 3
    assert box.boundary_labels == ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
    assert box.lengths == (1.0, 2.0, 3.0)
    assert box.volume == 6.0


@pytest.mark.parametrize(
    "lower, upper",
    [(1, 0), ((0, 0), (1, 0)), ((0, 0), (1,)), ((0, 0, 0, 0), (1, 1, 1, 1))],
)
def test_invalid_box(lower, upper):
    with pytest.raises(ValueError):
        Box(lower, upper)


def test_single_bc_is_applied_to_whole_boundary():
    bc = Neumann(0.0)
    p = Problem(domain=Box((0, 0), (1, 1)), nu=1.0, bc=bc)
    assert set(p.bc) == {"xmin", "xmax", "ymin", "ymax"}
    assert all(cond is bc for cond in p.bc.values())


def test_bc_data_becomes_a_field():
    assert isinstance(Dirichlet(1.5).g, ConstantField)

    def g(x, t):
        return x[0]

    assert Dirichlet(g).g is g


@pytest.mark.parametrize(
    "bc",
    [
        {"xmin": Dirichlet()},  # missing xmax
        {"xmin": Dirichlet(), "xmax": Dirichlet(), "top": Dirichlet()},  # unknown label
        {"xmin": Periodic(), "xmax": Dirichlet()},  # periodic on one side only
        {"xmin": Dirichlet(), "xmax": 0.0},  # not a BoundaryCondition
    ],
)
def test_invalid_bc(bc):
    with pytest.raises(ValueError):
        Problem(domain=Box(0, 1), nu=1.0, bc=bc)


def test_mixed_periodic_and_dirichlet_2d():
    bc = {"xmin": Periodic(), "xmax": Periodic(), "ymin": Dirichlet(), "ymax": Neumann()}
    p = Problem(domain=Box((0, 0), (1, 1)), nu=1.0, bc=bc)
    assert isinstance(p.bc["xmax"], Periodic)


# --- Problem validation -------------------------------------------------------------


def test_stationary_flag(problem_1d, problem_2d):
    assert problem_1d.is_stationary
    assert not problem_2d.is_stationary


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nu": -1.0},
        {"T": 1.0},  # unsteady without u0
        {"u0": 0.0},  # u0 without T
        {"T": 0.0, "u0": 0.0},
    ],
)
def test_invalid_problem(kwargs):
    base = {"domain": Box(0, 1), "nu": 1.0, "bc": Dirichlet()}
    with pytest.raises(ValueError):
        Problem(**(base | kwargs))


def test_problem_is_frozen(problem_1d):
    with pytest.raises(dataclasses.FrozenInstanceError):
        problem_1d.nu = 2.0
    with pytest.raises(TypeError):
        problem_1d.bc["xmin"] = Neumann()


# --- Solver -------------------------------------------------------------------------


def test_interface_classes_are_abstract():
    with pytest.raises(TypeError):
        Solver()
    with pytest.raises(TypeError):
        Solution(values=np.zeros(1), ndof=1, h=1.0, t=None)


@pytest.mark.parametrize("resolution, dt", [(0, None), (2.5, None), (True, None), (4, -0.1)])
def test_solve_rejects_invalid_arguments(problem_1d, resolution, dt):
    with pytest.raises(ValueError):
        DummySolver().solve(problem_1d, resolution, dt)


def test_dummy_needs_exact_solution():
    p = Problem(domain=Box(0, 1), nu=1.0, bc=Dirichlet())
    with pytest.raises(ValueError):
        DummySolver().solve(p, 4)


def test_dummy_needs_a_box():
    class Disk(Domain):
        dim = 2
        boundary_labels = ("circle",)

    p = Problem(domain=Disk(), nu=1.0, a=(0.0, 0.0), bc=Dirichlet(), u_exact=u_unsteady_2d)
    with pytest.raises(ValueError):
        DummySolver().solve(p, 4)
