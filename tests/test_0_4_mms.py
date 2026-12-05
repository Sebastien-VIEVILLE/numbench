"""Step 0.4: manufactured solutions (SymPy -> NumPy).

Acceptance criterion: the source term f computed by SymPy matches the hand
derivation of notes/0.4.md at a few points, for a constant velocity and for the
rotation field a = (-(y - 1/2), x - 1/2).
"""

import numpy as np
import pytest
import sympy as sp

from numbench.core import (
    Box,
    ConstantField,
    Dirichlet,
    DummySolver,
    Manufactured,
    Neumann,
    Periodic,
)
from numbench.core.mms import t, x, y, z

PI = np.pi
HALF = sp.Rational(1, 2)
U_EXPR = sp.sin(sp.pi * x) * sp.sin(sp.pi * y) * sp.exp(-t)
ROTATION = (-(y - HALF), x - HALF)
UNIT_SQUARE = Box((0, 0), (1, 1))


def random_points(n=20, seed=0):
    return np.random.default_rng(seed).uniform(0, 1, size=(2, n))


# --- hand derivation of notes/0.4.md, copied as written ------------------------------


def f_hand(X, time, a1, a2, nu):
    """f = e^{-t} [(2 pi^2 nu - 1) sin(pi x) sin(pi y)
    + pi (a1 cos(pi x) sin(pi y) + a2 sin(pi x) cos(pi y))]."""
    xs, ys = X
    return np.exp(-time) * (
        (2 * PI**2 * nu - 1) * np.sin(PI * xs) * np.sin(PI * ys)
        + PI * (a1 * np.cos(PI * xs) * np.sin(PI * ys) + a2 * np.sin(PI * xs) * np.cos(PI * ys))
    )


# --- acceptance criterion ------------------------------------------------------------


@pytest.mark.parametrize("time", [0.0, 0.3, 1.0])
def test_f_matches_hand_derivation_constant_velocity(time):
    nu, a1, a2 = 0.1, 1.0, -0.5
    mms = Manufactured(U_EXPR, 2, a=(a1, a2), nu=nu)
    X = random_points()
    np.testing.assert_allclose(mms.f(X, time), f_hand(X, time, a1, a2, nu), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("time", [0.0, 0.3, 1.0])
def test_f_matches_hand_derivation_rotation_field(time):
    nu = 0.01
    mms = Manufactured(U_EXPR, 2, a=ROTATION, nu=nu)
    X = random_points(seed=1)
    a1, a2 = -(X[1] - 0.5), X[0] - 0.5  # a1 -> -(y - 1/2), a2 -> x - 1/2
    np.testing.assert_allclose(mms.f(X, time), f_hand(X, time, a1, a2, nu), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("a", [(1.0, -0.5), ROTATION])
def test_f_at_the_centre(a):
    # grad u = 0 at (1/2, 1/2): f = (2 pi^2 nu - 1) e^{-t} for any velocity.
    nu = 0.1
    mms = Manufactured(U_EXPR, 2, a=a, nu=nu)
    centre = np.array([[0.5], [0.5]])
    for time in (0.0, 0.7):
        np.testing.assert_allclose(
            mms.f(centre, time), [(2 * PI**2 * nu - 1) * np.exp(-time)], rtol=1e-14
        )


# --- fields --------------------------------------------------------------------------


def test_u_and_gradient_match_hand_derivatives():
    mms = Manufactured(U_EXPR, 2, a=ROTATION, nu=0.1)
    X, time = random_points(seed=2), 0.4
    xs, ys = X
    np.testing.assert_allclose(
        mms.u(X, time), np.sin(PI * xs) * np.sin(PI * ys) * np.exp(-time), rtol=1e-14
    )
    expected_grad = (
        PI
        * np.exp(-time)
        * np.stack([np.cos(PI * xs) * np.sin(PI * ys), np.sin(PI * xs) * np.cos(PI * ys)])
    )
    np.testing.assert_allclose(mms.grad_u(X, time), expected_grad, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(mms.a(X, time), np.stack([-(ys - 0.5), xs - 0.5]), rtol=1e-15)
    np.testing.assert_allclose(mms.u0(X), mms.u(X, 0.0))


def test_shapes_follow_the_point_convention():
    mms = Manufactured(U_EXPR, 2, a=(1.0, 0.0), nu=0.1)
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 5), indexing="ij"))
    assert mms.u(grid, 0.0).shape == (4, 5)
    assert mms.f(grid, 0.0).shape == (4, 5)
    assert mms.grad_u(grid, 0.0).shape == (2, 4, 5)
    assert mms.a(grid, 0.0).shape == (2, 4, 5)  # constant components are broadcast


def test_constant_solution_has_zero_source():
    mms = Manufactured(sp.Integer(3), 2, a=ROTATION, nu=1.0)
    X = random_points(n=7)
    np.testing.assert_array_equal(mms.u(X, None), np.full(7, 3.0))
    np.testing.assert_array_equal(mms.f(X, None), np.zeros(7))
    assert mms.is_stationary


def test_stationary_1d():
    nu = 0.1
    mms = Manufactured(sp.sin(sp.pi * x), 1, a=1.0, nu=nu)
    X = np.linspace(0, 1, 11)[None]
    np.testing.assert_allclose(
        mms.f(X, None),
        PI * np.cos(PI * X[0]) + nu * PI**2 * np.sin(PI * X[0]),
        rtol=1e-13,
        atol=1e-14,
    )
    problem = mms.problem(Box(0, 1))
    assert problem.is_stationary and problem.u0 is None
    assert isinstance(problem.a, ConstantField) and problem.a.value == (1.0,)


def test_3d_laplacian():
    nu = 0.3
    u3 = sp.sin(sp.pi * x) * sp.sin(sp.pi * y) * sp.sin(sp.pi * z)
    mms = Manufactured(u3, 3, nu=nu)
    X = np.random.default_rng(3).uniform(0, 1, size=(3, 15))
    np.testing.assert_allclose(mms.f(X, None), 3 * PI**2 * nu * mms.u(X, None), rtol=1e-13)


def test_user_symbols_are_the_module_symbols():
    xs, ts = sp.Symbol("x"), sp.Symbol("t")
    mms = Manufactured(xs**2 * ts, 1)
    np.testing.assert_allclose(mms.f(np.array([[2.0]]), 5.0), [4.0])  # f = du/dt = x^2


# --- Problem -------------------------------------------------------------------------


def test_problem_default_dirichlet_and_initial_condition():
    mms = Manufactured(U_EXPR, 2, a=(1.0, -0.5), nu=0.1)
    problem = mms.problem(UNIT_SQUARE, T=1.0, name="mms")
    assert problem.T == 1.0 and problem.name == "mms" and problem.nu == 0.1
    assert isinstance(problem.a, ConstantField) and problem.a.value == (1.0, -0.5)
    s = np.linspace(0, 1, 9)
    edges = {
        "xmin": np.stack([np.zeros_like(s), s]),
        "xmax": np.stack([np.ones_like(s), s]),
        "ymin": np.stack([s, np.zeros_like(s)]),
        "ymax": np.stack([s, np.ones_like(s)]),
    }
    for label, pts in edges.items():
        assert isinstance(problem.bc[label], Dirichlet)
        np.testing.assert_allclose(problem.bc[label].g(pts, 0.3), 0.0, atol=1e-15)
    X = random_points()
    np.testing.assert_array_equal(problem.u0(X), mms.u(X, 0.0))
    np.testing.assert_array_equal(problem.f(X, 0.3), mms.f(X, 0.3))
    np.testing.assert_array_equal(problem.grad_u_exact(X, 0.3), mms.grad_u(X, 0.3))


def test_problem_with_rotation_field_and_custom_bc():
    mms = Manufactured(U_EXPR, 2, a=ROTATION, nu=0.01)
    bc = {
        "xmin": Periodic(),
        "xmax": Periodic(),
        "ymin": Neumann(0.0),
        "ymax": Dirichlet(0.0),
    }
    problem = mms.problem(UNIT_SQUARE, T=0.5, bc=bc)
    assert isinstance(problem.bc["xmin"], Periodic)
    assert isinstance(problem.bc["ymin"], Neumann)
    assert not isinstance(problem.a, ConstantField)
    X = random_points()
    np.testing.assert_array_equal(problem.a(X, 0.1), mms.a(X, 0.1))


def test_dummy_solver_on_a_manufactured_problem_has_zero_error():
    problem = Manufactured(U_EXPR, 2, a=ROTATION, nu=0.01).problem(UNIT_SQUARE, T=0.5)
    sol = DummySolver().solve(problem, 8)
    for norm in ("L1", "L2", "Linf"):
        assert sol.error(problem.u_exact, norm) == 0.0


# --- usage errors --------------------------------------------------------------------


@pytest.mark.parametrize(
    "u, d, kwargs",
    [
        (U_EXPR * sp.Symbol("nu"), 2, {}),  # unknown symbol
        (sp.sin(sp.pi * y), 1, {}),  # y in 1D
        (U_EXPR, 2, {"a": (1.0,)}),  # wrong length
        (U_EXPR, 2, {"a": 1.0}),  # a number only in 1D
        (U_EXPR, 2, {"a": (sp.Symbol("c"), 0)}),  # unknown symbol in a
        (U_EXPR, 2, {"nu": -1.0}),
        (U_EXPR, 4, {}),
    ],
)
def test_invalid_manufactured(u, d, kwargs):
    with pytest.raises(ValueError):
        Manufactured(u, d, **kwargs)


def test_problem_usage_errors():
    mms = Manufactured(U_EXPR, 2, nu=0.1)
    with pytest.raises(ValueError):
        mms.problem(UNIT_SQUARE)  # u depends on t but T is None
    with pytest.raises(ValueError):
        mms.problem(Box(0, 1), T=1.0)  # wrong dimension
    unsteady_velocity = Manufactured(sp.sin(sp.pi * x), 1, a=t)
    with pytest.raises(ValueError):
        unsteady_velocity.problem(Box(0, 1))


def test_field_usage_errors():
    mms = Manufactured(U_EXPR, 2, nu=0.1)
    with pytest.raises(ValueError):
        mms.u(np.zeros((3, 4)), 0.0)  # points of the wrong dimension
    with pytest.raises(ValueError):
        mms.u(random_points(), None)  # u depends on t
