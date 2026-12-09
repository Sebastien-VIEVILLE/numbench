"""Step 4.1: P1 finite elements in 1D (✍️ numbench/fem/p1_1d.py, written by the user).

Acceptance criterion: order 2 in L2 and 1 in the H1 seminorm, with errors computed by
quadrature over the elements, not at the nodes (notes/0.3.md, sections 2.3 and 4).

Expected interface (derivation in notes/4.1.md):

* ``P1Solver1D()`` is a ``numbench.core.Solver``. ``solve(problem, n)`` solves the
  stationary problem -nu u'' + a u' = f (constant nu > 0 and a, as in the note) on the
  interval of ``problem.domain`` (a 1D ``Box``), with Dirichlet conditions at both ends,
  on a uniform mesh of ``n`` elements. Any other problem raises ``ValueError`` or
  ``NotImplementedError``.
* The ``numbench.core.Solution`` it returns holds the n + 1 nodal values, boundary nodes
  included (``ndof = n + 1``), ``h = L / n`` and ``t = None``; ``evaluate`` is the
  piecewise linear function u_h; ``error`` supports the norms ``"L2"`` and ``"H1semi"``.
"""

import numpy as np
import pytest
import sympy as sp

from numbench.core import (
    Box,
    Dirichlet,
    Manufactured,
    Neumann,
    Periodic,
    Problem,
    Solution,
    convergence_study,
)
from numbench.core.mms import x
from numbench.testing import study_values


@pytest.fixture(scope="module")
def solver():
    # Imported here rather than at the top of the file: while numbench/fem/p1_1d.py does
    # not exist yet, each test of this file fails on its own and the rest of the suite runs.
    from numbench.fem.p1_1d import P1Solver1D

    return P1Solver1D()


def mms_problem(u, nu, a=0.0, interval=(0.0, 1.0)):
    """Stationary problem whose exact solution is ``u``, with Dirichlet data g = u."""
    return Manufactured(u, 1, a=a, nu=nu).problem(Box(*interval))


def mesh_nodes(problem, n):
    """The n + 1 nodes of the uniform mesh of n elements."""
    return np.linspace(problem.domain.lower[0], problem.domain.upper[0], n + 1)


# --- acceptance criterion: order 2 in L2, 1 in the H1 seminorm ---------------------------

U_SMOOTH = 1 + x + sp.sin(sp.pi * x)  # u(0) = 1, u(1) = 2: non-homogeneous Dirichlet data
RESOLUTIONS = (16, 32, 64, 128, 256)
# (nu, a), with Pe_h = |a| h / (2 nu) <= 0.125 on every mesh: diffusive regime, the
# studies are in the asymptotic regime.
CASES = {
    "diffusion": (1.0, 0.0),
    "advection_diffusion": (0.5, 2.0),
    "reverse_advection": (0.5, -2.0),
}


@pytest.fixture(scope="module")
def studies(solver):
    return {
        case: convergence_study(
            solver, mms_problem(U_SMOOTH, nu, a), RESOLUTIONS, norms=("L2", "H1semi")
        )
        for case, (nu, a) in CASES.items()
    }


@pytest.mark.parametrize("case", CASES)
def test_order_2_in_L2_and_1_in_H1_seminorm(studies, case):
    study = studies[case]
    assert study.order("L2") == pytest.approx(2.0, abs=0.15)
    assert study.order("H1semi") == pytest.approx(1.0, abs=0.15)


def test_errors_match_the_reference(studies, check_reference):
    check_reference("4.1", {case: study_values(study) for case, study in studies.items()})


# --- errors by quadrature, not at the nodes ------------------------------------------------

U_PARABOLA = 1 + x - x**2  # u'' = -2, so f = 2 nu is constant
INTERVALS = [(0.0, 1.0), (-1.0, 2.0)]


@pytest.mark.parametrize("interval", INTERVALS)
@pytest.mark.parametrize("n", [3, 16])
def test_errors_are_measured_between_the_nodes(solver, interval, n):
    """In pure diffusion with an exactly integrated load, P1 Galerkin is exact at the
    nodes (notes/0.3.md, section 4): u_h is the P1 interpolant of u, and the whole error
    lies between the nodes. Here |u_h - u| = (x - x_e)(x_{e+1} - x) on each element, so

        ||u_h - u||_L2 = h^2 sqrt(L / 30),    |u_h - u|_H1 = h sqrt(L / 3).

    The squared error has degree 4 on each element: Gauss with 3 points (notes/0.3.md,
    section 2.3) gives these values to round-off, whereas a nodal error would be zero.
    """
    problem = mms_problem(U_PARABOLA, nu=0.7, interval=interval)
    sol = solver.solve(problem, n)
    exact_at_nodes = problem.u_exact(mesh_nodes(problem, n)[None], None)
    np.testing.assert_allclose(sol.values, exact_at_nodes, rtol=0, atol=1e-12)

    length = interval[1] - interval[0]
    h = length / n
    l2 = sol.error(problem.u_exact, "L2")
    h1 = sol.error(problem.u_exact, "H1semi", grad_u_exact=problem.grad_u_exact)
    assert l2 == pytest.approx(h**2 * np.sqrt(length / 30), rel=1e-9)
    assert h1 == pytest.approx(h * np.sqrt(length / 3), rel=1e-9)


U_QUARTIC = x**4 + x + 1  # f = -12 nu x^2 is quadratic


@pytest.mark.parametrize("interval", INTERVALS)
def test_pure_diffusion_is_exact_at_the_nodes(solver, interval):
    """The same nodal exactness with a non-constant source. f phi_j is cubic on each
    element, so Gauss with 2 points integrates the load vector exactly (notes/4.1.md,
    section 7) and the nodal values are exact to round-off. A load sampled at the nodes,
    F_j = h f(x_j), or a one-point rule would leave an O(h^2) error at the nodes.
    """
    problem = mms_problem(U_QUARTIC, nu=0.3, interval=interval)
    n = 8
    sol = solver.solve(problem, n)
    exact_at_nodes = problem.u_exact(mesh_nodes(problem, n)[None], None)
    np.testing.assert_allclose(sol.values, exact_at_nodes, rtol=0, atol=1e-10)


# --- assembly and elimination of the Dirichlet data -----------------------------------------


@pytest.mark.parametrize("nu, a", [(1.0, 0.0), (0.1, 3.0), (0.05, -4.0)])
def test_affine_functions_are_reproduced(solver, nu, a):
    """u = 2 - 3x belongs to the P1 space and f = -3a is constant: Galerkin returns u
    itself, to round-off, whatever Pe_h (up to 8 here)."""
    problem = mms_problem(2 - 3 * x, nu, a)
    n = 5
    sol = solver.solve(problem, n)
    np.testing.assert_allclose(sol.values, 2 - 3 * mesh_nodes(problem, n), rtol=0, atol=1e-12)
    assert sol.error(problem.u_exact, "L2") < 1e-12
    assert sol.error(problem.u_exact, "H1semi", grad_u_exact=problem.grad_u_exact) < 1e-11


@pytest.mark.parametrize("n", [1, 2, 7])
def test_solution_holds_all_nodal_values(solver, n):
    """n + 1 nodal values, Dirichlet data put back at both ends (notes/4.1.md, section 6).
    With n = 1 there is no unknown: u_h is the line between the two boundary values."""
    problem = mms_problem(U_SMOOTH, nu=0.5, a=2.0, interval=(0.5, 2.0))
    sol = solver.solve(problem, n)
    assert isinstance(sol, Solution)
    assert sol.values.shape == (n + 1,)
    assert sol.ndof == n + 1
    assert sol.h == pytest.approx(1.5 / n, rel=1e-14)
    assert sol.t is None
    alpha, beta = problem.u_exact(np.array([[0.5, 2.0]]), None)
    assert sol.values[0] == pytest.approx(alpha, rel=1e-14)
    assert sol.values[-1] == pytest.approx(beta, rel=1e-14)


# --- interface: evaluate, usage errors ------------------------------------------------------


def test_evaluate_is_the_piecewise_linear_function(solver):
    problem = mms_problem(U_PARABOLA, nu=0.7)
    n = 4
    sol = solver.solve(problem, n)
    nodes, U = mesh_nodes(problem, n), sol.values
    for w in (0.0, 0.25, 0.5, 0.9):  # the point x_e + w h of each element
        points = (1 - w) * nodes[:-1] + w * nodes[1:]
        values = sol.evaluate(points[None])
        assert values.shape == (n,)
        np.testing.assert_allclose(values, (1 - w) * U[:-1] + w * U[1:], rtol=1e-13)
    np.testing.assert_allclose(sol.evaluate(nodes[None]), U, rtol=1e-13)  # x = 1 included
    grid = np.linspace(0, 1, 12).reshape(1, 3, 4)  # point convention: shape (d, ...)
    assert sol.evaluate(grid).shape == (3, 4)


INVALID_PROBLEMS = [
    pytest.param(
        Problem(domain=Box(0, 1), nu=0.1, bc={"xmin": Dirichlet(1.0), "xmax": Neumann(0.0)}),
        id="neumann",
    ),
    pytest.param(Problem(domain=Box(0, 1), nu=0.1, bc=Periodic()), id="periodic"),
    pytest.param(
        Problem(domain=Box(0, 1), nu=0.1, bc=Dirichlet(0.0), u0=0.0, T=1.0), id="unsteady"
    ),
    pytest.param(Problem(domain=Box((0, 0), (1, 1)), nu=0.1, bc=Dirichlet(0.0)), id="2d"),
    pytest.param(Problem(domain=Box(0, 1), nu=0.0, a=1.0, bc=Dirichlet(0.0)), id="nu=0"),
]


@pytest.mark.parametrize("problem", INVALID_PROBLEMS)
def test_only_stationary_1d_dirichlet_problems_with_diffusion(solver, problem):
    with pytest.raises((ValueError, NotImplementedError)):
        solver.solve(problem, 8)


def test_error_usage(solver):
    problem = mms_problem(U_PARABOLA, nu=0.7)
    sol = solver.solve(problem, 4)
    with pytest.raises(ValueError):
        sol.error(problem.u_exact, "H1semi")  # grad_u_exact is required
    with pytest.raises(ValueError):
        sol.error(problem.u_exact, "H2")  # unknown norm
