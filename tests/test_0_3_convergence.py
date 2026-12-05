"""Step 0.3: convergence studies (error table, observed order, CSV, log-log plot).

Acceptance criterion: on a synthetic error e = C h^2, the detected order is 2 ± 0.01.
"""

import csv
from dataclasses import dataclass

import matplotlib
import numpy as np
import pytest

from numbench.core import (
    Box,
    ConvergenceStudy,
    Dirichlet,
    DummySolver,
    Problem,
    Solution,
    Solver,
    convergence_study,
    local_orders,
    observed_order,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = 3.7
H = 2.0 ** -np.arange(2, 9)  # 1/4 ... 1/256


# --- a fake solver whose errors follow exact power laws ------------------------------


@dataclass(eq=False, kw_only=True)
class PowerLawSolution(Solution):
    """Errors C h^2 (L1, L2), 2 C h^2 (Linf) and C h (H1 seminorm)."""

    c: float

    def evaluate(self, x):
        return np.zeros(np.shape(x)[1:])

    def error(self, u_exact, norm="L2", *, grad_u_exact=None):
        if norm in ("L1", "L2"):
            return self.c * self.h**2
        if norm == "Linf":
            return 2 * self.c * self.h**2
        if norm == "H1semi":
            if grad_u_exact is None:
                raise ValueError("grad_u_exact was not forwarded")
            return self.c * self.h
        raise ValueError(norm)


class PowerLawSolver(Solver):
    name = "power-law"

    def __init__(self, c=C):
        self.c = c
        self.seen = []  # (resolution, dt) of each call

    def _solve(self, problem, resolution, dt):
        self.seen.append((resolution, dt))
        return PowerLawSolution(
            values=np.zeros(resolution + 1),
            ndof=resolution + 1,
            h=1 / resolution,
            t=None,
            c=self.c,
        )


@pytest.fixture
def problem():
    return Problem(
        domain=Box(0, 1),
        nu=1.0,
        bc=Dirichlet(0.0),
        u_exact=lambda x, t: np.sin(np.pi * x[0]),
        grad_u_exact=lambda x, t: np.pi * np.cos(np.pi * x[0])[None],
    )


def synthetic_study(errors, h=H, ndof=None):
    return ConvergenceStudy(
        h=h,
        ndof=np.rint(1 / h).astype(int) + 1 if ndof is None else ndof,
        errors=errors,
        cpu_time=np.zeros(h.size),
        wall_time=np.zeros(h.size),
        label="synthetic",
    )


# --- acceptance criterion ------------------------------------------------------------


def test_order_of_synthetic_c_h2_is_2():
    e = C * H**2
    assert observed_order(H, e) == pytest.approx(2.0, abs=0.01)
    assert np.all(np.abs(local_orders(H, e) - 2.0) <= 0.01)
    study = synthetic_study({"L2": e})
    assert study.order("L2") == pytest.approx(2.0, abs=0.01)
    assert np.all(np.abs(study.local_orders("L2") - 2.0) <= 0.01)


# --- observed orders -----------------------------------------------------------------


@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 4.0])
def test_power_laws_are_recovered(p):
    e = C * H**p
    assert observed_order(H, e) == pytest.approx(p, abs=1e-12)
    np.testing.assert_allclose(local_orders(H, e), p, atol=1e-12)


def test_order_does_not_depend_on_level_order():
    e = C * H**2
    rng = np.random.default_rng(0)
    perm = rng.permutation(H.size)
    assert observed_order(H[perm], e[perm]) == pytest.approx(2.0, abs=1e-12)


def test_order_against_ndof_in_2d():
    # 2D, N = h^-2: e = C h^2 = C N^-1 -> order 2 in h, 1 in degrees of freedom.
    n_dof = np.rint(H**-2).astype(int)
    study = synthetic_study({"L2": C * H**2}, ndof=n_dof)
    assert study.order("L2") == pytest.approx(2.0, abs=1e-12)
    assert study.order("L2", against="ndof") == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(study.local_orders("L2", against="ndof"), 1.0, atol=1e-12)


def test_last_levels_reach_the_asymptotic_order():
    # e = C h^2 (1 + 5h): the fit over all levels is biased (≈ 2.18), the 3 finest are not.
    study = synthetic_study({"L2": C * H**2 * (1 + 5 * H)})
    assert study.order("L2") > 2.1
    assert study.order("L2", last=3) == pytest.approx(2.0, abs=0.05)
    assert study.local_orders("L2")[-1] == pytest.approx(2.0, abs=0.05)


@pytest.mark.parametrize(
    "steps, errors",
    [
        ([0.1], [1.0]),  # a single level
        ([0.1, 0.05], [1.0, 0.0]),  # zero error: no order
        ([0.1, 0.05], [1.0, -1.0]),
        ([0.1, 0.05], [1.0, np.nan]),
        ([0.1, 0.1], [1.0, 0.5]),  # repeated step
        ([0.1, -0.05], [1.0, 0.5]),
        ([0.1, 0.05, 0.025], [1.0, 0.5]),  # length mismatch
    ],
)
def test_invalid_levels_are_rejected(steps, errors):
    with pytest.raises(ValueError):
        observed_order(steps, errors)
    with pytest.raises(ValueError):
        local_orders(steps, errors)


# --- ConvergenceStudy ----------------------------------------------------------------


def test_rows_are_sorted_coarsest_first_and_read_only():
    h = np.array([0.025, 0.1, 0.05])
    study = synthetic_study({"L2": C * h**2}, h=h, ndof=np.array([41, 11, 21]))
    np.testing.assert_array_equal(study.h, [0.1, 0.05, 0.025])
    np.testing.assert_array_equal(study.ndof, [11, 21, 41])
    np.testing.assert_allclose(study.errors["L2"], C * study.h**2)
    with pytest.raises(ValueError):
        study.h[0] = 1.0
    with pytest.raises(TypeError):
        study.errors["L2"] = np.ones(3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"h": np.array([0.1, 0.1])},  # repeated h
        {"errors": {"L2": np.ones(3)}},  # wrong length
        {"errors": {}},  # no norm
        {"ndof": np.array([1, 2, 3])},
    ],
)
def test_invalid_study_is_rejected(kwargs):
    base = {
        "h": np.array([0.1, 0.05]),
        "ndof": np.array([11, 21]),
        "errors": {"L2": np.array([1.0, 0.25])},
        "cpu_time": np.zeros(2),
        "wall_time": np.zeros(2),
    }
    with pytest.raises(ValueError):
        ConvergenceStudy(**(base | kwargs))


def test_study_usage_errors():
    study = synthetic_study({"L2": C * H**2})
    with pytest.raises(ValueError):
        study.order("Linf")  # norm not in the study
    with pytest.raises(ValueError):
        study.order("L2", against="dt")
    with pytest.raises(ValueError):
        study.order("L2", last=1)


# --- convergence_study with a solver -------------------------------------------------


def test_convergence_study_tabulates_the_solver(problem):
    solver = PowerLawSolver()
    study = convergence_study(solver, problem, [4, 8, 16, 32], norms=("L2", "Linf", "H1semi"))
    assert study.label == "power-law"
    assert study.norms == ("L2", "Linf", "H1semi")
    np.testing.assert_array_equal(study.h, [1 / 4, 1 / 8, 1 / 16, 1 / 32])
    np.testing.assert_array_equal(study.ndof, [5, 9, 17, 33])
    np.testing.assert_allclose(study.errors["L2"], C * study.h**2, rtol=1e-15)
    assert study.order("L2") == pytest.approx(2.0, abs=1e-12)
    assert study.order("Linf") == pytest.approx(2.0, abs=1e-12)
    assert study.order("H1semi") == pytest.approx(1.0, abs=1e-12)  # grad_u_exact forwarded
    assert np.all(study.cpu_time >= 0) and np.all(study.wall_time >= 0)
    assert [dt for _, dt in solver.seen] == [None] * 4


def test_dt_as_a_function_of_resolution(problem):
    solver = PowerLawSolver()
    convergence_study(solver, problem, [4, 8], dt=lambda n: 0.1 / n, label="custom")
    assert solver.seen == [(4, 0.1 / 4), (8, 0.1 / 8)]
    convergence_study(solver, problem, [4, 8], dt=0.01)
    assert solver.seen[-2:] == [(4, 0.01), (8, 0.01)]


def test_convergence_study_usage_errors(problem):
    solver = PowerLawSolver()
    with pytest.raises(ValueError):
        convergence_study(solver, problem, [4])  # a single resolution
    with pytest.raises(ValueError):
        convergence_study(solver, problem, [4, 8], norms=("L3",))
    with pytest.raises(ValueError):
        convergence_study(solver, problem, [4, 8], norms=())
    no_exact = Problem(domain=Box(0, 1), nu=1.0, bc=Dirichlet())
    with pytest.raises(ValueError):
        convergence_study(solver, no_exact, [4, 8])
    no_grad = Problem(domain=Box(0, 1), nu=1.0, bc=Dirichlet(), u_exact=problem.u_exact)
    with pytest.raises(ValueError):
        convergence_study(solver, no_grad, [4, 8], norms=("H1semi",))


def test_dummy_solver_gives_zero_errors_and_no_order(problem):
    study = convergence_study(DummySolver(), problem, [4, 8, 16], norms=("L1", "L2", "Linf"))
    for norm in study.norms:
        np.testing.assert_array_equal(study.errors[norm], 0.0)
    with pytest.raises(ValueError, match="zero error"):
        study.order("L2")


# --- CSV export ----------------------------------------------------------------------


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def test_csv_round_trip(problem, tmp_path):
    study = convergence_study(PowerLawSolver(), problem, [4, 8, 16], norms=("L2", "H1semi"))
    path = study.to_csv(tmp_path / "sub" / "study.csv")
    rows = read_csv(path)
    assert rows[0] == [
        "h",
        "ndof",
        "err_L2",
        "err_H1semi",
        "order_L2",
        "order_H1semi",
        "cpu_time",
        "wall_time",
    ]
    body = rows[1:]
    assert len(body) == 3
    assert [float(r[0]) for r in body] == list(study.h)
    assert [int(r[1]) for r in body] == list(study.ndof)
    assert [float(r[2]) for r in body] == list(study.errors["L2"])  # exact round trip
    assert body[0][4] == "" and body[0][5] == ""  # no order on the coarsest level
    assert [float(r[4]) for r in body[1:]] == list(study.local_orders("L2"))
    assert [float(r[5]) for r in body[1:]] == list(study.local_orders("H1semi"))
    assert [float(r[6]) for r in body] == list(study.cpu_time)


def test_csv_leaves_orders_empty_for_zero_errors(problem, tmp_path):
    study = convergence_study(DummySolver(), problem, [4, 8], norms=("L2",))
    rows = read_csv(study.to_csv(tmp_path / "dummy.csv"))
    assert rows[1][2] == "0" and rows[2][3] == ""


# --- log-log plot --------------------------------------------------------------------


@pytest.mark.parametrize("against, p", [("h", 2.0), ("ndof", 2.0)])
def test_plot_draws_errors_and_reference_slope(problem, against, p):
    study = convergence_study(PowerLawSolver(), problem, [4, 8, 16, 32], norms=("L2", "Linf"))
    ax = study.plot(against=against, reference_order=p)
    try:
        lines = ax.get_lines()
        assert len(lines) == 3  # L2, Linf, reference
        assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
        x, y = lines[-1].get_xydata().T
        slope = np.diff(np.log(y)) / np.diff(np.log(x))
        expected = p if against == "h" else -p
        np.testing.assert_allclose(slope, expected, rtol=1e-12)
        # anchored at half the L2 error of the finest level
        assert y[-1] == pytest.approx(0.5 * study.errors["L2"][-1])
        assert len(ax.get_legend().get_texts()) == 3
    finally:
        plt.close(ax.figure)


def test_plot_on_given_axes_without_reference(problem):
    study = convergence_study(PowerLawSolver(), problem, [4, 8], norms=("L2", "Linf"))
    fig, ax = plt.subplots()
    try:
        assert study.plot(["Linf"], ax=ax) is ax
        assert len(ax.get_lines()) == 1
    finally:
        plt.close(fig)
