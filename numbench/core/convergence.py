r"""Convergence studies: error tables, observed orders, CSV export and log-log plots.

A convergence study solves the same problem on a sequence of refinements
:math:`h_0 > h_1 > \dots > h_{n-1}` and records the error :math:`e_k` of each level in
several norms (each solver measures it with its own quadrature, see
:meth:`numbench.core.Solution.error`). If :math:`e \approx C h^p`, the observed order
:math:`p` is estimated in two ways:

* **successive refinements** (local orders), one value per pair of levels:

  .. math:: p_k = \frac{\log(e_k / e_{k+1})}{\log(h_k / h_{k+1})}, \qquad k = 0, \dots, n-2;

* **least-squares fit** of :math:`\log e = \log C + p \log h` over all levels
  (or over the finest ones, to stay in the asymptotic regime):

  .. math:: p = \frac{\sum_k (\xi_k - \bar\xi)(\eta_k - \bar\eta)}{\sum_k (\xi_k - \bar\xi)^2},
     \qquad \xi_k = \log h_k, \quad \eta_k = \log e_k .

Against the number of degrees of freedom :math:`N \propto h^{-d}`, the error behaves like
:math:`e \approx C' N^{-p/d}`; with ``against="ndof"`` the orders are
:math:`-\mathrm d \log e / \mathrm d \log N = p/d`.

The functions :func:`observed_order` and :func:`local_orders` take any step (mesh size
:math:`h` or time step :math:`\Delta t`).
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from numbench.core.problem import Problem
from numbench.core.solver import NORMS, Solver

if TYPE_CHECKING:
    from matplotlib.axes import Axes

Against = Literal["h", "ndof"]


def _validate_levels(steps: Sequence[float], errors: Sequence[float]) -> tuple[np.ndarray, ...]:
    s = np.asarray(steps, dtype=float)
    e = np.asarray(errors, dtype=float)
    if s.ndim != 1 or e.shape != s.shape:
        raise ValueError(f"steps and errors must be 1D of equal length, got {s.shape}, {e.shape}")
    if s.size < 2:
        raise ValueError("at least two levels are needed to compute an order")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("steps must be positive and finite")
    if np.unique(s).size != s.size:
        raise ValueError("steps must be distinct")
    if not np.all(np.isfinite(e)) or np.any(e <= 0):
        raise ValueError(
            "errors must be positive and finite to compute an order "
            "(an exactly zero error has no order)"
        )
    return s, e


def observed_order(steps: Sequence[float], errors: Sequence[float]) -> float:
    r"""Least-squares slope :math:`p` of :math:`\log e` against :math:`\log h`.

    .. math:: p = \frac{\sum_k (\xi_k - \bar\xi)(\eta_k - \bar\eta)}{\sum_k (\xi_k - \bar\xi)^2},
       \qquad \xi_k = \log h_k, \quad \eta_k = \log e_k .

    Raises ``ValueError`` for fewer than two levels, repeated steps, or errors that
    are not positive and finite.
    """
    s, e = _validate_levels(steps, errors)
    xi = np.log(s) - np.log(s).mean()
    eta = np.log(e) - np.log(e).mean()
    return float(np.dot(xi, eta) / np.dot(xi, xi))


def local_orders(steps: Sequence[float], errors: Sequence[float]) -> np.ndarray:
    r"""Orders between successive levels, :math:`p_k = \log(e_k/e_{k+1}) / \log(h_k/h_{k+1})`.

    Returns an array of length ``len(steps) - 1``. Same validation as
    :func:`observed_order`.
    """
    s, e = _validate_levels(steps, errors)
    return np.log(e[:-1] / e[1:]) / np.log(s[:-1] / s[1:])


def _pairwise_orders_or_nan(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Local orders, NaN where an error is not positive (for tables, never raises)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.log(e[:-1] / e[1:]) / np.log(x[:-1] / x[1:])
    ok = (e[:-1] > 0) & (e[1:] > 0) & np.isfinite(p)
    return np.where(ok, p, np.nan)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class ConvergenceStudy:
    """Table of a convergence study, one row per refinement level.

    Rows are sorted from the coarsest to the finest level (decreasing ``h``).

    Attributes
    ----------
    h : ndarray
        Characteristic mesh size of each level (``Solution.h``); must be distinct.
    ndof : ndarray of int
        Number of degrees of freedom of each level.
    errors : mapping norm -> ndarray
        Error of each level in each norm (``"L1"``, ``"L2"``, ``"Linf"``, ``"H1semi"``).
    cpu_time, wall_time : ndarray
        Solve times in seconds (for ``results/``, never for references).
    label : str
        Name of the study (method, case...), used in plots.
    """

    h: np.ndarray
    ndof: np.ndarray
    errors: Mapping[str, np.ndarray]
    cpu_time: np.ndarray
    wall_time: np.ndarray
    label: str = field(default="")

    def __post_init__(self) -> None:
        h = np.asarray(self.h, dtype=float)
        n = h.size
        if h.ndim != 1 or n == 0:
            raise ValueError("h must be a non-empty 1D array")
        if np.unique(h).size != n:
            raise ValueError("the levels of a study must have distinct h")
        columns = {
            "ndof": np.asarray(self.ndof, dtype=np.int64),
            "cpu_time": np.asarray(self.cpu_time, dtype=float),
            "wall_time": np.asarray(self.wall_time, dtype=float),
        }
        errors = {str(k): np.asarray(v, dtype=float) for k, v in self.errors.items()}
        if not errors:
            raise ValueError("a study needs at least one norm")
        for name, col in {**columns, **{f"errors[{k}]": v for k, v in errors.items()}}.items():
            if col.shape != (n,):
                raise ValueError(f"{name} has shape {col.shape}, expected ({n},)")
        order = np.argsort(-h, kind="stable")  # coarsest first
        object.__setattr__(self, "h", _readonly(h[order]))
        for name, col in columns.items():
            object.__setattr__(self, name, _readonly(col[order]))
        sorted_errors = {k: _readonly(v[order]) for k, v in errors.items()}
        object.__setattr__(self, "errors", MappingProxyType(sorted_errors))

    @property
    def norms(self) -> tuple[str, ...]:
        """Norms of the table, in insertion order."""
        return tuple(self.errors)

    @property
    def n_levels(self) -> int:
        return self.h.size

    def _error(self, norm: str) -> np.ndarray:
        if norm not in self.errors:
            raise ValueError(f"norm {norm!r} not in this study (available: {self.norms})")
        return self.errors[norm]

    def _abscissa(self, against: Against) -> np.ndarray:
        if against == "h":
            return self.h
        if against == "ndof":
            return self.ndof.astype(float)
        raise ValueError(f"against must be 'h' or 'ndof', got {against!r}")

    def order(self, norm: str, *, against: Against = "h", last: int | None = None) -> float:
        r"""Observed order by least squares (see :func:`observed_order`).

        ``against="h"`` gives :math:`p` in :math:`e \approx C h^p`;
        ``against="ndof"`` gives :math:`-\mathrm d\log e/\mathrm d\log N` (that is
        :math:`p/d`). ``last=k`` fits only the ``k`` finest levels (asymptotic regime).
        """
        x, e = self._abscissa(against), self._error(norm)
        if last is not None:
            if last < 2:
                raise ValueError(f"last must be >= 2, got {last}")
            x, e = x[-last:], e[-last:]
        slope = observed_order(x, e)
        return slope if against == "h" else -slope

    def local_orders(self, norm: str, *, against: Against = "h") -> np.ndarray:
        """Orders between successive levels (see :func:`local_orders`), coarsest pair first."""
        p = local_orders(self._abscissa(against), self._error(norm))
        return p if against == "h" else -p

    def to_csv(self, path: str | Path) -> Path:
        """Write the table to ``path`` (parent directories are created).

        Columns: ``h, ndof, err_<norm>..., order_<norm>..., cpu_time, wall_time``.
        ``order_<norm>`` is the local order between a level and the previous (coarser)
        one: empty on the first row, and wherever an error is not positive. Floats are
        written with 17 significant digits, so they are read back exactly.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        orders = {k: _pairwise_orders_or_nan(self.h, v) for k, v in self.errors.items()}

        def fmt(v: float) -> str:
            return "" if np.isnan(v) else f"{v:.17g}"

        header = [
            "h",
            "ndof",
            *(f"err_{k}" for k in self.norms),
            *(f"order_{k}" for k in self.norms),
            "cpu_time",
            "wall_time",
        ]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(header)
            for i in range(self.n_levels):
                writer.writerow(
                    [
                        fmt(self.h[i]),
                        str(int(self.ndof[i])),
                        *(fmt(self.errors[k][i]) for k in self.norms),
                        *("" if i == 0 else fmt(orders[k][i - 1]) for k in self.norms),
                        fmt(self.cpu_time[i]),
                        fmt(self.wall_time[i]),
                    ]
                )
        return path

    def plot(
        self,
        norms: Iterable[str] | None = None,
        *,
        ax: Axes | None = None,
        against: Against = "h",
        reference_order: float | None = None,
    ) -> Axes:
        r"""Log-log plot of the errors, with an optional reference slope.

        The reference line :math:`C h^p` (or :math:`C N^{-p}` with ``against="ndof"``)
        is dashed and anchored at half the error of the first plotted norm on the
        finest level, so that it runs just below the data.
        """
        import matplotlib.pyplot as plt

        norms = self.norms if norms is None else tuple(norms)
        if ax is None:
            _, ax = plt.subplots()
        x = self._abscissa(against)
        prefix = f"{self.label} " if self.label else ""
        for norm in norms:
            ax.loglog(x, self._error(norm), marker="o", label=f"{prefix}{norm}")
        if reference_order is not None:
            p = reference_order if against == "h" else -reference_order
            x_ref, e_ref = x[-1], 0.5 * self._error(norms[0])[-1]
            symbol = "h" if against == "h" else "N"
            exponent = f"{p:g}"
            ax.loglog(
                x,
                e_ref * (x / x_ref) ** p,
                linestyle="--",
                color="0.4",
                label=rf"$O({symbol}^{{{exponent}}})$",
            )
        ax.set_xlabel("h" if against == "h" else "degrees of freedom")
        ax.set_ylabel("error")
        ax.legend()
        return ax


def convergence_study(
    solver: Solver,
    problem: Problem,
    resolutions: Iterable[int],
    norms: Iterable[str] = ("L2", "Linf"),
    *,
    dt: float | Callable[[int], float] | None = None,
    label: str | None = None,
) -> ConvergenceStudy:
    """Solve ``problem`` at each resolution and tabulate the errors.

    Each level calls ``solver.solve(problem, n, dt)`` then
    ``solution.error(problem.u_exact, norm, grad_u_exact=problem.grad_u_exact)``.

    Parameters
    ----------
    resolutions : iterable of int
        At least two resolutions (their meaning is the solver's, see :meth:`Solver.solve`).
    norms : iterable of str
        Norms among ``"L1"``, ``"L2"``, ``"Linf"``, ``"H1semi"``; ``"H1semi"`` needs
        ``problem.grad_u_exact``.
    dt : float, callable or None
        Time step, either fixed or as a function of the resolution (e.g. ``dt ∝ h``).
    label : str, optional
        Name of the study; defaults to ``solver.name``.
    """
    if problem.u_exact is None:
        raise ValueError("a convergence study needs a problem with u_exact")
    norms = tuple(norms)
    unknown = [n for n in norms if n not in NORMS]
    if unknown or not norms:
        raise ValueError(f"norms must be a non-empty subset of {NORMS}, got {norms}")
    if "H1semi" in norms and problem.grad_u_exact is None:
        raise ValueError("the H1 seminorm needs a problem with grad_u_exact")
    resolutions = list(resolutions)
    if len(resolutions) < 2:
        raise ValueError("a convergence study needs at least two resolutions")

    h, ndof, cpu, wall = [], [], [], []
    errors: dict[str, list[float]] = {n: [] for n in norms}
    for n in resolutions:
        step = dt(n) if callable(dt) else dt
        sol = solver.solve(problem, n, step)
        h.append(sol.h)
        ndof.append(sol.ndof)
        cpu.append(sol.cpu_time)
        wall.append(sol.wall_time)
        for norm in norms:
            errors[norm].append(sol.error(problem.u_exact, norm, grad_u_exact=problem.grad_u_exact))
    return ConvergenceStudy(
        h=np.array(h),
        ndof=np.array(ndof),
        errors={k: np.array(v) for k, v in errors.items()},
        cpu_time=np.array(cpu),
        wall_time=np.array(wall),
        label=solver.name if label is None else label,
    )
