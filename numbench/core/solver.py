"""Common solver interface: :class:`Solver` produces a :class:`Solution`."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from numbench.core.problem import Problem

Norm = Literal["L1", "L2", "Linf", "H1semi"]
NORMS: tuple[str, ...] = ("L1", "L2", "Linf", "H1semi")


@dataclass(eq=False)
class Solution(ABC):
    """Discrete solution returned by a solver.

    Attributes
    ----------
    values : ndarray
        Degrees of freedom of the method (nodal values, cell averages, modes...).
    ndof : int
        Number of degrees of freedom.
    h : float
        Characteristic mesh size, used by convergence studies.
    t : float or None
        Time of the solution (final time), ``None`` for a stationary problem.
    cpu_time, wall_time : float
        Process CPU time and elapsed time of the solve, in seconds
        (filled in by :meth:`Solver.solve`).
    """

    values: np.ndarray
    ndof: int
    h: float
    t: float | None
    cpu_time: float = 0.0
    wall_time: float = 0.0

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Value of the discrete solution at points ``x`` of shape ``(d, ...)``; for figures."""

    @abstractmethod
    def error(
        self,
        u_exact: Callable,
        norm: Norm = "L2",
        *,
        grad_u_exact: Callable | None = None,
    ) -> float:
        """Error against ``u_exact(x, t)`` in the given norm, with the method's own quadrature.

        ``grad_u_exact`` is required for the H1 seminorm (``norm="H1semi"``).
        """


class Solver(ABC):
    """A discretization method. Subclasses implement :meth:`_solve`."""

    name: str = "solver"

    def solve(self, problem: Problem, resolution: int, dt: float | None = None) -> Solution:
        """Solve ``problem`` and time the solve.

        ``resolution`` is a positive integer whose meaning each solver documents
        (cells per direction, elements, modes...). ``dt=None`` lets the solver
        choose the time step (or means a stationary problem).
        """
        if isinstance(resolution, bool) or not isinstance(resolution, int | np.integer):
            raise ValueError(f"resolution must be an integer, got {resolution!r}")
        if resolution < 1:
            raise ValueError(f"resolution must be >= 1, got {resolution}")
        if dt is not None and dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        cpu0, wall0 = time.process_time(), time.perf_counter()
        solution = self._solve(problem, int(resolution), dt)
        solution.cpu_time = time.process_time() - cpu0
        solution.wall_time = time.perf_counter() - wall0
        return solution

    @abstractmethod
    def _solve(self, problem: Problem, resolution: int, dt: float | None) -> Solution:
        """Method-specific solve; called by :meth:`solve`."""
