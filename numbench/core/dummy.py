"""A solver that returns the exact solution, to test the common interface.

It samples ``u_exact`` at the nodes of a uniform grid of a :class:`Box` with
``resolution`` cells per direction. Used by the tests of step 0.2 and by the
deliberate-sabotage check of step 0.7.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from numbench.core.domain import Box
from numbench.core.problem import Problem
from numbench.core.solver import Norm, Solution, Solver


@dataclass(eq=False, kw_only=True)
class DummySolution(Solution):
    """Nodal values of the exact solution on a uniform grid."""

    u_exact: Callable = field(repr=False)
    nodes: np.ndarray = field(repr=False)
    cell_volume: float

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.u_exact(np.asarray(x, dtype=float), self.t), dtype=float)

    def error(
        self,
        u_exact: Callable,
        norm: Norm = "L2",
        *,
        grad_u_exact: Callable | None = None,
    ) -> float:
        """Nodal error; L1 and L2 weighted by the cell volume h^d (placeholder quadrature)."""
        if norm == "H1semi":
            raise NotImplementedError("DummySolution has no gradient: H1 seminorm unavailable")
        diff = np.abs(self.values - u_exact(self.nodes, self.t))
        if norm == "L1":
            return float(self.cell_volume * diff.sum())
        if norm == "L2":
            return float(np.sqrt(self.cell_volume * (diff**2).sum()))
        if norm == "Linf":
            return float(diff.max())
        raise ValueError(f"unknown norm {norm!r}")


class DummySolver(Solver):
    """Returns ``u_exact`` sampled at the (resolution + 1)^d nodes of a uniform grid.

    ``h`` is the largest grid step over the axes; ``dt`` is ignored.
    """

    name = "dummy"

    def _solve(self, problem: Problem, resolution: int, dt: float | None) -> DummySolution:
        domain = problem.domain
        if not isinstance(domain, Box):
            raise ValueError("DummySolver only supports Box domains")
        if problem.u_exact is None:
            raise ValueError("DummySolver needs a problem with u_exact")
        n = resolution
        axes = [
            np.linspace(lo, hi, n + 1) for lo, hi in zip(domain.lower, domain.upper, strict=True)
        ]
        nodes = np.stack(np.meshgrid(*axes, indexing="ij"))
        t = problem.T
        values = np.broadcast_to(
            np.asarray(problem.u_exact(nodes, t), dtype=float), nodes.shape[1:]
        ).copy()
        return DummySolution(
            values=values,
            ndof=values.size,
            h=max(domain.lengths) / n,
            t=t,
            u_exact=problem.u_exact,
            nodes=nodes,
            cell_volume=domain.volume / n**domain.dim,
        )
