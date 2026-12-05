r"""Method of manufactured solutions (MMS): SymPy expressions -> NumPy fields.

Choose an exact solution :math:`u(\mathbf x, t)`, then compute the source term that makes
it the solution of the model problem:

.. math::

    f = \partial_t u + \mathbf a\cdot\nabla u - \nu\,\Delta u
      = \partial_t u + \sum_{k=1}^{d} a_k\,\partial_k u - \nu \sum_{k=1}^{d} \partial_k^2 u .

A solver fed with this :math:`f`, the initial condition :math:`u(\mathbf x, 0)` and
boundary data taken from :math:`u` must reproduce :math:`u` up to its discretization
error; :mod:`numbench.core.convergence` then measures the observed order.
Hand derivation of the reference case
:math:`u = \sin(\pi x)\sin(\pi y)e^{-t}`: ``notes/0.4.md``.

Expressions use the symbols :data:`x`, :data:`y`, :data:`z` (coordinates) and :data:`t`
of this module. They carry no assumption, so ``sympy.Symbol("x")`` is the same symbol.

Example::

    import sympy as sp
    from numbench.core import Box
    from numbench.core.mms import Manufactured, t, x, y

    half = sp.Rational(1, 2)
    mms = Manufactured(
        sp.sin(sp.pi * x) * sp.sin(sp.pi * y) * sp.exp(-t), 2,
        a=(-(y - half), x - half), nu=0.01,
    )
    problem = mms.problem(Box((0, 0), (1, 1)), T=1.0)  # Dirichlet u = 0 on the boundary
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import sympy as sp

from numbench.core.boundary import BoundaryCondition, Dirichlet
from numbench.core.domain import Domain
from numbench.core.problem import Problem

x, y, z, t = sp.symbols("x y z t")
COORDINATES: tuple[sp.Symbol, ...] = (x, y, z)


def _scalar_field(expr: sp.Expr, coords: tuple[sp.Symbol, ...]) -> Callable:
    """NumPy scalar field ``g(x, t)``: ``x`` of shape ``(d, ...)`` -> array of shape ``(...)``."""
    fn = sp.lambdify([*coords, t], expr, modules="numpy")
    depends_on_t = t in expr.free_symbols
    d = len(coords)

    def field(points: np.ndarray, time: float | None = None) -> np.ndarray:
        X = np.asarray(points, dtype=float)
        if X.ndim == 0 or X.shape[0] != d:
            raise ValueError(f"points must have shape (d, ...) with d = {d}, got {X.shape}")
        if time is None and depends_on_t:
            raise ValueError("this field depends on t: t=None is only allowed if it does not")
        out = fn(*X, 0.0 if time is None else time)
        return np.broadcast_to(np.asarray(out, dtype=float), X.shape[1:]).copy()

    field.__doc__ = f"NumPy field generated from the SymPy expression {expr}."
    return field


def _vector_field(exprs: Sequence[sp.Expr], coords: tuple[sp.Symbol, ...]) -> Callable:
    """NumPy vector field ``v(x, t)``: ``x`` of shape ``(d, ...)`` -> array ``(d, ...)``."""
    components = [_scalar_field(e, coords) for e in exprs]

    def field(points: np.ndarray, time: float | None = None) -> np.ndarray:
        return np.stack([c(points, time) for c in components])

    return field


class Manufactured:
    r"""A manufactured solution of the advection-diffusion problem in dimension d.

    Parameters
    ----------
    u : SymPy expression
        Exact solution in the coordinates ``(x, y, z)[:d]`` and, if unsteady, ``t``.
    d : int
        Space dimension, 1, 2 or 3.
    a : None, number or sequence of length d, optional
        Velocity :math:`\mathbf a(\mathbf x, t)`; components are numbers or SymPy
        expressions. A single number is only allowed in 1D. Default: no advection.
    nu : float
        Diffusion coefficient :math:`\nu \ge 0`.

    Attributes
    ----------
    u_expr, f_expr : SymPy expressions
        :math:`u` and :math:`f = \partial_t u + \mathbf a\cdot\nabla u - \nu\Delta u`.
    grad_expr, a_expr : tuples of SymPy expressions
        :math:`\nabla u` and :math:`\mathbf a`.
    u, f : callables ``(x, t) -> (...)``
    grad_u, a : callables ``(x, t) -> (d, ...)``
        NumPy fields following the point convention of :mod:`numbench.core.fields`.
    """

    def __init__(self, u: Any, d: int, *, a: Any = None, nu: float = 0.0) -> None:
        if d not in (1, 2, 3):
            raise ValueError(f"d must be 1, 2 or 3, got {d}")
        nu = float(nu)
        if nu < 0:
            raise ValueError(f"nu must be >= 0, got {nu}")
        coords = COORDINATES[:d]

        u_expr = sp.sympify(u)
        if a is None:
            a_seq: tuple = (0,) * d
        else:
            a_seq = (a,) if np.ndim(a) == 0 else tuple(a)
        if len(a_seq) != d:
            raise ValueError(f"a must have d = {d} components (a number only in 1D), got {a!r}")
        a_expr = tuple(sp.sympify(c) for c in a_seq)

        allowed = set(coords) | {t}
        for name, expr in [("u", u_expr), *((f"a[{k}]", c) for k, c in enumerate(a_expr))]:
            unknown = expr.free_symbols - allowed
            if unknown:
                raise ValueError(
                    f"{name} contains symbols {sorted(map(str, unknown))}; "
                    f"only {[str(s) for s in coords]} and t are allowed in dimension {d}"
                )

        grad_expr = tuple(sp.diff(u_expr, c) for c in coords)
        laplacian = sum(sp.diff(u_expr, c, 2) for c in coords)
        advection = sum(ak * gk for ak, gk in zip(a_expr, grad_expr, strict=True))
        f_expr = sp.diff(u_expr, t) + advection - sp.Float(nu) * laplacian

        self.d = d
        self.nu = nu
        self.u_expr = u_expr
        self.a_expr = a_expr
        self.grad_expr = grad_expr
        self.f_expr = f_expr
        self.u = _scalar_field(u_expr, coords)
        self.f = _scalar_field(f_expr, coords)
        self.grad_u = _vector_field(grad_expr, coords)
        self.a = _vector_field(a_expr, coords)

    def u0(self, points: np.ndarray) -> np.ndarray:
        r"""Initial condition :math:`u(\mathbf x, 0)`."""
        return self.u(points, 0.0)

    @property
    def is_stationary(self) -> bool:
        """True if neither u nor a depends on t."""
        return all(t not in e.free_symbols for e in (self.u_expr, *self.a_expr))

    @property
    def has_constant_velocity(self) -> bool:
        return all(not c.free_symbols for c in self.a_expr)

    def problem(
        self,
        domain: Domain,
        *,
        T: float | None = None,
        bc: BoundaryCondition | dict[str, BoundaryCondition] | None = None,
        name: str = "",
    ) -> Problem:
        """Build the :class:`Problem` whose exact solution is ``u``.

        ``bc`` defaults to the Dirichlet condition :math:`g = u` on the whole boundary.
        A constant velocity is passed as a tuple (it becomes a ``ConstantField``).
        ``T=None`` (stationary problem) requires u and a independent of t.
        """
        if domain.dim != self.d:
            raise ValueError(f"domain has dimension {domain.dim}, this solution {self.d}")
        if T is None and not self.is_stationary:
            raise ValueError("u or a depends on t: give a final time T (unsteady problem)")
        a = tuple(float(c) for c in self.a_expr) if self.has_constant_velocity else self.a
        return Problem(
            domain=domain,
            nu=self.nu,
            bc=Dirichlet(self.u) if bc is None else bc,
            a=a,
            f=self.f,
            u0=None if T is None else self.u0,
            T=T,
            u_exact=self.u,
            grad_u_exact=self.grad_u,
            name=name,
        )
