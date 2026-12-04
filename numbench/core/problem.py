r"""The model problem: scalar advection-diffusion.

.. math::

    \partial_t u + \mathbf a(\mathbf x, t)\cdot\nabla u - \nu\,\Delta u = f(\mathbf x, t)
    \quad \text{in } \Omega \times (0, T),
    \qquad u(\mathbf x, 0) = u_0(\mathbf x),

with boundary conditions on each labelled part of :math:`\partial\Omega`.
The stationary version (``T=None``) is
:math:`\mathbf a\cdot\nabla u - \nu\,\Delta u = f`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from numbench.core.boundary import BoundaryCondition
from numbench.core.domain import Domain
from numbench.core.fields import ConstantField, as_field


@dataclass(frozen=True, eq=False)
class Problem:
    r"""An advection-diffusion problem.

    Fields follow the point convention of :mod:`numbench.core.fields`
    (``x`` of shape ``(d, ...)``, signature ``(x, t)``, ``t=None`` if stationary).

    Parameters
    ----------
    domain : Domain
    nu : float
        Diffusion coefficient :math:`\nu \ge 0`.
    bc : mapping label -> BoundaryCondition, or a single BoundaryCondition
        A single condition is applied to the whole boundary.
    a : callable, float or sequence of floats, optional
        Velocity :math:`\mathbf a(\mathbf x, t)`, returns shape ``(d, ...)``.
        A constant may be given: a float in 1D, a sequence of length d otherwise.
        Default: no advection.
    f : callable or float
        Source term :math:`f(\mathbf x, t)`. Default 0.
    u0 : callable or float, optional
        Initial condition :math:`u_0(\mathbf x)`; required iff ``T`` is given.
    T : float, optional
        Final time; ``None`` means stationary.
    u_exact, grad_u_exact : callable, optional
        Exact solution :math:`u(\mathbf x, t)` (shape ``(...)``) and its gradient
        (shape ``(d, ...)``), used to compute errors.
    name : str
    """

    domain: Domain
    nu: float
    bc: Mapping[str, BoundaryCondition] | BoundaryCondition
    a: Callable | float | Sequence[float] | None = None
    f: Callable | float = 0.0
    u0: Callable | float | None = None
    T: float | None = None
    u_exact: Callable | None = None
    grad_u_exact: Callable | None = None
    name: str = ""

    def __post_init__(self) -> None:
        d = self.domain.dim
        nu = float(self.nu)
        if nu < 0:
            raise ValueError(f"nu must be >= 0, got {nu}")
        object.__setattr__(self, "nu", nu)

        object.__setattr__(self, "a", _velocity(self.a, d))
        object.__setattr__(self, "f", as_field(self.f))

        bc = self.bc
        if isinstance(bc, BoundaryCondition):
            bc = dict.fromkeys(self.domain.boundary_labels, bc)
        bc = dict(bc)
        self.domain.validate_bc(bc)
        object.__setattr__(self, "bc", MappingProxyType(bc))

        if self.T is None:
            if self.u0 is not None:
                raise ValueError("u0 is given but T is None (stationary problem)")
        else:
            T = float(self.T)
            if T <= 0:
                raise ValueError(f"T must be > 0, got {T}")
            if self.u0 is None:
                raise ValueError("an unsteady problem (T given) needs an initial condition u0")
            object.__setattr__(self, "T", T)
            object.__setattr__(self, "u0", as_field(self.u0))

    @property
    def is_stationary(self) -> bool:
        return self.T is None


def _velocity(a: Callable | float | Sequence[float] | None, d: int) -> Callable:
    if a is None:
        return ConstantField((0.0,) * d)
    if callable(a):
        return a
    v = np.atleast_1d(np.asarray(a, dtype=float))
    if v.shape != (d,):
        raise ValueError(
            f"constant velocity must be a vector of length d = {d} (a float only in 1D), got {a!r}"
        )
    return ConstantField(tuple(v))
