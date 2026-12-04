r"""Boundary conditions.

A boundary condition is attached to a labelled part of the boundary
:math:`\Gamma` (see :attr:`numbench.core.domain.Domain.boundary_labels`).

- :class:`Dirichlet`: :math:`u = g(\mathbf x, t)` on :math:`\Gamma`;
- :class:`Neumann`: :math:`\partial u / \partial n = g(\mathbf x, t)` on :math:`\Gamma`,
  with :math:`n` the outward unit normal;
- :class:`Periodic`: must be set on both opposite faces of a box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from numbench.core.fields import as_field


class BoundaryCondition:
    """Base class of all boundary conditions."""


@dataclass(frozen=True)
class Dirichlet(BoundaryCondition):
    r"""Dirichlet condition :math:`u = g`. ``g`` is a float or a scalar field ``g(x, t)``."""

    g: Any = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "g", as_field(self.g))


@dataclass(frozen=True)
class Neumann(BoundaryCondition):
    r"""Neumann condition :math:`\partial u/\partial n = g` (outward normal).

    ``g`` is a float or a scalar field ``g(x, t)``.
    """

    g: Any = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "g", as_field(self.g))


@dataclass(frozen=True)
class Periodic(BoundaryCondition):
    """Periodic condition; must be set on both opposite faces."""
