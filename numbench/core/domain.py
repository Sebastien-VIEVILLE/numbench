r"""Computational domains :math:`\Omega \subset \mathbb R^d`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from numbench.core.boundary import BoundaryCondition, Periodic

_AXES = "xyz"


class Domain(ABC):
    """A domain with a labelled boundary.

    Every boundary label must receive exactly one boundary condition.
    Meshed domains (gmsh) will provide their own labels, e.g. ``"inlet"``.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Space dimension d."""

    @property
    @abstractmethod
    def boundary_labels(self) -> tuple[str, ...]:
        """Labels of the parts of the boundary."""

    def validate_bc(self, bc: Mapping[str, BoundaryCondition]) -> None:
        """Raise ``ValueError`` unless ``bc`` assigns one condition to every label."""
        labels = set(self.boundary_labels)
        missing = labels - set(bc)
        unknown = set(bc) - labels
        if missing or unknown:
            raise ValueError(
                f"boundary conditions do not match the boundary labels {self.boundary_labels}: "
                f"missing {sorted(missing)}, unknown {sorted(unknown)}"
            )
        for label, cond in bc.items():
            if not isinstance(cond, BoundaryCondition):
                raise ValueError(f"bc[{label!r}] is not a BoundaryCondition: {cond!r}")


@dataclass(frozen=True)
class Box(Domain):
    r"""Axis-aligned box :math:`\prod_k [\mathrm{lower}_k, \mathrm{upper}_k]`, d = 1, 2 or 3.

    ``Box(0, 1)`` is the unit interval, ``Box((0, 0), (1, 1))`` the unit square.
    Boundary labels: ``xmin``, ``xmax``, ``ymin``, ``ymax``, ``zmin``, ``zmax``.
    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __post_init__(self) -> None:
        lo = np.atleast_1d(np.asarray(self.lower, dtype=float))
        hi = np.atleast_1d(np.asarray(self.upper, dtype=float))
        if lo.ndim != 1 or lo.shape != hi.shape:
            raise ValueError(f"lower and upper must have the same length, got {lo} and {hi}")
        if not 1 <= lo.size <= 3:
            raise ValueError(f"Box supports d = 1, 2, 3, got d = {lo.size}")
        if np.any(lo >= hi):
            raise ValueError(f"empty box: need lower < upper on every axis, got {lo} and {hi}")
        object.__setattr__(self, "lower", tuple(float(v) for v in lo))
        object.__setattr__(self, "upper", tuple(float(v) for v in hi))

    @property
    def dim(self) -> int:
        return len(self.lower)

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(hi - lo for lo, hi in zip(self.lower, self.upper, strict=True))

    @property
    def volume(self) -> float:
        return float(np.prod(self.lengths))

    @property
    def boundary_labels(self) -> tuple[str, ...]:
        return tuple(f"{_AXES[k]}{side}" for k in range(self.dim) for side in ("min", "max"))

    def validate_bc(self, bc: Mapping[str, BoundaryCondition]) -> None:
        """Also check that periodic conditions come in pairs of opposite faces."""
        super().validate_bc(bc)
        for k in range(self.dim):
            lo, hi = f"{_AXES[k]}min", f"{_AXES[k]}max"
            if isinstance(bc[lo], Periodic) != isinstance(bc[hi], Periodic):
                raise ValueError(f"Periodic must be set on both {lo} and {hi}")
