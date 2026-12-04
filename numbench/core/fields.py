r"""Scalar and vector fields.

Point convention used throughout numbench: a set of points is an array ``x`` of
shape ``(d, ...)`` whose first axis carries the coordinates, so that ``x[0]`` is
the first coordinate, ``x[1]`` the second, etc. The trailing shape ``(...)`` is
arbitrary: a list of points ``(d, n)`` or a grid ``(d, nx, ny)`` built with
``np.meshgrid(..., indexing="ij")``.

- a scalar field ``g(x, t)`` returns an array of shape ``(...)``;
- a vector field ``a(x, t)`` returns an array of shape ``(d, ...)``;
- the initial condition ``u0(x)`` takes no time argument;
- for a stationary problem, fields are called with ``t=None``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

Field = Callable[..., np.ndarray]


@dataclass(frozen=True)
class ConstantField:
    """A field that is constant in space and time.

    ``value`` is a float (scalar field) or a tuple of floats (vector field).
    Solvers may test ``isinstance(field, ConstantField)`` and read ``value``
    when a constant coefficient allows a simpler scheme.
    """

    value: float | tuple[float, ...]

    def __post_init__(self) -> None:
        v = np.asarray(self.value, dtype=float)
        if v.ndim > 1:
            raise ValueError(f"constant field must be a scalar or a vector, got shape {v.shape}")
        normalized = float(v) if v.ndim == 0 else tuple(float(c) for c in v)
        object.__setattr__(self, "value", normalized)

    @property
    def is_vector(self) -> bool:
        return isinstance(self.value, tuple)

    def __call__(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        shape = np.shape(x)[1:]
        if not self.is_vector:
            return np.full(shape, self.value)
        v = np.asarray(self.value)
        return np.broadcast_to(v.reshape((v.size,) + (1,) * len(shape)), (v.size, *shape)).copy()


def as_field(value: Any) -> Field:
    """Return ``value`` unchanged if it is callable, else wrap it in a :class:`ConstantField`."""
    if callable(value):
        return value
    return ConstantField(value)
