r"""Reference results for non-regression tests.

A *reference* freezes the numbers produced by a validated step of PLAN.md (error
tables, masses, shock speeds...) in ``tests/reference/X.Y.json``. Later runs compare
their values to it, so that a silent change of result is detected even when the
observed order is still right.

Comparison, element by element, with :math:`v` the computed value and
:math:`v_\mathrm{ref}` the stored one:

* floats: :math:`|v - v_\mathrm{ref}| \le \mathrm{atol} + \mathrm{rtol}\,|v_\mathrm{ref}|`;
* integers (degrees of freedom, iteration counts): :math:`|v - v_\mathrm{ref}| \le \mathrm{atol}`,
  i.e. exact by default;
* shapes and nested keys must match exactly.

Tolerances (rule 7.2 of PLAN.md):

* direct computations: ``rtol = 1e-6``, the default and the minimum (the CI on Linux and
  the Windows workstation use different BLAS, so a tighter tolerance is machine-dependent);
* results of an iterative solver: ``rtol = iterative_rtol(stop_tolerance)``
  :math:`= \max(10^{-6},\, 100\,\varepsilon_\mathrm{stop})`;
* iteration counts: ``atol = ITERATIONS_ATOL`` (±1);
* SciML: a wide ``rtol`` chosen by the step.

Never store CPU times, thread counts or other machine-dependent values (keys that name
them are rejected), nor values at round-off level such as a conservation error of
1e-15: test those against a threshold instead. Inside an array, a non-zero entry below
``ROUND_OFF`` :math:`= 10^{-12}` times the array maximum is rejected unless ``atol``
covers it (e.g. :math:`\sin\pi \approx 10^{-16}` among values of order 1).

In the test suite, use the ``check_reference`` fixture of ``tests/conftest.py``.
``pytest --update-reference`` writes the computed values instead of failing, and is
only run with the user's explicit agreement.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numbench.core.convergence import ConvergenceStudy

MIN_RTOL = 1e-6
ITERATIONS_ATOL = 1
ROUND_OFF = 1e-12

_CASE = re.compile(r"^(\d+\.\d+|B\d+)$")
_MACHINE_DEPENDENT_KEY = re.compile(r"cpu|wall_time|elapsed|thread", re.IGNORECASE)
_UPDATE_HINT = (
    "If this change is intended, regenerate the reference with `pytest --update-reference` "
    "-- only with the user's explicit agreement."
)


class ReferenceMismatch(AssertionError):
    """The computed values differ from the stored reference, or no reference exists."""


def iterative_rtol(stop_tolerance: float) -> float:
    r"""Relative tolerance of a result of an iterative solver stopped at ``stop_tolerance``.

    .. math:: \mathrm{rtol} = \max(10^{-6},\; 100\,\varepsilon_\mathrm{stop})
    """
    return max(MIN_RTOL, 100.0 * float(stop_tolerance))


def study_values(study: ConvergenceStudy) -> dict[str, Any]:
    """Reference values of a convergence study: h, ndof and errors, never the timings."""
    return {"h": study.h, "ndof": study.ndof, "errors": dict(study.errors)}


def _normalize(value: Any, path: str) -> Any:
    """Validate ``value`` and convert it to JSON types (dicts, lists, ints, floats)."""
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: keys must be strings, got {key!r}")
            if _MACHINE_DEPENDENT_KEY.search(key):
                raise ValueError(
                    f"{path}/{key}: times, thread counts and other machine-dependent values "
                    "never go in a reference (they belong in results/)"
                )
            out[key] = _normalize(item, f"{path}/{key}")
        return out
    if value is None or isinstance(value, str | bytes):
        raise TypeError(f"{path}: only numbers and arrays of numbers can be stored, got {value!r}")
    try:
        arr = np.asarray(value)
    except ValueError as exc:  # ragged nested lists
        raise TypeError(f"{path}: not a regular array of numbers ({exc})") from None
    if arr.dtype.kind not in "iuf":
        raise TypeError(
            f"{path}: only numbers and arrays of numbers can be stored, got dtype {arr.dtype}"
        )
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError(f"{path}: NaN or infinite values cannot be stored in a reference")
    return arr.tolist()


def _reject_round_off(value: Any, path: str, atol: float) -> None:
    r"""Reject array entries at round-off level relative to their array, unless atol covers them.

    An entry with :math:`0 < |v_i| < 10^{-12} \max_j |v_j|` is noise (e.g. sin(pi) ~ 1e-16 next
    to values of order 1): it may differ between machines, so a relative comparison of it
    is meaningless.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_round_off(item, f"{path}/{key}", atol)
        return
    arr = np.abs(np.asarray(value, dtype=float))
    if arr.size < 2:
        return
    tiny = (arr > 0) & (arr < ROUND_OFF * arr.max()) & (arr > atol)
    if tiny.any():
        i = tuple(int(k) for k in np.unravel_index(np.argmax(tiny), arr.shape))
        raise ValueError(
            f"{path}: entry {i} = {arr[i]:.3g} is at round-off level next to the array maximum "
            f"{arr.max():.3g}; it is machine-dependent: pass atol >= {arr[tiny].max():.1g} "
            "or do not store these entries"
        )


def _kind(value: Any) -> str:
    return "a mapping" if isinstance(value, dict) else "a value"


def _compare(ref: Any, new: Any, path: str, rtol: float, atol: float, out: list[str]) -> None:
    """Append to ``out`` one message per difference between ``ref`` and ``new``."""
    if isinstance(ref, dict) or isinstance(new, dict):
        if not (isinstance(ref, dict) and isinstance(new, dict)):
            out.append(f"{path}: {_kind(new)} computed, {_kind(ref)} in the reference")
            return
        for key in sorted(ref.keys() - new.keys()):
            out.append(f"{path}/{key}: in the reference but not computed")
        for key in sorted(new.keys() - ref.keys()):
            out.append(f"{path}/{key}: computed but not in the reference")
        for key in sorted(ref.keys() & new.keys()):
            _compare(ref[key], new[key], f"{path}/{key}", rtol, atol, out)
        return

    r, n = np.asarray(ref), np.asarray(new)
    if r.shape != n.shape:
        out.append(f"{path}: shape {n.shape} computed, {r.shape} in the reference")
        return
    if r.size == 0:
        return
    integers = r.dtype.kind in "iu" and n.dtype.kind in "iu"
    if integers:
        diff = np.abs(n.astype(np.int64) - r.astype(np.int64))
        bad = diff > atol
    else:
        r, n = r.astype(float), n.astype(float)
        diff = np.abs(n - r)
        bad = diff > atol + rtol * np.abs(r)
    if not bad.any():
        return

    def describe(i: tuple[int, ...]) -> str:
        text = f"{n[i].item()!r} computed, {r[i].item()!r} in the reference"
        if not integers and r[i] != 0:
            text += f" (relative difference {diff[i] / abs(r[i]):.2e})"
        return text

    if r.ndim == 0:
        out.append(f"{path}: {describe(())}")
    else:
        worst = np.unravel_index(np.argmax(np.where(bad, diff, -1)), r.shape)
        worst = tuple(int(k) for k in worst)
        out.append(
            f"{path}: {int(bad.sum())} of {r.size} entries differ; "
            f"worst at index {worst}: {describe(worst)}"
        )


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class ReferenceStore:
    """Reference files ``<directory>/<case>.json``, one per step of PLAN.md.

    Parameters
    ----------
    directory : path
        Folder of the JSON files (``tests/reference`` for the test suite).
    update : bool
        If True, :meth:`check` writes missing or differing entries instead of failing
        (``pytest --update-reference``). Entries within tolerance are left untouched.

    Attributes
    ----------
    updated : list of (Path, list of str)
        Files and top-level keys written in update mode, for the end-of-session summary.
    """

    def __init__(self, directory: str | Path, *, update: bool = False) -> None:
        self.directory = Path(directory)
        self.update = update
        self.updated: list[tuple[Path, list[str]]] = []

    def path(self, case: str) -> Path:
        """File of ``case`` (``"X.Y"``, or ``"B<n>"`` for a bonus step)."""
        if not isinstance(case, str) or not _CASE.match(case):
            raise ValueError(f"case must look like '1.2' or 'B3', got {case!r}")
        return self.directory / f"{case}.json"

    def load(self, case: str) -> dict[str, Any]:
        """Stored entries of ``case`` (empty if the file does not exist)."""
        path = self.path(case)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def check(
        self,
        case: str,
        values: Mapping[str, Any],
        *,
        rtol: float = MIN_RTOL,
        atol: float = 0.0,
    ) -> None:
        """Compare ``values`` (name -> number, array or nested mapping) to the reference.

        Raises :class:`ReferenceMismatch` listing every difference, unless the store
        is in update mode, in which case the differing or missing entries are written.
        """
        rtol, atol = float(rtol), float(atol)
        if not rtol >= MIN_RTOL:
            raise ValueError(
                f"rtol must be >= {MIN_RTOL:g} (a tighter tolerance is machine-dependent), "
                f"got {rtol:g}"
            )
        if not atol >= 0:
            raise ValueError(f"atol must be >= 0, got {atol:g}")
        if not isinstance(values, Mapping) or not values:
            raise TypeError("values must be a non-empty mapping name -> value")
        path = self.path(case)
        new = _normalize(values, case)
        _reject_round_off(new, case, atol)
        stored = self.load(case)

        problems: list[str] = []
        changed: list[str] = []
        for key, value in new.items():
            before = len(problems)
            if key not in stored:
                problems.append(f"{case}/{key}: no reference stored")
            else:
                _compare(stored[key], value, f"{case}/{key}", rtol, atol, problems)
            if len(problems) > before:
                changed.append(key)
        if not problems:
            return

        if self.update:
            stored.update({key: new[key] for key in changed})
            self.directory.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(stored, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            self.updated.append((path, changed))
            return

        lines = "\n  ".join(problems)
        raise ReferenceMismatch(
            f"{_display(path)} does not match the computed values "
            f"(rtol={rtol:g}, atol={atol:g}):\n  {lines}\n{_UPDATE_HINT}"
        )
