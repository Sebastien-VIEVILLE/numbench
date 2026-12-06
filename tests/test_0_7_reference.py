"""Step 0.7: non-regression net (references, slow marker, git pre-commit hook).

Acceptance criterion (deliberate sabotage): changing a coefficient of the DummySolver
makes the reference test fail; restoring it makes it pass again.
"""

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from numbench.core import Box, ConvergenceStudy, Dirichlet, DummySolver, Manufactured, Problem
from numbench.core.mms import t, x, y
from numbench.testing import (
    ITERATIONS_ATOL,
    MIN_RTOL,
    ReferenceMismatch,
    ReferenceStore,
    iterative_rtol,
    study_values,
)

TESTS_DIR = Path(__file__).parent
ROOT = TESTS_DIR.parent
REFERENCE_DIR = TESTS_DIR / "reference"


# --- reference values of the DummySolver ---------------------------------------------


def u_1d(points, time):
    return np.sin(np.pi * points[0])


PROBLEM_1D = Problem(domain=Box(0, 1), nu=0.1, a=1.0, bc=Dirichlet(0.0), u_exact=u_1d)
PROBLEM_2D = Manufactured(
    sp.sin(sp.pi * x) * sp.sin(sp.pi * y) * sp.exp(-t), 2, a=(1.0, -0.5), nu=0.1
).problem(Box((0, 0), (1, 2)), T=0.5)


def perturbed(u_exact):
    """A wrong 'exact' solution, so that the stored errors are not zero."""
    return lambda points, time: u_exact(points, time) + 0.01 * np.cos(3 * points[0])


def dummy_values():
    values = {}
    # n = 3 in 2D: with n = 4 on [0, 2], the interior node y = 1 is a zero of sin(pi y)
    for name, problem, n in (("dummy_1d", PROBLEM_1D, 8), ("dummy_2d", PROBLEM_2D, 3)):
        sol = DummySolver().solve(problem, n)
        wrong = perturbed(problem.u_exact)
        interior = (slice(1, -1),) * sol.values.ndim
        values[name] = {
            "ndof": sol.ndof,
            "h": sol.h,
            # boundary values are round-off level (sin(pi) ~ 1e-16, machine-dependent)
            "interior_values": sol.values[interior],
            "errors": {norm: sol.error(wrong, norm) for norm in ("L1", "L2", "Linf")},
        }
    return values


# --- acceptance criterion: reference and deliberate sabotage -------------------------


def test_dummy_solver_matches_its_reference(check_reference):
    check_reference("0.7", dummy_values())


SABOTAGES = {
    "cell-volume-coefficient": lambda sol: dataclasses.replace(
        sol, cell_volume=sol.cell_volume * (1 + 1e-4)
    ),
    "mesh-size": lambda sol: dataclasses.replace(sol, h=sol.h * (1 + 1e-4)),
    "nodal-values": lambda sol: dataclasses.replace(sol, values=sol.values * (1 + 1e-4)),
}


@pytest.mark.parametrize("sabotage", SABOTAGES.values(), ids=SABOTAGES.keys())
def test_sabotaged_dummy_solver_fails_its_reference(sabotage, check_reference, monkeypatch):
    check_reference("0.7", dummy_values())  # genuine solver (creates it with --update-reference)
    read_only = ReferenceStore(REFERENCE_DIR)  # never writes, even with --update-reference
    original = DummySolver._solve

    def sabotaged_solve(self, problem, resolution, dt):
        return sabotage(original(self, problem, resolution, dt))

    monkeypatch.setattr(DummySolver, "_solve", sabotaged_solve)
    with pytest.raises(ReferenceMismatch, match="does not match"):
        read_only.check("0.7", dummy_values())
    monkeypatch.undo()
    read_only.check("0.7", dummy_values())  # restored: passes again


# --- the --update-reference option, end to end -----------------------------------------

CONFTEST = (TESTS_DIR / "conftest.py").read_text(encoding="utf-8")


def write_demo_test(pytester, value):
    pytester.makepyfile(
        test_9_9_demo=f"""
        def test_demo(check_reference):
            check_reference("9.9", {{"x": {value!r}, "n": 3}})
        """
    )


def test_update_reference_option_end_to_end(pytester):
    pytester.makeconftest(CONFTEST)
    reference = pytester.path / "reference" / "9.9.json"
    write_demo_test(pytester, 1.5)

    result = pytester.runpytest()  # no reference yet: red
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*9.9/x: no reference stored*", "*--update-reference*"])
    assert not reference.exists()

    result = pytester.runpytest("--update-reference")  # creates it: green
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*updated references*", "9.9.json: x, n"])
    assert json.loads(reference.read_text(encoding="utf-8")) == {"n": 3, "x": 1.5}

    result = pytester.runpytest()  # frozen: green
    result.assert_outcomes(passed=1)

    write_demo_test(pytester, 1.5 * (1 + 1e-5))  # silent change of 1e-5: red
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*9.9/x: * computed, 1.5 in the reference*"])


# --- ReferenceStore ------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    return ReferenceStore(tmp_path)


@pytest.fixture
def writer(tmp_path):
    return ReferenceStore(tmp_path, update=True)


def test_round_trip_is_exact(tmp_path, writer, store):
    values = {
        "a": 0.1 + 0.2,
        "n": np.int64(17),
        "arr": np.array([[1.0, 2.5], [1e-10, 3.0]]),
        "nested": {"L2": np.float64(1 / 3)},
    }
    writer.check("1.1", values)
    path = tmp_path / "1.1.json"
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    stored = json.loads(raw)
    assert stored == {
        "a": 0.1 + 0.2,
        "arr": [[1.0, 2.5], [1e-10, 3.0]],
        "n": 17,
        "nested": {"L2": 1 / 3},
    }
    assert isinstance(stored["n"], int)
    assert list(stored) == sorted(stored)  # sorted keys: stable diffs
    assert writer.updated == [(path, ["a", "n", "arr", "nested"])]
    store.check("1.1", values)  # identical values pass in read-only mode


@pytest.mark.parametrize("factor", [1 + 0.5e-6, 1 - 0.5e-6])
def test_float_within_default_rtol_passes(writer, store, factor):
    writer.check("1.1", {"e": 0.0123})
    store.check("1.1", {"e": 0.0123 * factor})


@pytest.mark.parametrize("factor", [1 + 2e-6, 1 - 2e-6])
def test_float_beyond_default_rtol_fails(writer, store, factor):
    writer.check("1.1", {"e": 0.0123})
    with pytest.raises(ReferenceMismatch, match=r"1\.1/e: .*relative difference 2\.00e-06"):
        store.check("1.1", {"e": 0.0123 * factor})
    store.check("1.1", {"e": 0.0123 * factor}, rtol=1e-5)  # a wider tolerance accepts it


def test_atol_for_values_near_zero(writer, store):
    writer.check("2.1", {"z": 1e-15})
    with pytest.raises(ReferenceMismatch):
        store.check("2.1", {"z": 3e-15})
    store.check("2.1", {"z": 3e-15}, atol=1e-12)


def test_round_off_entries_of_an_array_are_rejected(writer, tmp_path):
    # sin(pi) ~ 1.2e-16 next to values of order 1: machine-dependent noise
    field = np.sin(np.pi * np.linspace(0, 1, 5))
    with pytest.raises(ValueError, match="round-off level"):
        writer.check("1.4", {"field": field})
    assert not (tmp_path / "1.4.json").exists()
    writer.check("1.4", {"field": field}, atol=1e-12)  # an explicit atol covers them
    writer.check("1.4", {"exact_zeros": [1.0, 0.0, -0.5]})  # exact zeros are fine
    writer.check("1.4", {"errors": [1e-1, 1e-5, 1e-9]})  # decades of convergence are fine


def test_integers_are_exact_unless_atol(writer, store):
    writer.check("3.2", {"ndof": 1_048_576, "iterations": [10, 20, 40]})
    with pytest.raises(ReferenceMismatch, match="1048577 computed, 1048576 in the reference"):
        store.check("3.2", {"ndof": 1_048_577})  # exact even where rtol * value > 1
    store.check("3.2", {"iterations": [11, 19, 40]}, atol=ITERATIONS_ATOL)
    with pytest.raises(ReferenceMismatch, match=r"1 of 3 entries differ; worst at index \(2,\)"):
        store.check("3.2", {"iterations": [11, 19, 42]}, atol=ITERATIONS_ATOL)


@pytest.mark.parametrize(
    "values, message",
    [
        ({"errors": {"L1": 1.0}}, "2.1/errors/L2: in the reference but not computed"),
        (
            {"errors": {"L1": 1.0, "L2": 2.0, "Linf": 3.0}},
            "2.1/errors/Linf: computed but not in the reference",
        ),
        ({"errors": 1.0}, "2.1/errors: a value computed, a mapping in the reference"),
        ({"arr": [1.0, 2.0]}, "2.1/arr: shape (2,) computed, (3,) in the reference"),
        (
            {"arr": [1.0, 2.0, 3.1]},
            "2.1/arr: 1 of 3 entries differ; worst at index (2,): 3.1 computed, 3.0 in the "
            "reference (relative difference 3.33e-02)",
        ),
        ({"other": 1.0}, "2.1/other: no reference stored"),
    ],
)
def test_structure_and_shape_must_match(writer, store, values, message):
    writer.check("2.1", {"errors": {"L1": 1.0, "L2": 2.0}, "arr": [1.0, 2.0, 3.0]})
    with pytest.raises(ReferenceMismatch, match=re.escape(message)) as info:
        store.check("2.1", values)
    assert "--update-reference" in str(info.value)


def test_missing_file_fails_without_update(store, tmp_path):
    with pytest.raises(ReferenceMismatch, match="no reference stored"):
        store.check("1.3", {"a": 1.0})
    assert not (tmp_path / "1.3.json").exists()


def test_update_rewrites_only_what_changed(tmp_path, writer):
    path = tmp_path / "1.2.json"
    writer.check("1.2", {"a": 1.0, "b": 2.0})
    writer.updated.clear()
    writer.check("1.2", {"a": 1.0 * (1 + 1e-9)})  # within tolerance: file untouched
    assert writer.updated == []
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1.0, "b": 2.0}
    writer.check("1.2", {"a": 1.5})  # out of tolerance: rewritten, "b" kept
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1.5, "b": 2.0}
    assert writer.updated == [(path, ["a"])]


def test_bonus_case_ids(writer, tmp_path):
    writer.check("B3", {"a": 1.0})
    assert (tmp_path / "B3.json").exists()


@pytest.mark.parametrize("kwargs", [{"rtol": 1e-7}, {"rtol": 0.0}, {"atol": -1.0}])
def test_tolerance_guards(writer, kwargs):
    with pytest.raises(ValueError):
        writer.check("1.1", {"a": 1.0}, **kwargs)


@pytest.mark.parametrize(
    "values, exc",
    [
        ({"a": np.nan}, ValueError),
        ({"a": [1.0, np.inf]}, ValueError),
        ({"a": "text"}, TypeError),
        ({"a": True}, TypeError),
        ({"a": None}, TypeError),
        ({"a": [[1.0], [1.0, 2.0]]}, TypeError),  # ragged
        ({1: 1.0}, TypeError),
        ({}, TypeError),
        ({"cpu_time": 0.1}, ValueError),
        ({"errors": {"wall_time": 0.1}}, ValueError),
        ({"n_threads": 4}, ValueError),
    ],
)
def test_invalid_values_are_rejected_even_in_update_mode(writer, tmp_path, values, exc):
    with pytest.raises(exc):
        writer.check("1.1", values)
    assert not (tmp_path / "1.1.json").exists()


@pytest.mark.parametrize("case", ["1", "1.2.3", "x.y", "../0.7", "B", "b2", 1.2])
def test_invalid_case_ids(writer, case):
    with pytest.raises(ValueError):
        writer.check(case, {"a": 1.0})


def test_iterative_rtol():
    assert MIN_RTOL == 1e-6
    assert iterative_rtol(1e-12) == MIN_RTOL
    assert iterative_rtol(1e-6) == pytest.approx(1e-4)
    assert iterative_rtol(1e-3) == pytest.approx(0.1)


def test_study_values_never_contain_timings(writer):
    study = ConvergenceStudy(
        h=np.array([0.1, 0.05]),
        ndof=np.array([11, 21]),
        errors={"L2": np.array([1e-2, 2.5e-3])},
        cpu_time=np.array([0.5, 1.0]),
        wall_time=np.array([0.6, 1.1]),
    )
    values = study_values(study)
    assert set(values) == {"h", "ndof", "errors"}
    writer.check("1.1", {"poisson": values})
    assert writer.load("1.1")["poisson"] == {
        "errors": {"L2": [0.01, 0.0025]},
        "h": [0.1, 0.05],
        "ndof": [11, 21],
    }


# --- conventions ---------------------------------------------------------------------

TEST_FILE = re.compile(r"^test_(\d+_\d+|B\d+)_[a-z0-9_]+\.py$")
REFERENCE_FILE = re.compile(r"^(\d+\.\d+|B\d+)\.json$")


def test_test_files_follow_the_naming_convention():
    names = sorted(p.name for p in TESTS_DIR.glob("test_*.py"))
    assert "test_0_7_reference.py" in names
    assert [n for n in names if not TEST_FILE.match(n)] == []


def test_every_reference_belongs_to_a_test_file():
    for ref in REFERENCE_DIR.glob("*.json"):
        assert REFERENCE_FILE.match(ref.name), ref.name
        prefix = ref.stem.replace(".", "_")
        assert list(TESTS_DIR.glob(f"test_{prefix}_*.py")), f"no test file for {ref.name}"


def test_slow_marker_is_registered(pytestconfig):
    assert any(line.startswith("slow:") for line in pytestconfig.getini("markers"))


def test_git_pre_commit_hook_runs_ruff_and_fast_tests():
    raw = (ROOT / ".githooks" / "pre-commit").read_bytes()
    assert raw.startswith(b"#!/bin/sh\n")
    assert b"\r" not in raw  # CRLF would break sh in a Windows checkout
    text = raw.decode("utf-8")
    for command in ("-m ruff check .", "-m ruff format --check .", '-m pytest -m "not slow"'):
        assert command in text
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"^\.githooks/\*\s.*\beol=lf\b", attributes, re.MULTILINE)
