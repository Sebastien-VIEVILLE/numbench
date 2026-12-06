"""Shared pytest configuration: reference results of the non-regression net (step 0.7).

``check_reference("X.Y", values, rtol=1e-6, atol=0)`` compares ``values`` to
``tests/reference/X.Y.json`` (see :mod:`numbench.testing` for the tolerances).
``pytest --update-reference`` writes the computed values instead of failing: only with
the user's explicit agreement, then review ``git diff tests/reference``.
"""

from pathlib import Path

import pytest

from numbench.testing import ReferenceStore

REFERENCE_DIR = Path(__file__).parent / "reference"
_STORE = pytest.StashKey[ReferenceStore]()


def pytest_addoption(parser):
    parser.addoption(
        "--update-reference",
        action="store_true",
        default=False,
        help=(
            "write missing or differing values to tests/reference/ instead of failing "
            "(only with the user's explicit agreement)"
        ),
    )


def pytest_configure(config):
    update = config.getoption("--update-reference")
    config.stash[_STORE] = ReferenceStore(REFERENCE_DIR, update=update)


def pytest_report_header(config):
    if config.getoption("--update-reference"):
        return f"--update-reference: differing references in {REFERENCE_DIR} will be rewritten"
    return None


@pytest.fixture
def check_reference(request):
    """``check_reference("X.Y", values, rtol=1e-6, atol=0)``: compare to the reference."""
    return request.config.stash[_STORE].check


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    store = config.stash.get(_STORE, None)
    if store is None or not store.updated:
        return
    terminalreporter.section("updated references")
    for path, keys in store.updated:
        terminalreporter.write_line(f"{path.name}: {', '.join(keys)}")
    terminalreporter.write_line("Review the changes with `git diff tests/reference`.")
