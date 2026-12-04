"""Step 0.1: the package skeleton is installed and importable.

Also keeps the suite non-empty: pytest exits with code 5 when it collects
no test at all, which would turn the CI red.
"""

import importlib

import pytest

import numbench

SUBPACKAGES = ["core", "mesh", "linalg", "fd", "fv", "fem", "spectral", "sciml", "viz", "bench"]


def test_version_comes_from_installed_metadata():
    assert numbench.__version__ != "0.0.0+unknown", "run `pip install -e .` first"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_importable(name):
    importlib.import_module(f"numbench.{name}")
