"""numbench: a test bench for numerical methods for PDEs.

Finite differences, finite volumes, finite elements, spectral methods and
scientific machine learning, compared on the same advection-diffusion problems.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("numbench")
except PackageNotFoundError:  # package not installed (e.g. run from a source tree)
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
