r"""One figure style for every numbench figure: colors, ink, colormap, rcParams.

All the figures of the project share one style, so that they can be compared side by side:

* :data:`PALETTE`: eight categorical colors, one per method, assigned in a fixed order.
  It is the reference palette of the data-viz guidelines, checked for color-vision
  deficiency by computing color distances :math:`\Delta E` (Euclidean distance in the
  OKLab space, times 100) under simulated protanopia and deuteranopia:
  :math:`\Delta E \ge 11.8` between neighbors in the order, :math:`\Delta E \ge 12.6`
  between any two of the first three colors (target: 8). Four of the colors have a
  contrast below 3:1 on white, so a method is never identified by its color alone:
  panel titles and legends name it.
* the exact solution is drawn in near-black dashes, on top of the methods
  (:data:`EXACT_STYLE`);
* :data:`SEQUENTIAL_CMAP`: ``inferno``, a "heat" colormap from black through red to
  yellow, for magnitudes (2D fields). It is perceptually uniform, and its relative
  luminance (``0.2126 R + 0.7152 G + 0.0722 B`` on linear sRGB) increases strictly, from
  0 to 0.95: "brighter" reads as "larger", even in grey levels or with a color-vision
  deficiency. Rainbow colormaps (``jet``, ``turbo``) are brightest in the middle of the
  scale: they draw bright rings that look like fronts on a smooth field, and their minimum
  and maximum look alike in grey levels.

Use :func:`style_context` (a ``with`` block: nothing changes outside it) or
:func:`use_style` (global, for a script or a notebook). The animations of
:mod:`numbench.viz.animation` apply the style themselves.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
from matplotlib import cycler

if TYPE_CHECKING:
    from matplotlib.figure import Figure

PALETTE: tuple[str, ...] = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
"""Categorical colors, one per method, in their fixed order (at most 8 methods per figure)."""

INK = "#191919"
"""Titles and the exact solution."""
INK_SECONDARY = "#666666"
"""Tick labels, axis labels and legends."""
GRID_COLOR = "#e7e7e7"
"""Solid hairline grid."""
AXIS_COLOR = "#c2c2c2"
"""Spines and tick marks."""

EXACT_LABEL = "exact"
EXACT_STYLE: dict[str, Any] = {"color": INK, "linestyle": "--", "linewidth": 1.2, "zorder": 3}
"""Line style of the exact solution: near-black dashes, above the methods (zorder 2)."""

SEQUENTIAL_CMAP = mpl.colormaps["inferno"]
"""Colormap of the 2D fields: ``inferno``, black (small values) to bright yellow (large)."""

RC_PARAMS: dict[str, Any] = {
    # figure
    "figure.figsize": (6.4, 4.0),
    "figure.dpi": 100,
    "figure.facecolor": "white",
    "figure.constrained_layout.use": True,
    "figure.titlesize": 12,
    "savefig.dpi": 150,
    "savefig.facecolor": "white",
    # text: primary ink for titles, secondary ink for ticks, axis labels and legends
    "font.size": 10,
    "text.color": INK,
    "axes.titlesize": 11,
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.color": AXIS_COLOR,
    "ytick.color": AXIS_COLOR,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "legend.frameon": False,
    "legend.labelcolor": INK_SECONDARY,
    # axes: light spines, no box, solid hairline grid behind the data
    "axes.prop_cycle": cycler(color=PALETTE),
    "axes.edgecolor": AXIS_COLOR,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID_COLOR,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    # thin marks
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    # 2D fields
    "image.cmap": SEQUENTIAL_CMAP.name,
}
"""matplotlib rcParams of the numbench style."""


def style_context() -> AbstractContextManager:
    """Context manager applying :data:`RC_PARAMS`; the previous rcParams come back on exit.

    Figures and artists created inside the ``with`` block keep the style::

        with style_context():
            fig, ax = plt.subplots()
    """
    return mpl.rc_context(RC_PARAMS)


def use_style() -> None:
    """Apply :data:`RC_PARAMS` globally (for a script or a notebook)."""
    mpl.rcParams.update(RC_PARAMS)


def save_figure(fig: Figure, path: str | Path, *, dpi: float = 150) -> Path:
    """Save a static figure, creating the parent directory; return the path.

    The bounding box is tight around the drawn elements. This suits static figures only:
    the frames of an animation must all have the same size (:mod:`numbench.viz.animation`).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
