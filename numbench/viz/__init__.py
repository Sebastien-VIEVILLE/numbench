"""Visualization: one figure style, animations of 1D solutions and 2D fields (GIF, MP4).

- :mod:`numbench.viz.style`: palette, ink, colormap and rcParams shared by every figure;
- :mod:`numbench.viz.animation`: :func:`animate_1d` (N methods side by side against the
  exact solution), :func:`animate_2d` (2D fields with one color scale) and
  :class:`AnimatedFigure` (saved as GIF or MP4, played in notebooks).

3D rendering (PyVista) comes with step 4.7.
"""

from numbench.viz.animation import AnimatedFigure, animate_1d, animate_2d, ffmpeg_available
from numbench.viz.style import (
    EXACT_STYLE,
    PALETTE,
    RC_PARAMS,
    SEQUENTIAL_CMAP,
    save_figure,
    style_context,
    use_style,
)

__all__ = [
    "EXACT_STYLE",
    "PALETTE",
    "RC_PARAMS",
    "SEQUENTIAL_CMAP",
    "AnimatedFigure",
    "animate_1d",
    "animate_2d",
    "ffmpeg_available",
    "save_figure",
    "style_context",
    "use_style",
]
