r"""Animations of 1D solutions and 2D fields, saved as GIF (Pillow) or MP4 (ffmpeg).

An animation is a figure whose artists (curves, colored meshes, texts) are created once.
Frame :math:`k` only changes their data, then a *writer* grabs the figure as an image:

.. code-block:: python

    with writer.saving(fig, path, dpi):
        for k in range(n_frames):
            update(k)            # set_ydata, set_array, set_text
            writer.grab_frame()  # rasterize the figure, append the image

Redrawing everything at each frame would be slower and would move the margins: the
animation would shake. The layout is therefore computed at the first draw, then frozen.

Honest scales: the y axis (1D) and the color scale (2D) are fixed for the whole animation
and shared by all the panels. They span every finite value of every method at every time,
and of the exact solution. A per-frame autoscale would hide a decay or an overshoot, the
very defects the figures of numbench are meant to show. Non-finite values (a scheme that
blows up) are left out of the limits; ``ylim``, ``vmin`` and ``vmax`` set them by hand.

Data follow the conventions of :mod:`numbench.core.fields`: the exact solution is a field
``u(x, t)`` taking points ``x`` of shape ``(d, ...)``, and 2D arrays use the ``ij``
indexing, ``U[k, i, j]`` :math:`= u(x_i, y_j, t_k)`.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import imageio_ffmpeg
import matplotlib as mpl
import numpy as np
from matplotlib.animation import FFMpegWriter, HTMLWriter, PillowWriter, writers
from matplotlib.colors import Normalize, is_color_like, to_hex
from matplotlib.figure import Figure

from numbench.viz.style import EXACT_LABEL, EXACT_STYLE, PALETTE, SEQUENTIAL_CMAP, style_context

if TYPE_CHECKING:
    from matplotlib.animation import AbstractMovieWriter
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

EXACT_SAMPLES = 512
"""Number of points where :func:`animate_1d` samples an exact field ``u(x, t)``."""
MAX_COLUMNS = 4
"""Default maximum number of panels per row."""
MARGIN = 0.05
"""Margin added on each side of the data range by the y limits of :func:`animate_1d`."""

_PANEL_1D = (3.2, 2.5)  # inches per 1D panel
_PANEL_2D = 3.0  # inches per 2D panel (square)
_HEADER = 0.9  # inches for the title and the legend
_LEGEND_ENTRY = 1.5  # inches per legend entry: one row as long as the figure is wide enough


def ffmpeg_executable() -> str | None:
    """Path of the ffmpeg program used for MP4, or ``None`` if there is none.

    The one matplotlib finds (``rcParams["animation.ffmpeg_path"]``, ``ffmpeg`` on the
    PATH by default); otherwise the binary shipped by the ``imageio-ffmpeg`` package, a
    dependency of numbench, so that MP4 export works without installing ffmpeg.
    """
    if writers.is_available("ffmpeg"):
        return mpl.rcParams["animation.ffmpeg_path"]
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError:  # no binary for this platform
        return None


def ffmpeg_available() -> bool:
    """True if MP4 export can run: an ffmpeg program is found (:func:`ffmpeg_executable`)."""
    return ffmpeg_executable() is not None


@dataclass(eq=False)
class AnimatedFigure:
    """A figure whose artists are updated frame by frame.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    times : array of shape (n_frames,)
        Time of each frame.
    update : callable ``update(k)``
        Puts the artists of ``fig`` in the state of frame ``k``.

    :func:`animate_1d` and :func:`animate_2d` build one. Any other layout can be animated
    the same way: build the figure and its artists, write ``update``, then
    ``AnimatedFigure(fig, times, update).save("movie.gif")``.
    """

    fig: Figure
    times: np.ndarray
    update: Callable[[int], None] = field(repr=False)

    def __post_init__(self) -> None:
        self.times = _times(self.times)
        if not callable(self.update):
            raise ValueError(f"update must be a callable update(k), got {self.update!r}")

    @property
    def n_frames(self) -> int:
        return int(self.times.size)

    def draw_frame(self, k: int) -> None:
        """Put the figure in the state of frame ``k``, ``0 <= k < n_frames``."""
        k = operator.index(k)
        if not 0 <= k < self.n_frames:
            raise IndexError(f"frame {k} out of range: need 0 <= k < {self.n_frames}")
        self.update(k)

    def save(self, path: str | Path, *, fps: float = 20, dpi: float = 100) -> Path:
        """Write every frame to ``path``; return the path.

        ``.gif``: Pillow (256 colors per frame, read everywhere). ``.mp4``: ffmpeg with
        H.264 (much smaller files); raises ``RuntimeError`` if the ffmpeg program is not
        installed. Any other extension raises ``ValueError``. The parent directory is
        created. The image size in pixels is the figure size in inches times ``dpi``.
        """
        path = Path(path)
        _check_positive(fps, "fps")
        _check_positive(dpi, "dpi")
        suffix = path.suffix.lower()
        rc: dict[str, str] = {}
        if suffix == ".gif":
            writer: AbstractMovieWriter = PillowWriter(fps=fps)
        elif suffix == ".mp4":
            if not ffmpeg_available():
                raise RuntimeError(
                    "saving an MP4 needs the ffmpeg program, which was not found: reinstall "
                    "numbench (`pip install -e .`, which brings imageio-ffmpeg) or save a .gif"
                )
            rc["animation.ffmpeg_path"] = ffmpeg_executable()
            writer = FFMpegWriter(fps=fps)
        else:
            raise ValueError(
                f"unsupported file type {suffix or '(no extension)'!r}: use .gif or .mp4"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context(rc):  # the ffmpeg path, for this save only
            self._write(writer, path, dpi)
        return path

    def to_jshtml(self, *, fps: float = 20, dpi: float = 100) -> str:
        """HTML with a JavaScript player (play, pause, slider) and every frame embedded."""
        _check_positive(fps, "fps")
        _check_positive(dpi, "dpi")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "animation.html"
            writer = HTMLWriter(fps=fps, embed_frames=True, default_mode="loop")
            self._write(writer, path, dpi)
            return path.read_text()

    def _repr_html_(self) -> str:
        """Display in Jupyter or Colab: the animation plays in the notebook."""
        return self.to_jshtml()

    def _write(self, writer: AbstractMovieWriter, path: Path, dpi: float) -> None:
        with writer.saving(self.fig, path, dpi):
            for k in range(self.n_frames):
                self.draw_frame(k)
                writer.grab_frame()


def animate_1d(
    series: Mapping[str, tuple[Any, Any]],
    times: Any,
    *,
    exact: Callable | tuple[Any, Any] | None = None,
    overlay: bool = False,
    colors: Mapping[str, Any] | None = None,
    ncols: int | None = None,
    ylim: tuple[float, float] | None = None,
    marker: str | None = None,
    title: str | None = None,
    xlabel: str = "x",
    ylabel: str = "u",
    time_format: str = "t = {:.3f}",
) -> AnimatedFigure:
    r"""Animate N 1D solutions side by side, each one against the exact solution.

    Parameters
    ----------
    series : mapping label -> (x, U)
        One entry per method, at most 8: ``x`` of shape ``(n,)`` holds the method's own
        points (nodes, cell centers...) and ``U`` of shape ``(n_frames, n)`` its values,
        ``U[k]`` at ``times[k]``. Infinite values are drawn as gaps.
    times : array of shape (n_frames,)
    exact : field ``u(x, t)`` or pair (x, U), optional
        Exact solution, drawn in dashes in every panel. A field takes points of shape
        ``(1, m)``, returns shape ``(m,)``, and is sampled at :data:`EXACT_SAMPLES` points
        spanning the series.
    overlay : bool
        Draw every series in a single panel instead of one panel per series.
    colors : mapping label -> color, optional
        Colors of some series, e.g. to keep the color of a method from one figure to the
        next. The other series take the colors of :data:`~numbench.viz.style.PALETTE` in
        order, skipping the colors already given.
    ncols : int, optional
        Panels per row; default ``min(N, 4)``.
    ylim : (float, float), optional
        y limits. Default: the range of every finite value (series and exact solution, all
        frames) widened by :data:`MARGIN` on each side, fixed for the whole animation and
        shared by the panels.
    marker : str, optional
        matplotlib marker of the series, e.g. ``"o"`` to show the nodes.
    title : str, optional
        Title of the figure, followed by the time of the frame.
    xlabel, ylabel : str
    time_format : str
        Format of the time in the title: ``time_format.format(t)``.

    Returns
    -------
    AnimatedFigure
        Panels in the order of ``series``. Each panel holds its series, then the exact
        solution. A legend below the panels names the series and the exact solution as
        soon as there are two entries, and always with ``overlay=True``.
    """
    times = _times(times)
    n_frames = times.size
    curves = _curves(series, n_frames)
    palette = _colors(list(curves), colors)

    x_min = min(float(x.min()) for x, _ in curves.values())
    x_max = max(float(x.max()) for x, _ in curves.values())
    if x_min == x_max:
        x_min, x_max = x_min - 0.5, x_max + 0.5
    if exact is None:
        reference = None
    elif callable(exact):
        reference = _sample_exact(exact, times, x_min, x_max)
    else:
        reference = _pair(exact, "exact", n_frames)
    data = [U for _, U in curves.values()] + ([] if reference is None else [reference[1]])
    y_lo, y_hi = _limits(data, MARGIN) if ylim is None else _range(ylim, "ylim")
    _frame_title(title, time_format, times[0])  # check the format before drawing

    n_panels = 1 if overlay else len(curves)
    nrows, ncols = _grid(n_panels, ncols)
    width, height = _PANEL_1D
    if overlay:
        figsize = (2 * width, 1.4 * height + _HEADER)
    else:
        figsize = (width * ncols, height * nrows + _HEADER)

    animated: list[tuple[Any, np.ndarray]] = []  # (Line2D, frames shown)
    with style_context():
        fig = Figure(figsize=figsize, layout="constrained")
        axes = _panels(fig, n_panels, nrows, ncols, xlabel, ylabel)
        for i, (label, (x, U)) in enumerate(curves.items()):
            ax = axes[0] if overlay else axes[i]
            shown = np.where(np.isinf(U), np.nan, U)
            (line,) = ax.plot(
                x, shown[0], color=palette[label], marker=marker, label=label, zorder=2
            )
            animated.append((line, shown))
            if not overlay:
                ax.set_title(label)
        handles = [line for line, _ in animated]
        if reference is not None:
            x_ref, U_ref = reference
            shown = np.where(np.isinf(U_ref), np.nan, U_ref)
            for ax in axes:
                (line,) = ax.plot(x_ref, shown[0], label=EXACT_LABEL, **EXACT_STYLE)
                animated.append((line, shown))
            handles.append(animated[-1][0])
        for ax in axes:
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_lo, y_hi)
        if len(handles) >= 2 or overlay:  # in one panel, only the legend names the series
            fig.legend(
                handles=handles,
                labels=[h.get_label() for h in handles],
                loc="outside lower center",
                ncols=max(1, min(len(handles), int(figsize[0] // _LEGEND_ENTRY))),
            )
        heading = fig.suptitle(_frame_title(title, time_format, times[0]))

    def update(k: int) -> None:
        for line, shown in animated:
            line.set_ydata(shown[k])
        heading.set_text(_frame_title(title, time_format, times[k]))

    _freeze_layout(fig)
    return AnimatedFigure(fig, times, update)


def animate_2d(
    fields: Mapping[str, tuple[Any, Any, Any]],
    times: Any,
    *,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    ncols: int | None = None,
    title: str | None = None,
    xlabel: str = "x",
    ylabel: str = "y",
    clabel: str = "u",
    time_format: str = "t = {:.3f}",
) -> AnimatedFigure:
    r"""Animate N 2D fields side by side, with a single color scale.

    Parameters
    ----------
    fields : mapping label -> (x, y, U)
        One entry per method: ``x`` of shape ``(nx,)`` and ``y`` of shape ``(ny,)``,
        strictly increasing (non-uniform grids are fine), and ``U`` of shape
        ``(n_frames, nx, ny)`` in the ``ij`` indexing of numbench,
        ``U[k, i, j]`` :math:`= u(x_i, y_j, t_k)`. Each value fills the cell centered at its
        point. NaN values are transparent (e.g. a hole in the domain); infinite values
        take the end colors of the colormap.
    times : array of shape (n_frames,)
    cmap : colormap or name, optional
        Default :data:`~numbench.viz.style.SEQUENTIAL_CMAP`.
    vmin, vmax : float, optional
        Color limits. Default: the range of every finite value of every field at every time,
        fixed for the whole animation and shared by the panels (one colorbar).
    ncols : int, optional
        Panels per row; default ``min(N, 4)``.
    title, xlabel, ylabel, time_format :
        As in :func:`animate_1d`.
    clabel : str
        Label of the colorbar.

    Returns
    -------
    AnimatedFigure
        Panels in the order of ``fields``, then the colorbar.
    """
    times = _times(times)
    grids = _grids(fields, times.size)
    lo, hi = _color_limits([U for *_, U in grids.values()], vmin, vmax)
    _frame_title(title, time_format, times[0])  # check the format before drawing

    n_panels = len(grids)
    nrows, ncols = _grid(n_panels, ncols)
    meshes: list[tuple[Any, np.ndarray]] = []  # (QuadMesh, frames)
    with style_context():
        fig = Figure(
            figsize=(_PANEL_2D * ncols + 1.0, _PANEL_2D * nrows + 0.6), layout="constrained"
        )
        axes = _panels(fig, n_panels, nrows, ncols, xlabel, ylabel)
        norm = Normalize(lo, hi)
        colormap = SEQUENTIAL_CMAP if cmap is None else cmap
        for ax, (label, (x, y, U)) in zip(axes, grids.items(), strict=True):
            # pcolormesh(x, y, C) wants C[j, i] at (x_i, y_j): transpose the ij arrays
            mesh = ax.pcolormesh(x, y, U[0].T, shading="nearest", cmap=colormap, norm=norm)
            ax.set_aspect("equal")
            ax.set_title(label)
            ax.grid(False)
            meshes.append((mesh, U))
        fig.colorbar(meshes[0][0], ax=axes, label=clabel)
        heading = fig.suptitle(_frame_title(title, time_format, times[0]))

    def update(k: int) -> None:
        for mesh, U in meshes:
            mesh.set_array(U[k].T)
        heading.set_text(_frame_title(title, time_format, times[k]))

    _freeze_layout(fig)
    return AnimatedFigure(fig, times, update)


# --- checks of the inputs -------------------------------------------------------------


def _times(times: Any) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError(f"times must be a non-empty 1D array, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite")
    return t


def _check_positive(value: Any, name: str) -> None:
    try:
        ok = math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be a positive number, got {value!r}")


def _labels(mapping: Any, what: str, entry: str) -> None:
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError(f"{what} must be a non-empty mapping label -> {entry}")
    for label in mapping:
        if not isinstance(label, str):
            raise ValueError(f"{what} labels must be strings, got {label!r}")


def _curves(series: Any, n_frames: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    _labels(series, "series", "(x, U)")
    if len(series) > len(PALETTE):
        raise ValueError(
            f"at most {len(PALETTE)} series per figure (one color each), got {len(series)}: "
            "split the figure"
        )
    return {label: _pair(value, f"series[{label!r}]", n_frames) for label, value in series.items()}


def _pair(value: Any, name: str, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        x, U = value
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a pair (x, U)") from None
    x = np.asarray(x, dtype=float)
    U = np.asarray(U, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{name}: x must be a non-empty 1D array of finite values")
    if U.shape != (n_frames, x.size):
        raise ValueError(
            f"{name}: U must have shape (n_frames, n) = {(n_frames, x.size)}, got {U.shape}"
        )
    return x, U


def _grids(fields: Any, n_frames: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    _labels(fields, "fields", "(x, y, U)")
    grids = {}
    for label, value in fields.items():
        name = f"fields[{label!r}]"
        try:
            x, y, U = value
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a triple (x, y, U)") from None
        x, y = _axis(x, f"{name}: x"), _axis(y, f"{name}: y")
        U = np.asarray(U, dtype=float)
        if U.shape != (n_frames, x.size, y.size):
            raise ValueError(
                f"{name}: U must have shape (n_frames, nx, ny) = {(n_frames, x.size, y.size)}"
                f" (ij indexing), got {U.shape}"
            )
        grids[label] = (x, y, U)
    return grids


def _axis(values: Any, name: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size < 2 or not np.all(np.isfinite(v)) or not np.all(np.diff(v) > 0):
        raise ValueError(f"{name} must be a strictly increasing 1D array of at least 2 values")
    return v


def _colors(labels: Sequence[str], colors: Mapping[str, Any] | None) -> dict[str, Any]:
    """Color of each series: the given ones, then the free palette colors in order."""
    chosen = {} if colors is None else dict(colors)
    unknown = sorted(set(chosen) - set(labels))
    if unknown:
        raise ValueError(f"colors given for unknown series {unknown}; the series are {labels}")
    for label, color in chosen.items():
        if not is_color_like(color):
            raise ValueError(f"invalid color {color!r} for series {label!r}")
    used = {to_hex(color) for color in chosen.values()}
    free = iter(c for c in PALETTE if c not in used)  # enough: at most 8 series
    return {label: chosen[label] if label in chosen else next(free) for label in labels}


def _sample_exact(
    u: Callable, times: np.ndarray, x_min: float, x_max: float
) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(x_min, x_max, EXACT_SAMPLES)
    points = x[np.newaxis, :]
    frames = []
    for t in times:
        values = np.asarray(u(points, float(t)), dtype=float)
        if values.shape != x.shape:
            raise ValueError(
                f"exact(x, t) must return shape {x.shape} for points x of shape "
                f"{points.shape}, got {values.shape}"
            )
        frames.append(values)
    return x, np.stack(frames)


def _limits(arrays: Sequence[np.ndarray], margin: float) -> tuple[float, float]:
    """Range of the finite values of ``arrays``, widened by ``margin`` times its length."""
    finite = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if finite.size == 0:
        raise ValueError("no finite value: cannot choose the limits (give them explicitly)")
    lo, hi = float(finite.min()), float(finite.max())
    pad = margin * (hi - lo) if hi > lo else 0.5 * max(abs(lo), 1.0)  # constant data
    return lo - pad, hi + pad


def _range(pair: Any, name: str) -> tuple[float, float]:
    try:
        lo, hi = (float(v) for v in pair)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a pair (low, high), got {pair!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"{name} must be finite with low < high, got {pair!r}")
    return lo, hi


def _color_limits(
    arrays: Sequence[np.ndarray], vmin: float | None, vmax: float | None
) -> tuple[float, float]:
    if vmin is None or vmax is None:
        lo, hi = _limits(arrays, 0.0)
        lo = lo if vmin is None else vmin
        hi = hi if vmax is None else vmax
    else:
        lo, hi = vmin, vmax
    return _range((lo, hi), "(vmin, vmax)")


def _grid(n_panels: int, ncols: int | None) -> tuple[int, int]:
    """(rows, columns) of the panels."""
    if ncols is None:
        ncols = min(n_panels, MAX_COLUMNS)
    elif isinstance(ncols, bool) or not isinstance(ncols, int | np.integer) or ncols < 1:
        raise ValueError(f"ncols must be an integer >= 1, got {ncols!r}")
    ncols = min(int(ncols), n_panels)
    return math.ceil(n_panels / ncols), ncols


# --- layout ---------------------------------------------------------------------------


def _panels(
    fig: Figure, n_panels: int, nrows: int, ncols: int, xlabel: str, ylabel: str
) -> list[Axes]:
    """Grid of panels sharing their axes, labelled on the outside; empty cells removed."""
    grid = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False).ravel()
    for ax in grid[n_panels:]:
        ax.remove()
    axes = list(grid[:n_panels])
    for i, ax in enumerate(axes):
        if i + ncols >= n_panels:  # no panel below this one: show its x axis
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel(xlabel)
        if i % ncols == 0:
            ax.set_ylabel(ylabel)
    return axes


def _frame_title(title: str | None, time_format: str, t: float) -> str:
    stamp = time_format.format(t)
    return f"{title} — {stamp}" if title else stamp


def _freeze_layout(fig: Figure) -> None:
    """Compute the constrained layout once, then keep it for every frame."""
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
