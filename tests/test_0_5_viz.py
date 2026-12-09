"""Step 0.5: visualization (figure style, 1D and 2D animations, GIF and MP4 export).

Acceptance criterion: a script produces a demo GIF from an exact solution
(``scripts/viz_demo.py``, last tests of this file).
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from PIL import Image

from numbench.viz import (
    PALETTE,
    RC_PARAMS,
    SEQUENTIAL_CMAP,
    AnimatedFigure,
    animate_1d,
    animate_2d,
    ffmpeg_available,
    save_figure,
    style_context,
    use_style,
)
from numbench.viz import animation as animation_module
from numbench.viz.style import INK

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts" / "viz_demo.py"
TIMES = np.linspace(0.0, 0.75, 4)


def wave(x, t):
    """Exact field u(x, t) = sin(2 pi (x - t)): points of shape (1, m) -> values (m,)."""
    return np.sin(2 * np.pi * (x[0] - t))


def sampled(nodes, times=TIMES):
    """Frames of the wave at the nodes, shape (n_frames, n)."""
    return np.stack([wave(nodes[np.newaxis], t) for t in times])


def line(ax, label):
    """The curve of ``ax`` with this label."""
    (found,) = [ln for ln in ax.lines if ln.get_label() == label]
    return found


def mesh(ax):
    """The colored mesh of a 2D panel."""
    (found,) = ax.collections
    return found


def luminance(rgb):
    """Relative luminance of sRGB colors (R, G, B in [0, 1] on the last axis)."""
    c = np.asarray(rgb)[..., :3]
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def gif_frames(path):
    """Frames of a GIF file as RGB arrays."""
    frames = []
    with Image.open(path) as im:
        for k in range(im.n_frames):
            im.seek(k)
            frames.append(np.asarray(im.convert("RGB")))
    return frames


@pytest.fixture
def series():
    coarse, fine = np.linspace(0, 1, 9), np.linspace(0, 1, 17)
    return {"coarse": (coarse, sampled(coarse)), "fine": (fine, sampled(fine))}


X6, Y4 = np.linspace(0, 1, 6), np.linspace(0, 0.5, 4)  # nx != ny: a transposition shows


def field_frames(x=X6, y=Y4, times=TIMES):
    """U[k, i, j] = x_i + 2 y_j + t_k, ij indexing, shape (n_frames, nx, ny)."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.stack([X + 2 * Y + t for t in times])


@pytest.fixture
def fields():
    return {"first": (X6, Y4, field_frames()), "second": (X6, Y4, -field_frames())}


# --- style ----------------------------------------------------------------------------


def test_palette_is_the_validated_categorical_palette():
    assert PALETTE == (
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    )


def test_style_context_applies_the_style_then_restores_the_rcparams():
    before = {key: mpl.rcParams[key] for key in RC_PARAMS}
    with style_context():
        assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == list(PALETTE)
        assert mpl.rcParams["image.cmap"] == SEQUENTIAL_CMAP.name
        assert mpl.rcParams["axes.spines.top"] is False
        assert mpl.rcParams["axes.grid"] is True
    assert {key: mpl.rcParams[key] for key in RC_PARAMS} == before


def test_use_style_applies_the_style_globally():
    with mpl.rc_context():  # restores the rcParams after the test
        use_style()
        assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == list(PALETTE)
        assert mpl.rcParams["image.cmap"] == SEQUENTIAL_CMAP.name
        assert mpl.rcParams["grid.linestyle"] == "-"


def test_sequential_colormap_is_inferno_from_dark_to_bright():
    assert SEQUENTIAL_CMAP.name == "inferno"
    lum = luminance(SEQUENTIAL_CMAP(np.linspace(0, 1, 256)))
    assert np.all(np.diff(lum) > 0)  # strictly brighter as the value grows: no false front
    assert lum[0] < 0.01 and lum[-1] > 0.9


def test_save_figure_creates_the_directory_and_writes_the_file(tmp_path):
    fig = Figure()
    fig.subplots().plot([0, 1], [0, 1])
    path = save_figure(fig, tmp_path / "a" / "b" / "figure.png")
    assert path == tmp_path / "a" / "b" / "figure.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- AnimatedFigure -------------------------------------------------------------------


def test_animated_figure_draws_every_frame_in_order_when_saved(tmp_path):
    fig = Figure(figsize=(2, 1.5))
    text = fig.text(0.5, 0.5, "")
    calls = []

    def update(k):
        calls.append(k)
        text.set_text(str(k))

    animation = AnimatedFigure(fig, [0.0, 0.1, 0.2], update)
    animation.save(tmp_path / "custom.gif", dpi=40)
    assert animation.n_frames == 3
    assert calls == [0, 1, 2]


def test_draw_frame_rejects_frames_out_of_range(series):
    animation = animate_1d(series, TIMES)
    for k in (-1, len(TIMES)):
        with pytest.raises(IndexError):
            animation.draw_frame(k)


def test_animated_figure_checks_its_inputs():
    with pytest.raises(ValueError, match="times"):
        AnimatedFigure(Figure(), [], lambda k: None)
    with pytest.raises(ValueError, match="callable"):
        AnimatedFigure(Figure(), [0.0], "not a function")


# --- animate_1d -----------------------------------------------------------------------


def test_animate_1d_draws_one_panel_per_series(series):
    animation = animate_1d(series, TIMES, exact=wave)
    assert animation.n_frames == len(TIMES)
    assert [ax.get_title() for ax in animation.fig.axes] == ["coarse", "fine"]
    for ax in animation.fig.axes:
        assert [ln.get_label() for ln in ax.lines] == [ax.get_title(), "exact"]


def test_animate_1d_frames_show_the_data_at_their_time(series):
    animation = animate_1d(series, TIMES, exact=wave)
    for k, t in enumerate(TIMES):
        animation.draw_frame(k)
        for ax, (label, (_, U)) in zip(animation.fig.axes, series.items(), strict=True):
            np.testing.assert_array_equal(line(ax, label).get_ydata(), U[k])
            exact = line(ax, "exact")
            np.testing.assert_allclose(exact.get_ydata(), wave(exact.get_xdata()[np.newaxis], t))
        assert f"t = {t:.3f}" in animation.fig.get_suptitle()


def test_animate_1d_title_and_time_format():
    x = np.linspace(0, 1, 5)
    animation = animate_1d({"a": (x, sampled(x))}, TIMES, title="Wave", time_format="t = {:.1f}")
    animation.draw_frame(3)
    assert animation.fig.get_suptitle() == "Wave — t = 0.8"


def test_animate_1d_y_limits_are_fixed_shared_and_cover_every_value(series):
    animation = animate_1d(series, TIMES, exact=wave)
    values = np.concatenate([U.ravel() for _, U in series.values()])
    limits = animation.fig.axes[0].get_ylim()
    assert limits[0] < values.min() and limits[1] > values.max()
    for k in range(animation.n_frames):
        animation.draw_frame(k)
        for ax in animation.fig.axes:
            assert ax.get_ylim() == limits


def test_animate_1d_exact_solution_given_as_arrays(series):
    x_ref = np.linspace(0, 1, 50)
    U_ref = 2 * sampled(x_ref)  # wider than the series: it sets the limits
    animation = animate_1d(series, TIMES, exact=(x_ref, U_ref))
    for k in range(animation.n_frames):
        animation.draw_frame(k)
        np.testing.assert_array_equal(line(animation.fig.axes[1], "exact").get_ydata(), U_ref[k])
    lo, hi = U_ref.min(), U_ref.max()
    margin = animation_module.MARGIN * (hi - lo)
    assert animation.fig.axes[0].get_ylim() == pytest.approx((lo - margin, hi + margin))


def test_animate_1d_samples_an_exact_field_across_series_on_different_grids():
    left, right = np.linspace(0.0, 0.5, 5), np.linspace(0.25, 1.0, 7)
    animation = animate_1d(
        {"left": (left, sampled(left)), "right": (right, sampled(right))}, TIMES, exact=wave
    )
    x_ref = line(animation.fig.axes[0], "exact").get_xdata()
    assert len(x_ref) == animation_module.EXACT_SAMPLES
    assert (x_ref[0], x_ref[-1]) == (0.0, 1.0)
    assert all(ax.get_xlim() == (0.0, 1.0) for ax in animation.fig.axes)


def test_animate_1d_overlay_draws_every_series_in_one_panel(series):
    animation = animate_1d(series, TIMES, exact=wave, overlay=True)
    (ax,) = animation.fig.axes
    assert [ln.get_label() for ln in ax.lines] == ["coarse", "fine", "exact"]


def test_animate_1d_colors_follow_the_palette_in_order(series):
    animation = animate_1d(series, TIMES)
    colors = [line(ax, ax.get_title()).get_color() for ax in animation.fig.axes]
    assert [to_hex(c) for c in colors] == list(PALETTE[:2])


@pytest.mark.parametrize(
    "given, expected",
    [
        ({"fine": "red"}, {"coarse": PALETTE[0], "fine": "#ff0000"}),
        # a given palette color is not reused: the other series skip it
        ({"coarse": PALETTE[1]}, {"coarse": PALETTE[1], "fine": PALETTE[0]}),
    ],
)
def test_animate_1d_given_colors_win_and_the_others_skip_them(series, given, expected):
    animation = animate_1d(series, TIMES, colors=given)
    colors = {
        ax.get_title(): to_hex(line(ax, ax.get_title()).get_color()) for ax in animation.fig.axes
    }
    assert colors == expected


def test_animate_1d_draws_the_exact_solution_in_dark_dashes_on_top(series):
    animation = animate_1d(series, TIMES, exact=wave)
    ax = animation.fig.axes[0]
    exact, coarse = line(ax, "exact"), line(ax, "coarse")
    assert exact.get_linestyle() == "--"
    assert to_hex(exact.get_color()) == INK
    assert exact.get_zorder() > coarse.get_zorder()


def test_animate_1d_leaves_non_finite_values_out_of_the_limits():
    x = np.linspace(0, 1, 5)
    U = np.tile(x, (3, 1))  # values in [0, 1]
    U[2, 1], U[2, 3] = np.inf, np.nan  # the scheme blew up at the last frame
    animation = animate_1d({"unstable": (x, U)}, [0.0, 1.0, 2.0])
    assert animation.fig.axes[0].get_ylim() == pytest.approx((-0.05, 1.05))
    animation.draw_frame(2)
    shown = line(animation.fig.axes[0], "unstable").get_ydata()
    assert np.isnan(shown[1]) and np.isnan(shown[3])  # drawn as gaps


def test_animate_1d_y_limits_given_by_hand(series):
    animation = animate_1d(series, TIMES, ylim=(-3, 3))
    assert all(ax.get_ylim() == (-3.0, 3.0) for ax in animation.fig.axes)


def test_animate_1d_constant_data_get_a_non_empty_range():
    x = np.linspace(0, 1, 3)
    animation = animate_1d({"zero": (x, np.zeros((2, 3)))}, [0.0, 1.0])
    lo, hi = animation.fig.axes[0].get_ylim()
    assert lo < 0 < hi


def test_animate_1d_legend_names_the_series_and_the_exact_solution(series):
    animation = animate_1d(series, TIMES, exact=wave)
    (legend,) = animation.fig.legends
    assert [text.get_text() for text in legend.get_texts()] == ["coarse", "fine", "exact"]


def test_animate_1d_single_series_has_no_legend():
    x = np.linspace(0, 1, 5)
    animation = animate_1d({"alone": (x, sampled(x))}, TIMES)
    assert animation.fig.legends == []  # the panel title names it


def test_animate_1d_overlay_of_a_single_series_keeps_a_legend():
    x = np.linspace(0, 1, 5)
    animation = animate_1d({"alone": (x, sampled(x))}, TIMES, overlay=True)
    (legend,) = animation.fig.legends  # no panel title: the legend names the series
    assert [text.get_text() for text in legend.get_texts()] == ["alone"]


@pytest.mark.parametrize(
    "ncols, xlabels, ylabels",
    [
        # default: 4 per row; m1-m3 have no panel below them, so they show their x axis
        (None, ["", "x", "x", "x", "x"], ["u", "", "", "", "u"]),
        (2, ["", "", "", "x", "x"], ["u", "", "u", "", "u"]),
    ],
)
def test_animate_1d_grid_of_panels_is_labelled_outside(ncols, xlabels, ylabels):
    x = np.linspace(0, 1, 5)
    series = {f"m{i}": (x, sampled(x)) for i in range(5)}
    animation = animate_1d(series, TIMES, ncols=ncols)
    axes = animation.fig.axes
    assert len(axes) == 5  # the empty cells of the grid are removed
    assert [ax.get_xlabel() for ax in axes] == xlabels
    assert [ax.get_ylabel() for ax in axes] == ylabels
    shown = [ax.xaxis.get_tick_params()["labelbottom"] for ax in axes]
    assert shown == [label == "x" for label in xlabels]


X5 = np.linspace(0, 1, 5)
GOOD = (X5, sampled(X5))


@pytest.mark.parametrize(
    "change, match",
    [
        ({"series": {}}, "non-empty"),
        ({"series": {1: GOOD}}, "strings"),
        ({"series": {"a": X5}}, "pair"),
        ({"series": {"a": (np.ones((5, 1)), sampled(X5))}}, "1D"),
        ({"series": {"a": (X5, sampled(X5)[:2])}}, "shape"),  # wrong number of frames
        ({"series": {"a": (X5, sampled(X5)[:, :3])}}, "shape"),  # wrong number of points
        ({"series": {f"m{i}": GOOD for i in range(9)}}, "at most 8"),
        ({"series": {"a": (X5, np.full((4, 5), np.nan))}}, "finite"),
        ({"times": []}, "times"),
        ({"times": np.zeros((2, 2))}, "times"),
        ({"times": [0.0, np.nan, 1.0, 2.0]}, "finite"),
        ({"colors": {"other": "red"}}, "unknown"),
        ({"colors": {"a": "not-a-color"}}, "invalid color"),
        ({"exact": lambda x, t: x}, "shape"),  # returns (1, m) instead of (m,)
        ({"exact": 3.0}, "pair"),
        ({"ylim": (1, 0)}, "low < high"),
        ({"ylim": 1.0}, "pair"),
        ({"ncols": 0}, "ncols"),
        ({"time_format": "{:d}"}, "format code"),
    ],
)
def test_animate_1d_rejects_invalid_inputs(change, match):
    arguments = {"series": {"a": GOOD}, "times": TIMES} | change
    with pytest.raises(ValueError, match=match):
        animate_1d(**arguments)


# --- animate_2d -----------------------------------------------------------------------


def test_animate_2d_draws_one_panel_per_field_and_one_colorbar(fields):
    animation = animate_2d(fields, TIMES)
    *panels, colorbar = animation.fig.axes
    assert [ax.get_title() for ax in panels] == ["first", "second"]
    assert all(ax.get_aspect() == 1.0 for ax in panels)
    assert colorbar.get_ylabel() == "u"
    assert mesh(panels[0]).get_cmap().name == SEQUENTIAL_CMAP.name


def test_animate_2d_shows_ij_arrays_the_right_way_round(fields):
    animation = animate_2d(fields, TIMES)
    _, _, U = fields["first"]
    quads = mesh(animation.fig.axes[0])
    for k in range(animation.n_frames):
        animation.draw_frame(k)
        np.testing.assert_array_equal(np.asarray(quads.get_array()), U[k].T)  # rows = y
    corners = quads.get_coordinates()  # (ny + 1, nx + 1, 2)
    assert corners.shape == (Y4.size + 1, X6.size + 1, 2)
    assert np.all(np.diff(corners[0, :, 0]) > 0)  # x grows along a row
    assert np.all(np.diff(corners[:, 0, 1]) > 0)  # y grows down a column


def test_animate_2d_uses_one_color_scale_for_every_panel_and_frame(fields):
    animation = animate_2d(fields, TIMES)
    values = np.concatenate([U.ravel() for *_, U in fields.values()])
    for k in range(animation.n_frames):
        animation.draw_frame(k)
        for ax in animation.fig.axes[:2]:
            norm = mesh(ax).norm
            assert (norm.vmin, norm.vmax) == (values.min(), values.max())


def test_animate_2d_color_limits_and_colormap_given_by_hand(fields):
    animation = animate_2d(fields, TIMES, vmin=-1.0, vmax=1.0, cmap="viridis")
    quads = mesh(animation.fig.axes[0])
    assert (quads.norm.vmin, quads.norm.vmax) == (-1.0, 1.0)
    assert quads.get_cmap().name == "viridis"


def test_animate_2d_accepts_nan_values_for_holes():
    U = field_frames()
    U[:, 2:4, 1:3] = np.nan  # a hole in the domain
    animation = animate_2d({"holed": (X6, Y4, U)}, TIMES)
    finite = U[np.isfinite(U)]
    norm = mesh(animation.fig.axes[0]).norm
    assert (norm.vmin, norm.vmax) == (finite.min(), finite.max())


@pytest.mark.parametrize(
    "change, match",
    [
        ({"fields": {}}, "non-empty"),
        ({"fields": {"a": (X6, Y4)}}, "triple"),
        ({"fields": {"a": (X6, Y4, field_frames().transpose(0, 2, 1))}}, "ij"),
        ({"fields": {"a": (X6[::-1], Y4, field_frames())}}, "increasing"),
        ({"fields": {"a": (X6[:1], Y4, field_frames()[:, :1])}}, "increasing"),
        ({"fields": {"a": (X6, Y4, np.full((4, 6, 4), np.nan))}}, "finite"),
        ({"vmin": 1.0, "vmax": 0.0}, "low < high"),
        ({"times": [0.0]}, "shape"),
    ],
)
def test_animate_2d_rejects_invalid_inputs(change, match):
    arguments = {"fields": {"a": (X6, Y4, field_frames())}, "times": TIMES} | change
    with pytest.raises(ValueError, match=match):
        animate_2d(**arguments)


# --- export ---------------------------------------------------------------------------


def test_save_writes_an_animated_gif(tmp_path, series):
    animation = animate_1d(series, TIMES, exact=wave)
    path = animation.save(tmp_path / "new" / "wave.gif", fps=10, dpi=40)
    assert path == tmp_path / "new" / "wave.gif"
    assert path.read_bytes()[:6] == b"GIF89a"
    frames = gif_frames(path)
    width, height = animation.fig.get_size_inches()
    assert len(frames) == len(TIMES)
    assert frames[0].shape == (int(height * 40 + 1e-8), int(width * 40 + 1e-8), 3)
    assert not np.array_equal(frames[0], frames[-1])
    with Image.open(path) as im:
        assert im.info["duration"] == 100  # ms per frame at 10 fps


def test_save_writes_a_2d_animation(tmp_path, fields):
    path = animate_2d(fields, TIMES).save(tmp_path / "field.gif", dpi=30)
    frames = gif_frames(path)
    assert len(frames) == len(TIMES)
    assert not np.array_equal(frames[0], frames[-1])


@pytest.mark.parametrize("name", ["movie.avi", "figure.png", "no_extension"])
def test_save_rejects_other_file_types(tmp_path, series, name):
    with pytest.raises(ValueError, match=r"\.gif or \.mp4"):
        animate_1d(series, TIMES).save(tmp_path / name)
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize("option", [{"fps": 0}, {"fps": -5}, {"fps": float("nan")}, {"dpi": 0}])
def test_save_rejects_non_positive_fps_or_dpi(tmp_path, series, option):
    with pytest.raises(ValueError, match="positive"):
        animate_1d(series, TIMES).save(tmp_path / "a.gif", **option)


def test_save_mp4_without_ffmpeg_raises_a_clear_error(tmp_path, series, monkeypatch):
    monkeypatch.setattr(animation_module, "ffmpeg_available", lambda: False)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        animate_1d(series, TIMES).save(tmp_path / "a.mp4")
    assert not (tmp_path / "a.mp4").exists()


def test_save_writes_an_mp4_with_ffmpeg(tmp_path, series):
    """Never skipped: ffmpeg comes with the imageio-ffmpeg dependency, so it must be found."""
    assert ffmpeg_available(), "no ffmpeg program: reinstall with `pip install -e .`"
    path = animate_1d(series, TIMES).save(tmp_path / "wave.mp4", dpi=40)
    assert path.read_bytes()[4:8] == b"ftyp"


def test_to_jshtml_embeds_every_frame_for_notebooks(series):
    animation = animate_1d(series, TIMES)
    html = animation.to_jshtml(dpi=30)
    assert "<script" in html
    assert html.count("data:image/png;base64") == len(TIMES)
    assert animation._repr_html_().count("data:image/png;base64") == len(TIMES)


# --- acceptance criterion: the demo script ----------------------------------------------


@pytest.fixture(scope="module")
def demo():
    """scripts/viz_demo.py imported as a module."""
    spec = importlib.util.spec_from_file_location("viz_demo", DEMO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "build, options",
    [
        ("gaussian_1d", {}),
        ("rotating_gaussian_2d", {"nu": 0.0}),
        ("rotating_gaussian_2d", {"nu": 1e-3}),
    ],
)
def test_demo_solutions_are_exact(demo, build, options):
    """f = du/dt + a.grad u - nu lap u vanishes: the demo animates exact solutions."""
    mms = getattr(demo, build)(**options)
    points = np.random.default_rng(0).random((mms.d, 500))
    for t in (0.0, 0.3, 1.0, 2 * np.pi):
        assert np.max(np.abs(mms.f(points, t))) <= 1e-10


def test_demo_pulse_is_periodic(demo):
    mms = demo.gaussian_1d()
    ends = np.array([[0.0, 1.0]])
    for t in np.linspace(0.0, 1.0, 5):
        left, right = mms.u(ends, t)
        assert left == pytest.approx(right, abs=1e-12)


@pytest.mark.parametrize("arguments", [["--frames", "1"], ["--mp4"]])
def test_demo_script_rejects_bad_options(demo, monkeypatch, arguments):
    monkeypatch.setattr(demo, "ffmpeg_available", lambda: False)
    with pytest.raises(SystemExit) as error:
        demo.main(arguments)
    assert error.value.code == 2


def test_demo_script_writes_gifs_of_exact_solutions(tmp_path):
    """✅ A script produces a demo GIF from an exact solution."""
    command = [sys.executable, str(DEMO), "--outdir", str(tmp_path), "--frames", "6", "--dpi", "40"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    for name in ("viz_demo_1d.gif", "viz_demo_2d.gif"):
        path = tmp_path / name
        assert path.read_bytes()[:6] == b"GIF89a"
        frames = gif_frames(path)
        assert len(frames) == 6
        assert not np.array_equal(frames[0], frames[-1])
