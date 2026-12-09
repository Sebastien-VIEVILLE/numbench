r"""Demo of numbench.viz (step 0.5): GIF animations of two exact solutions.

1D: a Gaussian pulse advected and diffused on the periodic interval [0, 1],

.. math::
    u(x, t) = \sum_{k=-3}^{3} \sqrt{\frac{\sigma^2}{s(t)}}
              \exp\left(-\frac{(x - x_0 - a t - k)^2}{s(t)}\right),
    \qquad s(t) = \sigma^2 + 4 \nu t .

Each term solves :math:`\partial_t u + a\,\partial_x u - \nu\,\partial_{xx} u = 0`: the
advection moves the center by :math:`a t` and the diffusion widens the pulse. The
equation is linear, so the sum of the copies shifted by :math:`k` solves it too, and makes
:math:`u` periodic. The animation shows :math:`u` sampled at the nodes of grids of 8, 16
and 32 cells (the best a nodal method could show) against the exact solution, dashed.

2D: a Gaussian turning in the rotation field of step 0.4,
:math:`\mathbf a = (-(y - \tfrac12),\ x - \tfrac12)`,

.. math::
    u(\mathbf x, t) = \frac{\sigma^2}{s(t)}
        \exp\left(-\frac{|\mathbf x - \mathbf c(t)|^2}{s(t)}\right),
    \qquad \mathbf c(t) = \left(\tfrac12 - \tfrac14 \sin t,\ \tfrac12 + \tfrac14 \cos t\right),

for :math:`\nu = 0` (pure rotation) and :math:`\nu = 10^{-3}`. The center turns with the
flow, and the advection term vanishes in the frame of the center because a solid rotation
is antisymmetric.

In both cases :class:`~numbench.core.mms.Manufactured` computes the source term
:math:`f = \partial_t u + \mathbf a\cdot\nabla u - \nu\,\Delta u`, which vanishes (the
tests of step 0.5 check it): these are exact solutions.

Usage::

    python scripts/viz_demo.py               # results/0.5/viz_demo_1d.gif and viz_demo_2d.gif
    python scripts/viz_demo.py --frames 20 --dpi 60 --outdir somewhere
    python scripts/viz_demo.py --mp4         # MP4 files as well (needs ffmpeg)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp

from numbench.core.mms import Manufactured, t, x, y
from numbench.viz import AnimatedFigure, animate_1d, animate_2d, ffmpeg_available

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "results" / "0.5"

# 1D pulse: velocity, diffusion, width, initial center, final time (one turn of [0, 1])
A_1D, NU_1D, SIGMA_1D, X0_1D, T_1D = 1.0, 1e-3, 0.05, 0.25, 1.0
IMAGES = range(-3, 4)
RESOLUTIONS = (8, 16, 32)

# 2D rotating Gaussian: width, diffusions compared, final time (one turn), grid nodes
SIGMA_2D, NUS_2D, T_2D, NODES_2D = 0.08, (0.0, 1e-3), 2 * math.pi, 129


def gaussian_1d(
    a: float = A_1D, nu: float = NU_1D, sigma: float = SIGMA_1D, x0: float = X0_1D
) -> Manufactured:
    """Periodic Gaussian pulse advected at speed ``a`` and diffused by ``nu`` on [0, 1]."""
    s = sigma**2 + 4 * nu * t
    u = sum(sp.sqrt(sigma**2 / s) * sp.exp(-((x - x0 - a * t - k) ** 2) / s) for k in IMAGES)
    return Manufactured(u, 1, a=a, nu=nu)


def rotating_gaussian_2d(nu: float, sigma: float = SIGMA_2D) -> Manufactured:
    """Gaussian turning around (1/2, 1/2) at angular speed 1, starting at (1/2, 3/4)."""
    half, quarter = sp.Rational(1, 2), sp.Rational(1, 4)
    cx, cy = half - quarter * sp.sin(t), half + quarter * sp.cos(t)
    s = sigma**2 + 4 * nu * t
    u = sigma**2 / s * sp.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s)
    return Manufactured(u, 2, a=(-(y - half), x - half), nu=nu)


def demo_1d(n_frames: int) -> AnimatedFigure:
    """The 1D pulse sampled on coarse grids, against the exact solution."""
    mms = gaussian_1d()
    times = np.linspace(0.0, T_1D, n_frames)
    series = {}
    for n in RESOLUTIONS:
        nodes = np.linspace(0.0, 1.0, n + 1)
        series[f"{n} cells"] = (nodes, np.stack([mms.u(nodes[np.newaxis], tk) for tk in times]))
    return animate_1d(
        series,
        times,
        exact=mms.u,
        marker="o",
        title=f"Exact solution sampled on coarse grids (a = {A_1D:g}, ν = {NU_1D:g})",
    )


def demo_2d(n_frames: int) -> AnimatedFigure:
    """The rotating Gaussian, without and with diffusion."""
    times = np.linspace(0.0, T_2D, n_frames)
    axis = np.linspace(0.0, 1.0, NODES_2D)
    points = np.stack(np.meshgrid(axis, axis, indexing="ij"))  # (2, nx, ny)
    fields = {}
    for nu in NUS_2D:
        mms = rotating_gaussian_2d(nu)
        fields[f"ν = {nu:g}"] = (axis, axis, np.stack([mms.u(points, tk) for tk in times]))
    return animate_2d(fields, times, title="Gaussian in a solid rotation", time_format="t = {:.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write demo animations of numbench.viz (step 0.5) from exact solutions."
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="output directory")
    parser.add_argument("--frames", type=int, default=60, help="frames per animation (>= 2)")
    parser.add_argument("--fps", type=float, default=20, help="frames per second")
    parser.add_argument("--dpi", type=float, default=100, help="pixels per inch")
    parser.add_argument("--mp4", action="store_true", help="also write MP4 files (ffmpeg)")
    args = parser.parse_args(argv)
    if args.frames < 2:
        parser.error("--frames must be >= 2")
    if args.mp4 and not ffmpeg_available():
        parser.error("--mp4 needs the ffmpeg program, which was not found")

    suffixes = [".gif", ".mp4"] if args.mp4 else [".gif"]
    for name, build in [("viz_demo_1d", demo_1d), ("viz_demo_2d", demo_2d)]:
        start = time.perf_counter()
        animation = build(args.frames)
        for suffix in suffixes:
            path = animation.save(args.outdir / f"{name}{suffix}", fps=args.fps, dpi=args.dpi)
            size = path.stat().st_size / 1e6
            elapsed = time.perf_counter() - start
            print(f"{path}: {animation.n_frames} frames, {size:.2f} MB, {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
