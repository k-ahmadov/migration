"""Matplotlib helpers shared across the figure scripts."""

import os
import subprocess
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import matplotlib.figure
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib import colors as mcolors
from matplotlib.patches import Polygon

from fracinj import io, paths
from fracinj.types import Field, RateBC, Vector


def save_figure(
    fig, name: str, *, ext: str = "eps", subdir: str = "", overleaf: bool = False
) -> Path:
    """Save ``fig`` under the project figures directory (``figures/<subdir>``)
    and return the path."""
    path = paths.figure_path(name, subdir=subdir, ext=ext, overleaf=overleaf)
    fig.savefig(path)
    return path


# Springer (Geothermal Energy) figure widths
MM = 1 / 25.4  # in
SINGLE_COLUMN, DOUBLE_COLUMN = 84 * MM, 174 * MM


def use_engineering_style(font_size: float = 8) -> None:
    """Plain-matplotlib "engineering" look for the Geothermal Energy figures.

    Undoes the global ``science`` style set in ``fracinj/__init__.py``: no LaTeX,
    sans-serif text, gridlines, outward ticks and the tab10 colours.
    """
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size,
            "legend.fontsize": font_size - 1,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "0.85",
            "grid.linewidth": 0.5,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "0.8",
            "legend.fancybox": False,
            "savefig.dpi": 300,
        }
    )


def copy_figure(fig=None, *, dpi: int = 300) -> None:
    """Copy ``fig`` (default: the current figure) to the clipboard as a PNG.

    Uses ``wl-copy`` on Wayland and ``xclip`` on X11.
    """
    fig = plt.gcf() if fig is None else fig
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    if os.environ.get("WAYLAND_DISPLAY"):
        cmd = ["wl-copy", "--type", "image/png"]
    else:
        cmd = ["xclip", "-selection", "clipboard", "-t", "image/png"]
    subprocess.run(cmd, input=buf.getvalue(), check=True)


def slope_triangle(
    ax: plt.Axes,
    x0: float,
    slope: float,
    *,
    prefactor: float | None = None,
    y0_data: float | None = None,
    dx_log: float = 0.3,
    label_slope: bool = True,
    inverse: bool = False,
    color: str = "k",
    **text_kwargs,
):
    """Annotate a slope triangle on an existing log-log axis.

    Anchor it either at a curve value (``prefactor``, giving
    ``y0 = prefactor * x0**slope``) or directly (``y0_data``) -- exactly one
    of the two must be given. ``inverse`` flips the right-angle corner from
    bottom-right to top-left, for annotating a curve from the other side
    (e.g. two power laws sharing the same stretch of the plot).
    """
    if (prefactor is None) == (y0_data is None):
        raise ValueError("provide exactly one of `prefactor` or `y0_data`")
    y0 = prefactor * x0**slope if y0_data is None else y0_data

    x1 = x0 * 10**dx_log
    y2 = y0 * 10 ** (slope * dx_log)
    # the horizontal ("1") and vertical (slope) legs swap sides in inverse mode
    horizontal_y = y2 if inverse else y0
    vertical_x = x0 if inverse else x1

    vertices = (
        [[x0, y0], [x0, y2], [x1, y2]] if inverse else [[x0, y0], [x1, y0], [x1, y2]]
    )
    ax.add_patch(Polygon(vertices, fill=False, edgecolor=color))

    ax.annotate(
        "1",
        xy=((x0 * x1) ** 0.5, horizontal_y),
        xytext=(0, 5) if inverse else (0, -12),
        textcoords="offset points",
        ha="center",
        color=color,
        **text_kwargs,
    )
    if label_slope:
        ax.annotate(
            f"{slope:.2g}",
            xy=(vertical_x, (y0 * y2) ** 0.5),
            xytext=(-6, 0) if inverse else (6, 0),
            textcoords="offset points",
            ha="right" if inverse else "left",
            va="center",
            color=color,
            **text_kwargs,
        )


def click_slope(ax: plt.Axes, triangle: bool = False, **text_kwargs) -> list[float]:
    """Click point pairs on `ax` to measure a slope each."""
    log = ax.get_xscale() == "log"
    slopes = []

    while True:
        pts = plt.ginput(2, timeout=0)
        if len(pts) < 2:  # Escape/Enter pressed instead of a 2nd click
            break
        (x0, y0), (x1, y1) = pts
        if log:
            slope = (np.log(y1) - np.log(y0)) / (np.log(x1) - np.log(x0))
        else:
            slope = (y1 - y0) / (x1 - x0)

        ax.plot([x0, x1], [y0, y1], "k-")
        if triangle:
            slope_triangle(
                ax=ax,
                x0=(x0 * x1) ** 0.5 if log else (x0 + x1) / 2,
                slope=slope,
                y0_data=(y0 * y1) ** 0.5 if log else (y0 + y1) / 2,
            )
        ax.annotate(
            rf"$\angle$ {slope:.2f}",
            (
                (x0 * x1) ** 0.5 if log else (x0 + x1) / 2,
                (y0 * y1) ** 0.5 if log else (y0 + y1) / 2,
            ),
            xytext=(0, -4),
            textcoords="offset points",
            va="top",
            **text_kwargs,
        )
        ax.figure.canvas.draw_idle()
        slopes.append(slope)
        print(f"∠ {slope:.3g}")

    return slopes

def annotate_panel_labels(
    axes: list[plt.Axes], xy: tuple[float, float] = (0.25, 0.95), **kwargs
) -> None:
    ascii_value = ord("a")
    for i, ax in enumerate(axes):
        ax.annotate(
            f"({chr(ascii_value + i)})",
            xy,
            xycoords="axes fraction",
            bbox=dict(facecolor="white", edgecolor="none", pad=0),
            **kwargs,
        )

# def annotate_panel_labels(
#     axes: list[plt.Axes], xy: tuple[float, float] = (0.25, 0.95), **kwargs
# ) -> None:
#     ascii_value = ord("a")
#     for i, ax in enumerate(axes):
#         ax.annotate(
#             f"({chr(ascii_value + i)})",
#             xy,
#             xycoords="axes fraction",
#             backgroundcolor="white",
#             **kwargs,
#         )
#
#
def add_rectangle(
    ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float], **kwargs
) -> None:
    x0, x1 = xlim
    y0, y1 = ylim
    rect = mpatches.Rectangle(xy=(x0, y0), width=x1 - x0, height=y1 - y0, **kwargs)
    ax.add_patch(rect)


def connect_rectangle_to_zoom(
    fig: matplotlib.figure.Figure,
    ax_zoom: plt.Axes,
    ax_main: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    **kwargs,
):
    c1 = mpatches.ConnectionPatch(
        xyA=p1, coordsA=ax_main.transData, xyB=p1, coordsB=ax_zoom.transData, **kwargs
    )
    fig.add_artist(c1)
    c2 = mpatches.ConnectionPatch(
        xyA=p2, coordsA=ax_main.transData, xyB=p2, coordsB=ax_zoom.transData, **kwargs
    )
    fig.add_artist(c2)


def plot_nondimensionalization(
    ax1,
    ax2,
    run: io.RunData,
    nondim_fn: Callable,
    bc: RateBC = "const_rate",
    *,
    step: int,
    stop: int | None = None,
    ana_curve: tuple[np.ndarray, np.ndarray] | None = None,
    label: str = "",
    title: str = "",
    cmap: str | mcolors.Colormap = "viridis",
) -> cm.ScalarMappable:
    """Plot aperture profiles (``ax1``) and their similarity collapse (``ax2``)."""
    stop = len(run.t) if stop is None else stop
    cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap

    x_vert, w = io.sort_fields(run.x_vert, run.w)
    zeta, theta = nondim_fn(x=x_vert, t=run.t, w=w, params=run.params, bc=bc)
    norm = mcolors.Normalize(vmin=run.t[step], vmax=run.t[stop - 1])

    for i in range(step, stop, step):
        color = cmap(norm(run.t[i]))
        ax1.plot(x_vert, w[i] * 1e3, color=color)
        ax2.plot(zeta[i], theta[i], color=color)

    if ana_curve is not None:
        ax2.plot(*ana_curve, "k-", label=label)
        ax2.legend()

    ax1.set(xlabel="$x$, [m]", ylabel="$w$, [mm]")
    ax2.set(xlabel=r"$\zeta$", ylabel=r"$\theta$")
    if title:
        ax1.set_title(title)
    return cm.ScalarMappable(cmap=cmap, norm=norm)


def plot_profiles(
    ax,
    x: Vector,
    field: Field,
    t: Vector,
    *,
    n: int = 10,
    cut: int = 0,
    title: str = "",
    ylabel: str = "Field",
):
    cut = cut or field.shape[0]
    for i in range(2, cut, cut // n):
        ax.plot(x, field[i], ".-", label=f"t={t[i]} s")
    ax.set(xlabel="Distance $x$, [m]", ylabel=ylabel, title=title)


def sci_latex(x: float) -> str:
    mantissa, exponent = f"{x:.1e}".split("e")
    if float(mantissa) == 1.0:
        return rf"10^{{{int(exponent)}}}"
    else:
        return rf"{mantissa}\times 10^{{{int(exponent)}}}"
