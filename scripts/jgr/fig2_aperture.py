import matplotlib as mpl
import matplotlib.figure
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.legend_handler import HandlerTuple

from fracinj import analysis, io, paths, physics, plotting
from fracinj.solvers import similarity
from fracinj.solvers.closed_form import solve_linear_diffusion_ramp_flux
from fracinj.types import Parameters

M_TO_MICRON = 1e6
DAYS = 86_400
COLUMN_WIDTH = 3.25
GOLDEN_RATIO = (1 + 5**0.5) / 2

# %%
filepath = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(filepath)

RIGID = analysis.Regime(
    name="rigid", rate="ramp", n=0, i=1, coefficient=physics.diffusivity, theta0=None
)
SOFT = analysis.Regime(
    name="soft", rate="ramp", n=3, i=1, coefficient=physics.mobility, theta0=None
)

# Early-time similarity variable eta = x / (2 sqrt(D0 t)).
# solve_linear_diffusion_ramp_flux takes x / sqrt(D0 t) = 2 * eta.
eta_ana = np.linspace(0, 2, 200)
theta_ana = solve_linear_diffusion_ramp_flux(eta_ana)

zeta_semi_soft, theta_semi_soft = similarity.solve(n=3, bc="neumann", i=1)

# %% zoom inside main


def dimensionless(
    w: np.ndarray, x: np.ndarray, t: float, regime: analysis.Regime, params: Parameters
) -> tuple[np.ndarray, np.ndarray]:
    theta = w / (regime.aperture_amplitude(params) * t**regime.aperture_exponent)
    zeta = x / (regime.distance_amplitude(params) * t**regime.distance_exponent)
    return zeta, theta


def plot_aperture_profiles(
    ax_main: Axes,
    ax_zoom: Axes,
    ax_similarity_early: Axes,
    ax_similarity_late: Axes,
    run: io.RunData,
    rigid: analysis.Regime,
    soft: analysis.Regime,
    *,
    t_window: tuple[float, float] = (0.0, 1.0),
    n_profiles: int = 12,
    cmap: str = "cividis",
):
    n_t = len(run.t)
    start = max(int(t_window[0] * n_t), 1)  # skip t = 0 (log scale)
    stop = int(t_window[1] * n_t)

    # log-spaced in *time*, snapped to nearest available sample
    t_targets = np.geomspace(run.t[start], run.t[stop - 1], n_profiles)
    idx = np.unique(np.searchsorted(run.t, t_targets).clip(start, stop - 1))

    # discrete colour scale: one colour per profile. Block edges at the geometric
    # midpoints between profile times give equal-height blocks on the log colorbar.
    t_days = run.t[idx] / DAYS
    mid = np.sqrt(t_days[1:] * t_days[:-1])
    edges = np.r_[t_days[0] ** 2 / mid[0], mid, t_days[-1] ** 2 / mid[-1]]
    palette = ListedColormap(mpl.colormaps[cmap](np.linspace(0, 1, len(idx))))
    norm = BoundaryNorm(edges, palette.N)
    colors = palette(np.arange(len(idx)))
    p = run.params

    for k, color in zip(idx, colors):
        ax_main.plot(run.x_vert, run.w[k] * M_TO_MICRON, color=color)
        ax_zoom.plot(run.x_vert, run.w[k] * M_TO_MICRON, color=color)
        zeta, theta = dimensionless(
            run.w[k] - run.params.w_i, run.x_vert, float(run.t[k]), rigid, p
        )
        # rigid distance scale is sqrt(D0 t); divide by 2 to get eta
        ax_similarity_early.plot(zeta / 2, theta, color=color, zorder=-k, lw=0.6)
        zeta, theta = dimensionless(
            run.w[k] - run.params.w_i, run.x_vert, float(run.t[k]), soft, p
        )
        ax_similarity_late.plot(zeta, theta, color=color, lw=0.6)
    return mpl.cm.ScalarMappable(norm=norm, cmap=palette), t_days  # pyright: ignore


# %%
mosaic: list = [["main", "similarity-early"], ["main", "similarity-late"]]
fig = plt.figure(
    figsize=(2 * COLUMN_WIDTH, 1.2 * COLUMN_WIDTH / GOLDEN_RATIO),
    layout="constrained",
    dpi=200,
    num=1,
    clear=True,
)
axes: dict[str, Axes] = fig.subplot_mosaic(mosaic, width_ratios=[GOLDEN_RATIO, 1])

ax_main, ax_early, ax_late = axes["main"], axes["similarity-early"], axes["similarity-late"]

x0, x1, y0, y1 = -3, 100, 9.95, 12.1
ax_zoom = ax_main.inset_axes((0.24, 0.2, 0.45, 0.45 / GOLDEN_RATIO))

sm, t_profiles = plot_aperture_profiles(
    ax_main,
    ax_zoom,
    ax_early,
    ax_late,
    run,
    RIGID,
    SOFT,
    t_window=(0.3, 1.0),
    n_profiles=12,
    cmap="viridis_r",
)

# no top/right ticks and no minor ticks
for ax in (ax_main, ax_early, ax_late):
    ax.tick_params(top=False, right=False)
    ax.minorticks_off()

# main panel
numerical = tuple(matplotlib.lines.Line2D([], [], color=c) for c in sm.cmap.colors)
ax_main.legend(
    [numerical],
    ["Numerical"],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
)
ax_main.set(
    xlabel="Distance $x$ (km)",
    ylabel=r"Aperture $w$ ($\mu$m)",
    xticks=np.arange(6) * 1000,
    xticklabels=range(6),
    yticks=[10, 40, 80, 120],
)

# zoom on the early profiles near the injection point
ax_zoom.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[])
ax_zoom.spines[:].set(color="k", lw=0.5)
plotting.add_rectangle(
    ax_main, (x0, x1), (y0, y1), edgecolor="k", facecolor="none", lw=0.5, zorder=1000
)
plotting.connect_rectangle_to_zoom(
    fig, ax_zoom, ax_main, (x0, y1), (x1, y0), lw=0.5, color="k"
)

# similarity panels
ax_early.plot(eta_ana, theta_ana, "k", lw=1.5, label="Early-time")
ax_late.plot(zeta_semi_soft, theta_semi_soft, "k", lw=1.5, label="Late-time")
for ax, xlabel, ylabel in [
    (
        ax_early,
        r"$\eta = x / 2\sqrt{D_0 t}$",
        r"$ \dfrac{\sqrt{D_{0}} \Delta w }{m_{\mathrm{q}} t^{3/2}} $",
    ),
    (
        ax_late,
        r"$\zeta = x / (a m_{\mathrm{q}}^{3} t^{7})^{1/5}$",
        r"$\dfrac{\Delta w }{\left( m_{\mathrm{q}}^{2} t^{3} / a \right)^{1/5}} $",
    ),
]:
    ax.set(
        xlim=(0, 1.5),
        ylim=(0, 1.2),
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel=xlabel,
        ylabel=ylabel,
    )
    # ax.tick_params(axis="x", pad=5)  # keeps the x "0" clear of the y "0" at the origin
    ax.legend(loc="upper right", handlelength=1.3, borderaxespad=0.1)

# discrete colorbar, labelled at every other profile time
cbar = fig.colorbar(
    sm,
    ax=list(axes.values()),
    label="Time $t$ (days)",
    ticks=t_profiles[::2],
    format="%.2g",
    aspect=30,
)
cbar.ax.tick_params(direction="out", which="both")
cbar.ax.minorticks_off()

plotting.annotate_panel_labels([ax_main, ax_zoom, ax_early, ax_late], xy=(0.18, 0.98))

fig.canvas.draw_idle()
plt.pause(0.01)

# %%
plotting.save_figure(fig, "fig2-aperture", ext="pdf", subdir="jgr")

# fig.savefig("similarity-inset.eps")
